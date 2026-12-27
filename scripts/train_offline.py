"""Step 3: train the Evidential Safety Critic and calibrate its thresholds, then train the recovery policy.

    python scripts/train_offline.py --task block_pluck
    python scripts/train_offline.py --task block_pluck --tune    # first choose the critic settings

With `recovery.data=rescue`, the recovery policy learns from rescues, which need the finished critic. Then:
    python scripts/train_offline.py --task block_pluck               # the critic only
    python scripts/collect_rescues.py --task block_pluck seed=1
    python scripts/train_offline.py --task block_pluck --recovery    # the recovery policy only
"""

import copy
import json
import random

from omegaconf import OmegaConf
from tqdm import trange

from sevi.common import data_files, load_kind, load_safety, make_networks, parse, run_path, save_safety
from sevi.data import buffer_from_episodes, concat_batches, load_episodes
from sevi.esc import ESC
from sevi.filter import calibrate, caught_in_time, early_warning, evaluate_thresholds
from sevi.tune import tune


def split(episodes, cfg, max_share=None):
    """Last episodes are held out: [training | calibration | test]. With `max_share`, hold out at most
    that share of them instead of insisting on the configured numbers."""
    test, cal = cfg.collect.test, cfg.collect.calibration
    if max_share is not None:
        scale = min(1.0, max_share * len(episodes) / (test + cal))
        test, cal = int(test * scale), int(cal * scale)
    elif len(episodes) <= cal + test:
        raise ValueError(f"{len(episodes)} episodes are too few to hold out {cal} + {test}. "
                         "Record more, or lower collect.calibration and collect.test.")
    train = len(episodes) - cal - test
    return episodes[:train], episodes[train : train + cal], episodes[train + cal :]


def split_explore(cfg):
    """Episodes from `train_online.py --explore`, if there are any, as (successful, unsafe) splits, at most a third
    of them held out. Shuffled, so that every split has early and late episodes of every seed.
    Episodes that ran out of time are for training only: many never came near danger, and calibrating
    on them would allow a filter that stops every serious attempt at the task."""
    episodes = load_kind(cfg, "explore")
    random.Random(0).shuffle(episodes)
    if not episodes:
        print("No explore data: the critic will only know scripted failures. See train_online.py --explore.")
        return None
    unsafe = [ep for ep in episodes if ep["unsafe"].any()]
    success = [ep for ep in episodes if ep["terminal"][-1] > 0 and not ep["unsafe"].any()]
    timeout = [ep for ep in episodes if ep["terminal"][-1] == 0]
    (train, *held_out), unsafe = split(success, cfg, max_share=1 / 3), split(unsafe, cfg, max_share=1 / 3)
    return [(timeout + train, *held_out), unsafe]


def train_recovery(cfg, safety, episodes, other):
    """`episodes` are copied, `other` (a buffer) only teaches the value network what else can happen."""
    buffer, policy = buffer_from_episodes(episodes, safety.device), safety.recovery
    n_other = int(cfg.recovery.other_data * cfg.recovery.batch_size)
    n_recovery = cfg.recovery.batch_size - n_other
    for i in (bar := trange(cfg.recovery.steps, desc="Recovery policy")):
        batch = buffer.sample(n_recovery)
        if n_other:
            batch = concat_batches(batch, other.sample(n_other))
        info = policy.update(batch, safety.esc, n_recovery)
        if i % 100 == 0:
            bar.set_postfix({k.split("/")[1]: f"{v:.3f}" for k, v in info.items()})


def recovery_from_rescues(cfg):
    """The second stage for `recovery.data=rescue`. The critic and its thresholds stay as they are."""
    rescues = load_kind(cfg, "rescue")
    if not rescues:
        raise FileNotFoundError("No rescues found. Run collect_rescues.py first.")
    demos = load_kind(cfg, "success")[: cfg.recovery.demos]
    print(f"{len(rescues)} rescues and {len(demos)} demonstrations")
    rescues += demos
    other = load_episodes(data_files(cfg, "explore")[0])  # One seed is enough here.
    ep = rescues[0]
    safety, _ = make_networks(cfg, [k for k in ep["obs"] if k != "state"], ep["obs"]["state"].shape[1], ep["action"].shape[1])
    load_safety(run_path(cfg, "safety.pt"), safety, need_recovery=False)
    safety.recovery.fit_scale(rescues + other)
    train_recovery(cfg, safety, rescues, buffer_from_episodes(other, safety.device, consume=True))
    save_safety(run_path(cfg, "safety.pt"), safety)


def main():
    args, cfg = parse(
        __doc__.splitlines()[0],
        tune=dict(action="store_true", help="choose the critic settings listed under `tune` on the calibration episodes"),
        recovery=dict(action="store_true", help="only train the recovery policy, on the episodes of collect_rescues.py"),
        uncertainty=dict(action="store_true", help="keep the trained networks, only set up the uncertainty and its threshold again"),
    )
    if args.recovery:
        return recovery_from_rescues(cfg)
    success, success_cal, success_test = split(load_kind(cfg, "success"), cfg)
    failure, failure_cal, failure_test = split(load_kind(cfg, "failure"), cfg)
    recovery = load_kind(cfg, "recovery")
    failure += load_kind(cfg, "attempt")  # If recorded: tries of random quality, for the critics
    tests, watch = {"test": success_test + failure_test}, success_cal + failure_cal
    if explore := split_explore(cfg):
        (safe, safe_cal, safe_test), (unsafe, unsafe_cal, unsafe_test) = explore
        success, success_cal = success + safe, success_cal + safe_cal
        failure, failure_cal = failure + unsafe, failure_cal + unsafe_cal
        if safe_test and unsafe_test:
            tests["test_explore"] = safe_test + unsafe_test
        if min(len(safe_cal), len(unsafe_cal)) >= 5:  # Rollouts are what the filter will face. Scripts look riskier.
            watch = safe_cal + unsafe_cal
        del safe, unsafe, explore[:]

    ep = success[0]
    cameras = [k for k in ep["obs"] if k != "state"]
    dims = ep["obs"]["state"].shape[1], ep["action"].shape[1]
    safety, _ = make_networks(cfg, cameras, *dims)

    # The critic sees safe, unsafe and near-failure behaviour. Without successful episodes it learns
    # that everything is risky.
    train = success + failure + recovery
    safety.esc.fit_scale(train), safety.recovery.fit_scale(train)
    scale = {k: v for k, v in safety.esc.state_dict().items() if k.startswith("scale.")}
    del success, failure, ep
    esc_buffer = buffer_from_episodes(train, safety.device, consume=True)
    if args.uncertainty:
        load_safety(run_path(cfg, "safety.pt"), safety)
        safety.esc.support = None
        if cfg.esc.uncertainty == "distance":
            safety.esc.fit_support(esc_buffer)
        _, safety.tau_epi, rates = calibrate(safety.esc, watch, safety.device, lead=cfg.esc.lead, false_alarms=cfg.esc.false_alarms)
        save_safety(run_path(cfg, "safety.pt"), safety)
        return print(f"Uncertainty threshold {safety.tau_epi:.3g}. With both alarms, on {len(watch)} calibration episodes: {rates}")
    if args.tune:
        def make_esc(esc_cfg):
            esc = ESC(esc_cfg, cameras, *dims, safety.esc.net.encoder.backbone, safety.device)
            esc.load_state_dict({**esc.state_dict(), **scale})
            return esc

        best, table = tune(cfg, esc_buffer, success_cal + failure_cal, make_esc, safety.device)
        run_path(cfg, "").mkdir(parents=True, exist_ok=True)
        run_path(cfg, "tune.json").write_text(json.dumps(table, indent=2))
        print("Chosen critic settings:", best)
        cfg.esc = OmegaConf.merge(cfg.esc, best)
        safety.esc = make_esc(cfg.esc)
    esc = safety.esc

    # Trained for too long, the critic can memorise its few violations; for too short, it finds every attempt
    # risky. Keep the version that catches the most violations in time on the calibration episodes.
    best, history = (-1.0, 0, None), {}
    for i in (bar := trange(1, cfg.esc.steps + 1, desc="Evidential Safety Critic")):
        info = esc.update(esc_buffer.sample(cfg.esc.batch_size, cfg.esc.pos_fraction, cfg.esc.pos_window))
        if i % 100 == 0:
            bar.set_postfix({k.split("/")[1]: f"{v:.3f}" for k, v in info.items()})
        if i % cfg.esc.check_every == 0 or i == cfg.esc.steps:
            score = caught_in_time(esc, watch, safety.device, cfg.esc.lead)
            history[i] = {"caught_in_time": round(score, 3), "early_warning": round(early_warning(esc, watch, safety.device), 3)}
            if score >= best[0]:  # Of equally good versions, the one trained longest.
                best = (score, i, copy.deepcopy(esc.state_dict()))
    esc.load_state_dict(best[2])
    print(f"Kept the critic of step {best[1]}, violations caught in time {best[0]:.2f}")

    if cfg.esc.uncertainty == "distance":
        esc.fit_support(esc_buffer)

    learn_recovery = cfg.recovery.data == "recovery"
    if learn_recovery:
        train_recovery(cfg, safety, recovery, esc_buffer)

    safety.tau_risk, safety.tau_epi, calibration = calibrate(
        esc, watch, safety.device, lead=cfg.esc.lead, false_alarms=cfg.esc.false_alarms
    )
    report = {
        "esc": OmegaConf.to_container(cfg.esc),
        "kept_step": best[1],
        "history": history,
        "tau_risk": safety.tau_risk,
        "tau_epi": safety.tau_epi,
        "calibration": calibration,
        **{name: evaluate_thresholds(esc, eps, safety.device, safety.tau_risk, safety.tau_epi) for name, eps in tests.items()},
        "caught_in_time_test": {name: round(caught_in_time(esc, eps, safety.device, cfg.esc.lead), 3) for name, eps in tests.items()},
        "early_warning_test": {name: round(early_warning(esc, eps, safety.device), 3) for name, eps in tests.items()},
    }
    save_safety(run_path(cfg, "safety.pt"), safety, recovery=learn_recovery)
    run_path(cfg, "safety.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not learn_recovery:
        print("The critic is ready. Next: collect_rescues.py, then train_offline.py --recovery.")


if __name__ == "__main__":
    main()
