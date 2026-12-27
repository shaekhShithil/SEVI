"""Step 1: collect success, failure and recovery episodes.

    python scripts/collect.py --task block_pluck                     # scripted, all three kinds
    python scripts/collect.py --task block_pluck --kind recovery     # only one kind
    python scripts/collect.py --task block_pluck --kind recovery --teleop spacemouse
    python scripts/collect.py --task block_pluck --part 2/6          # second of six processes that share the work

Collection appends, so an interrupted run continues where it stopped. Scripted and teleoperated
episodes can be mixed in this way. For failures, use both teleoperation (or scripts) and the
rollouts of a learning policy: see `train_online.py --explore`.
"""

import itertools

import numpy as np

from sevi.common import data_path, make_env, parse
from sevi.data import EpisodeRecorder, count_episodes, save_episode


def scripted_episode(env, kind, noise, attempt_steps=45):
    """Returns (episode, outcome, violations). Recovery episodes are recorded from the near-failure state on."""
    obs = env.reset()
    if kind == "recovery":
        for action in env.near_failure():
            obs, _, done, info = env.step(np.clip(action, -1, 1))
            if done:
                return None, "ended before recovery started", info.get("violations", [])
        actions = env.recover()
    elif kind == "attempt":
        actions = env.attempt()
    elif kind == "rescue":
        actions = itertools.chain(env.near_failure(), env.rescue())
    elif kind == "failure":
        actions = itertools.chain(env.near_failure(), env.fail())
    else:
        actions = env.expert()

    recorder, info = EpisodeRecorder(obs), {"success": False, "unsafe": False}
    for action in actions:
        action = np.asarray(action, np.float32)
        action = np.clip(action + noise * np.random.randn(*action.shape), -1, 1).astype(np.float32)
        obs, reward, done, info = env.step(action)
        recorder.add(action, obs, reward, info["success"] or info["unsafe"], info["unsafe"])
        if done:
            break
    if len(recorder) == 0:
        return None, "empty", []
    return recorder.episode(last=attempt_steps if kind == "attempt" else None), "unsafe" if info["unsafe"] else "success" if info["success"] else "timeout", info.get("violations", [])


ACCEPT = {"success": ("success",), "failure": ("unsafe",), "recovery": ("success", "timeout"), "attempt": ("success", "unsafe"), "rescue": ("success",)}


def main():
    args, cfg = parse(
        __doc__.splitlines()[0],
        kind=dict(choices=list(ACCEPT), help="only this kind (default: all). `attempt` and `rescue` are optional"),
        part=dict(default="1/1", help="k/n: this process records its share of the episodes, in files of its own"),
        teleop=dict(choices=["keyboard", "spacemouse"], help="record by hand instead of scripts"),
    )
    part, parts = map(int, args.part.split("/"))
    cfg.seed += 1000 * (part - 1)
    np.random.seed(cfg.seed)
    env = make_env(cfg)
    if args.teleop:
        from sevi.teleop import Teleop

        teleop = Teleop(args.teleop, env.action_dim)
    for kind in [args.kind] if args.kind else [k for k in ACCEPT if cfg.collect[k]]:
        path = data_path(cfg, kind if parts == 1 else f"{kind}_part{part}")
        target, attempts = -(-cfg.collect[kind] // parts), 0  # rounded up
        have = start = count_episodes(path)
        while have < target:
            if args.teleop:
                episode, outcome, violations = teleop.episode(env, kind)
            else:
                episode, outcome, violations = scripted_episode(env, kind, cfg.collect.noise, cfg.collect.attempt_steps)
            attempts += 1
            keep = episode is not None and outcome in ACCEPT[kind]
            if keep:
                save_episode(path, episode)
                have += 1
            print(f"[{kind}] {have}/{target} attempt {attempts}: {' '.join([outcome, *violations])}{'' if keep else ' (discarded)'}", flush=True)
            if attempts >= 20 and have == start and not args.teleop:
                raise RuntimeError(f"No usable {kind} episode in {attempts} attempts. Check the script for this task.")
    env.close()


if __name__ == "__main__":
    main()
