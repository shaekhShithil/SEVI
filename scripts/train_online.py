"""Step 3: train the task policy online, with SEVI deciding which actions reach the robot.

    python scripts/train_online.py --task block_pluck
    python scripts/train_online.py --task block_pluck --explore seed=1    # simulation only: record failures for the critic

`--explore` trains a throwaway policy WITHOUT the filter and stores its episodes. Run it with a few seeds before
train_offline.py: scripts alone do not show the critic how a learning policy fails.
"""

import csv
import time
from collections import Counter, deque

import torch

from sevi.common import data_path, load_kind, load_safety, make_env, make_networks, parse, run_path
from sevi.data import EpisodeRecorder, ReplayBuffer, buffer_from_episodes, concat_batches, save_episode


def main():
    args, cfg = parse(__doc__.splitlines()[0], explore=dict(action="store_true", help="no filter, record all episodes for the critic"))
    name, steps = ("explore", cfg.online.explore_steps) if args.explore else ("online", cfg.online.steps)
    demo_episodes, held_out = load_kind(cfg, "success"), cfg.collect.calibration + cfg.collect.test
    if len(demo_episodes) <= held_out:
        raise ValueError(f"{len(demo_episodes)} demonstrations are too few: the last {held_out} are kept for the safety critic. "
                         "Record more, or lower collect.calibration and collect.test.")
    demo_episodes = demo_episodes[: min(cfg.online.demos, len(demo_episodes) - held_out)]
    env = make_env(cfg)
    safety, make_policy = make_networks(cfg, env.cameras, env.state_dim, env.action_dim)
    if args.explore:
        name = f"explore_s{cfg.seed}"
        if cfg.online.explore_entropy is not None:
            cfg.rlpd.target_entropy = cfg.online.explore_entropy
        safety.enabled = False
        run_path(cfg, "").mkdir(parents=True, exist_ok=True)
    else:
        load_safety(run_path(cfg, "safety.pt"), safety)  # Frozen from here on.
    policy = make_policy()

    policy.fit_scale(demo_episodes)
    encoder, views = policy.critic.encoder, cfg.rlpd.stored_views
    if views:
        demo_episodes = [{**ep, "obs": encoder.views(ep["obs"], views)} for ep in demo_episodes]

    def stored(obs):  # What the replay buffer keeps of an observation.
        if not views:
            return obs
        return {k: v[0] for k, v in encoder.views({k: v[None] for k, v in obs.items()}, views).items()}

    demos = buffer_from_episodes(demo_episodes, safety.device)
    buffer = ReplayBuffer(cfg.online.buffer, safety.device)
    half = cfg.rlpd.batch_size // 2

    log_file = open(run_path(cfg, f"{name}.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "episodes", "success_rate", "unsafe_events", "intervention_rate", "steps_per_s", "critic_loss", "q", "entropy"])
    for _ in range(cfg.online.pretrain):
        policy.update([demos.sample(cfg.rlpd.batch_size) for _ in range(cfg.rlpd.utd)], n_demos=cfg.rlpd.batch_size, imitate=True)
    recent, interventions, info = deque(maxlen=20), deque(maxlen=cfg.online.log_every), {}
    episodes = unsafe_events = 0
    kinds = Counter()  # which rules were broken
    recovering = False
    start = time.time()

    obs = env.reset()
    recorder = EpisodeRecorder(obs)
    kept = stored(obs)
    buffer.start_episode(kept, env.action_dim)
    for step in range(1, steps + 1):
        # The whole of SEVI at run time: the task policy proposes, the filter disposes.
        proposed = policy.act(obs)
        action, decision = safety.act(obs, proposed)
        obs, reward, done, result = env.step(action)
        outcome = (reward, result["success"] or result["unsafe"], result["unsafe"])
        kept = stored(obs)
        # At a takeover the rejected proposal is stored, at a price. Otherwise the policy never sees that it was a bad one.
        takeover = cfg.online.takeover_penalty > 0 and decision["recovery"] and not recovering
        recovering = decision["recovery"]
        buffer.add(proposed if takeover else action, kept, reward - cfg.online.takeover_penalty * takeover, *outcome[1:])
        if args.explore:
            recorder.add(action, obs, *outcome)
        interventions.append(decision["recovery"])

        if done:
            episodes += 1
            unsafe_events += result["unsafe"]
            kinds.update(result.get("violations", []))
            recent.append(result["success"])
            buffer.end_episode()
            if args.explore:
                save_episode(data_path(cfg, name), recorder.episode())
            obs = env.reset()
            safety.reset()
            recovering = False
            recorder, kept = EpisodeRecorder(obs), stored(obs)
            buffer.start_episode(kept, env.action_dim)

        if step >= cfg.online.learning_starts:
            info = policy.update([concat_batches(demos.sample(half), buffer.sample(half)) for _ in range(cfg.rlpd.utd)], n_demos=half)

        if step % cfg.online.log_every == 0:
            success = sum(recent) / max(1, len(recent))
            rate = sum(interventions) / len(interventions)
            speed = step / (time.time() - start)
            log.writerow([step, episodes, success, unsafe_events, rate, round(speed, 2)] + [info.get(f"rl/{k}") for k in ("critic_loss", "q", "entropy")])
            log_file.flush()
            print(f"step {step}: success {success:.2f} | unsafe events {unsafe_events}/{episodes} | recovery active {rate:.2f} | {speed:.1f} steps/s | {dict(kinds)}", flush=True)
        if step % cfg.online.save_every == 0 or step == steps:
            torch.save(policy.state_dict(), run_path(cfg, f"explore_policy_s{cfg.seed}.pt" if args.explore else "policy.pt"))
    env.close()


if __name__ == "__main__":
    main()
