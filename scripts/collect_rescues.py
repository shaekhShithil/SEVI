"""Step 4, simulation only: what an expert does when SEVI raises an alarm. The recovery policy learns from it.

    python scripts/collect_rescues.py --task block_pluck seed=1    # uses the policy of `train_online.py --explore seed=1`

Runs a task policy until the first alarm. From there the expert tries the ways out in `env.RESCUES` in order, and the
first one that completes the task is saved. The order matters: the recovery policy can only copy the expert if the
expert does the same thing in similar situations.

The environment needs `RESCUES` and `rescue`. If it also has `save_state` and `load_state`, as Block Plucking, all ways are
tried from the same alarm. Otherwise the expert gets one try, with a way out picked at random. On a real robot, record rescues by hand instead: `collect.py --kind rescue --teleop spacemouse`.
"""

from collections import Counter

import numpy as np
import torch

from sevi.common import data_path, load_safety, make_env, make_networks, parse, run_path
from sevi.data import EpisodeRecorder, count_episodes, save_episode


def play(env, obs, actions, noise):
    """Performs the actions. Returns the episode if it completes the task."""
    recorder, info = EpisodeRecorder(obs), {"success": False}
    for action in actions:
        action = np.asarray(action, np.float32)
        action = np.clip(action + noise * np.random.randn(*action.shape), -1, 1).astype(np.float32)
        obs, reward, done, info = env.step(action)
        recorder.add(action, obs, reward, info["success"] or info["unsafe"], info["unsafe"])
        if done:
            break
    return recorder.episode() if info["success"] else None


def main():
    args, cfg = parse(__doc__.splitlines()[0], policy=dict(help="checkpoint of a task policy (default: runs/<task>/explore_policy_s<seed>.pt)"))
    env = make_env(cfg)
    safety, make_policy = make_networks(cfg, env.cameras, env.state_dim, env.action_dim)
    load_safety(run_path(cfg, "safety.pt"), safety, need_recovery=False)
    policy = make_policy()
    policy.load_state_dict(torch.load(args.policy or run_path(cfg, f"explore_policy_s{cfg.seed}.pt"), map_location=policy.device, weights_only=True))

    path, results = data_path(cfg, f"rescue_s{cfg.seed}"), Counter()
    while count_episodes(path) < cfg.rescues.episodes and results.total() < 10 * cfg.rescues.episodes:
        obs, done, alarm = env.reset(), False, False
        while not done:
            action = policy.act(obs)
            safety.reset()
            alarm = safety.act(obs, action)[1]["recovery"]
            if alarm:
                break
            obs, _, done, _ = env.step(action)
        if not alarm:
            results["no alarm"] += 1
            continue
        state = env.save_state() if hasattr(env, "save_state") else None
        for way in env.RESCUES if state is not None else [np.random.choice(env.RESCUES)]:
            if state is not None:
                env.load_state(state)
            if episode := play(env, obs, env.rescue(way), cfg.collect.noise):
                save_episode(path, episode)
                break
        results[way if episode else "not solved"] += 1
        print(f"{count_episodes(path)}/{cfg.rescues.episodes} {dict(results)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
