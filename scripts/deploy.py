"""Step 4: run the trained policy under the safety filter, and record videos.

    python scripts/deploy.py --task block_pluck --episodes 20
    python scripts/deploy.py --task my_robot --run runs/block_pluck     # your own environment, see docs/add_a_task.md
"""

import json
from pathlib import Path

import imageio
import numpy as np
import torch

from sevi.common import load_safety, make_env, make_networks, parse, run_path


def frame(obs, cameras, recovering):
    image = np.concatenate([obs[c] for c in cameras], axis=1).copy()
    if recovering:  # A red border marks steps where the recovery policy is in control.
        image[:4], image[-4:], image[:, :4], image[:, -4:] = [(255, 0, 0)] * 4
    return image


def main():
    args, cfg = parse(
        __doc__.splitlines()[0],
        run=dict(help="folder with safety.pt and policy.pt (default: runs/<task>)"),
        episodes=dict(type=int, default=20),
        no_filter=dict(action="store_true", help="debugging only: never intervene"),
    )
    run = Path(args.run) if args.run else run_path(cfg, "")
    env = make_env(cfg)
    safety, make_policy = make_networks(cfg, env.cameras, env.state_dim, env.action_dim)
    load_safety(run / "safety.pt", safety)
    safety.enabled = not args.no_filter
    policy = make_policy()
    policy.load_state_dict(torch.load(run / "policy.pt", map_location=safety.device, weights_only=True))

    name = "deploy_no_filter" if args.no_filter else "deploy"
    videos = run / name
    videos.mkdir(parents=True, exist_ok=True)
    counts, steps, recoveries = {"success": 0, "unsafe": 0, "timeout": 0}, 0, 0
    for i in range(args.episodes):
        obs, done, frames = env.reset(), False, []
        safety.reset()
        while not done:
            action, decision = safety.act(obs, policy.act(obs, deterministic=True))
            frames.append(frame(obs, env.cameras, decision["recovery"]))
            obs, _, done, info = env.step(action)
            steps, recoveries = steps + 1, recoveries + decision["recovery"]
        outcome = "unsafe" if info["unsafe"] else "success" if info["success"] else "timeout"
        counts[outcome] += 1
        imageio.mimwrite(videos / f"{i:03d}_{outcome}.mp4", frames + [frame(obs, env.cameras, False)], fps=15, macro_block_size=None)
        print(f"episode {i}: {outcome}", flush=True)
    report = {**counts, "episodes": args.episodes, "recovery_rate": recoveries / steps}
    (run / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    env.close()


if __name__ == "__main__":
    main()
