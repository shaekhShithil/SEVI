"""Safety prediction under changed conditions, with the critic and thresholds from train_offline.py.

First record test episodes for a condition, then score them:
    python scripts/collect.py --task block_pluck --kind success env.ood=rough data_dir=data/ood/rough collect.success=25
    python scripts/collect.py --task block_pluck --kind failure env.ood=rough data_dir=data/ood/rough collect.failure=25
    python scripts/evaluate_ood.py --task block_pluck

`--kind attempt collect.attempt=100` records a harder test: tries of random quality, scored separately.
"""

import json
from pathlib import Path

import numpy as np

from sevi.common import load_kind, load_safety, make_networks, parse, run_path
from sevi.data import load_episodes
from sevi.filter import episode_peaks, evaluate_thresholds


def main():
    _, cfg = parse(__doc__.splitlines()[0])
    held_out = {kind: load_kind(cfg, kind)[-cfg.collect.test :] for kind in ("success", "failure")}
    cases = {"normal": held_out["success"] + held_out["failure"]}
    for folder in sorted(Path(cfg.data_dir, "ood").glob(f"*/{cfg.task}")):
        cases[folder.parent.name] = load_episodes(folder / "success.h5") + load_episodes(folder / "failure.h5")
        if (folder / "attempt.h5").exists():
            cases[folder.parent.name + ", attempts"] = load_episodes(folder / "attempt.h5")

    ep = cases["normal"][0]
    cameras = [k for k in ep["obs"] if k != "state"]
    safety, _ = make_networks(cfg, cameras, ep["obs"]["state"].shape[1], ep["action"].shape[1])
    load_safety(run_path(cfg, "safety.pt"), safety)

    report = {}
    for name, episodes in cases.items():
        both = evaluate_thresholds(safety.esc, episodes, safety.device, safety.tau_risk, safety.tau_epi)
        risk = evaluate_thresholds(safety.esc, episodes, safety.device, safety.tau_risk, float("inf"))
        peaks, _ = episode_peaks(safety.esc, episodes, safety.device)
        report[name] = {"episodes": len(episodes), **both, "risk_only": risk["balanced_accuracy"], "median_peak_uncertainty": float(np.median(peaks[:, 1]))}
        print(f"{name:22s} n={len(episodes):3d}  balanced accuracy {both['balanced_accuracy']:.2f} (risk only {risk['balanced_accuracy']:.2f})  tpr {both['tpr']:.2f}  tnr {both['tnr']:.2f}  peak uncertainty {np.median(peaks[:, 1]):.3g}")
    run_path(cfg, "ood.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
