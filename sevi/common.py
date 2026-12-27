"""Configuration, construction and checkpoints shared by the scripts."""

import argparse
import importlib
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from sevi.data import load_episodes
from sevi.esc import ESC
from sevi.filter import SafetyFilter
from sevi.networks import ResNet10
from sevi.recovery import RecoveryPolicy
from sevi.rlpd import RLPD
from sevi.support import DataSupport

ROOT = Path(__file__).resolve().parents[1]


def parse(description, **flags):
    """Shared command line: --task, script-specific flags, then key=value config overrides."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", required=True, help="name of a file in configs/")
    for name, options in flags.items():
        parser.add_argument(f"--{name}", **options)
    parser.add_argument("overrides", nargs="*", help="e.g. online.steps=1000 seed=1")
    args = parser.parse_args()
    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs" / "default.yaml"),
        OmegaConf.load(ROOT / "configs" / f"{args.task}.yaml"),
        OmegaConf.from_dotlist(args.overrides),
    )
    cfg.task = args.task
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("No NVIDIA graphics card found, using the processor. Training on images then takes many hours, even for the toy example.")
        cfg.device = "cpu"
    random.seed(cfg.seed), np.random.seed(cfg.seed), torch.manual_seed(cfg.seed)
    return args, cfg


def make_env(cfg):
    """`cfg.env.cls` is "module:Class". Any class that implements sevi.envs.base.Env works."""
    module, name = cfg.env.cls.split(":")
    env_cfg = OmegaConf.merge(cfg.env, {"seed": cfg.seed})
    return getattr(importlib.import_module(module), name)(env_cfg)


def make_networks(cfg, cameras, state_dim, action_dim):
    """The safety filter (ESC + recovery policy) and the task policy, sharing one frozen ResNet. The critic always
    sees the cameras, the two policies only if `policy_cameras` is set."""
    device = torch.device(cfg.device)
    backbone = ResNet10().to(device).eval()
    args = (cameras, state_dim, action_dim, backbone, device)
    policy_args = (cameras if cfg.policy_cameras else (), *args[1:])
    safety = SafetyFilter(ESC(cfg.esc, *args), RecoveryPolicy(cfg.recovery, *policy_args), device, hold=cfg.recovery.hold, arm_only=cfg.recovery.arm_only)
    return safety, lambda: RLPD(cfg.rlpd, *policy_args)


def save_safety(path, safety, recovery=True):
    """`recovery=False`: the recovery policy is not trained yet."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"esc": safety.esc.state_dict(), "support": safety.esc.support and safety.esc.support.state_dict(), "recovery": safety.recovery.state_dict() if recovery else None, "tau_risk": safety.tau_risk, "tau_epi": safety.tau_epi},
        path,
    )


def load_safety(path, safety, need_recovery=True):
    state = torch.load(path, map_location=safety.device, weights_only=True)
    safety.esc.load_state_dict(state["esc"])
    support = state.get("support")
    safety.esc.support = DataSupport.from_state(support) if support else None
    if state["recovery"] is not None:
        safety.recovery.load_state_dict(state["recovery"])
    elif need_recovery:
        raise RuntimeError(f"{path} has no recovery policy yet. Run collect_rescues.py, then train_offline.py --recovery.")
    safety.tau_risk, safety.tau_epi = state["tau_risk"], state["tau_epi"]
    return safety


def data_path(cfg, kind):
    return Path(cfg.data_dir) / cfg.task / f"{kind}.h5"


def data_files(cfg, kind):
    """All files of one kind, such as explore_s1.h5 and explore_s2.h5 from two seeds."""
    return sorted((Path(cfg.data_dir) / cfg.task).glob(f"{kind}*.h5"))


def load_kind(cfg, kind):
    """The recorded episodes of one kind, from all its files."""
    return [ep for path in data_files(cfg, kind) for ep in load_episodes(path)]


def run_path(cfg, name):
    return Path(cfg.run_dir) / cfg.task / name
