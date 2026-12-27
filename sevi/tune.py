"""Chooses the critic settings that the paper leaves open, using the calibration episodes only."""

from itertools import product

from omegaconf import OmegaConf
from tqdm import trange

from sevi.filter import auroc, calibrate, episode_peaks


def train_candidates(cfg, buffer, make_esc):
    """One short training run per combination in `cfg.tune`. Yields (settings, critic).

    Critics with the same violation sampling share batches and image features, so they are compared on
    identical data and cost little more than one.
    """
    for pos_fraction, pos_window in product(cfg.tune.pos_fraction, cfg.tune.pos_window):
        group = []
        for gamma, lambda_evi in product(cfg.tune.gamma, cfg.tune.lambda_evi):
            settings = {"gamma": gamma, "lambda_evi": lambda_evi, "pos_fraction": pos_fraction, "pos_window": pos_window}
            group.append((settings, make_esc(OmegaConf.merge(cfg.esc, settings))))
        encode = group[0][1].features  # The backbone is frozen and shared by all critics.
        for _ in trange(cfg.tune.steps, desc=f"Tuning, violation share {pos_fraction}, window {pos_window}"):
            batch = buffer.sample(cfg.esc.batch_size, pos_fraction, pos_window)
            feats, next_feats = encode(batch["obs"], augment=True), encode(batch["next_obs"], augment=True)
            for _, esc in group:
                esc.update_from_features(batch, feats, next_feats)
        yield from group


def tune(cfg, buffer, calibration_episodes, make_esc, device):
    """Returns (best settings, table of all results).

    Ranked by balanced accuracy, then by how well peak risk alone separates safe from unsafe
    episodes, which needs no threshold and so breaks ties.
    """
    table, names = [], ("gamma", "lambda_evi", "pos_fraction", "pos_window")
    for settings, esc in train_candidates(cfg, buffer, make_esc):
        tau_risk, tau_epi, rates = calibrate(esc, calibration_episodes, device, lead=cfg.esc.lead)
        peaks, unsafe = episode_peaks(esc, calibration_episodes, device, cfg.esc.lead)
        table.append({**settings, **rates, "risk_auroc": auroc(peaks[:, 0], unsafe), "tau_risk": tau_risk, "tau_epi": tau_epi})
    table.sort(key=lambda row: (row["balanced_accuracy"], row["risk_auroc"]), reverse=True)
    return {k: table[0][k] for k in names}, table
