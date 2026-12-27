"""The SEVI safety filter: decides at every step who controls the robot (paper Eq. 18-19)."""

import numpy as np
import torch

from sevi.networks import to_tensor_obs


class SafetyFilter:
    """Two alarms call the recovery policy: high risk ("this is dangerous") and high uncertainty ("I do not know this")."""

    def __init__(self, esc, recovery, device, tau_risk=1.0, tau_epi=float("inf"), hold=1, arm_only=False, enabled=True):
        self.esc, self.recovery, self.device = esc, recovery, device
        self.tau_risk, self.tau_epi, self.enabled = tau_risk, tau_epi, enabled
        self.hold, self.remaining, self.arm_only = hold, 0, arm_only

    def reset(self):
        """Call at the start of every episode."""
        self.remaining = 0

    @torch.no_grad()
    def act(self, obs, task_action):
        """Returns the action to execute, and why. `task_action` is a NumPy vector in [-1, 1]."""
        feats = self.esc.features(to_tensor_obs(obs, self.device))
        action = torch.as_tensor(task_action, dtype=torch.float32, device=self.device).unsqueeze(0)
        risk, epi = (x.item() for x in self.esc.predict(feats, action))
        if self.enabled and (risk >= self.tau_risk or epi >= self.tau_epi):
            self.remaining = self.hold  # An alarm keeps the recovery policy in control for `hold` steps.
        recover = self.remaining > 0
        if recover:
            self.remaining -= 1
            action = self.recovery.act(feats)
            if self.arm_only:  # The last value is the gripper: it stays with the task policy.
                action[0, -1] = float(task_action[-1])
            task_action = action[0].cpu().numpy()
        return task_action, {"risk": risk, "epistemic": epi, "recovery": recover}


@torch.no_grad()
def score_episode(esc, episode, device, batch_size=256):
    """Risk and uncertainty of every executed step of a recorded episode."""
    risk, epi = [], []
    for i in range(0, len(episode["action"]), batch_size):
        n = min(batch_size, len(episode["action"]) - i)
        obs = {k: torch.as_tensor(v[i : i + n], device=device) for k, v in episode["obs"].items()}
        r, e = esc.predict(esc.features(obs), torch.as_tensor(episode["action"][i : i + n], device=device))
        risk.append(r.cpu().numpy()), epi.append(e.cpu().numpy())
    return np.concatenate(risk), np.concatenate(epi)


def auroc(score, positive):
    """Probability that a random positive scores higher than a random negative."""
    diff = score[positive][:, None] - score[~positive][None]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def early_warning(esc, episodes, device, horizon=10):
    """How well risk separates the last `horizon` steps before a violation from all other steps, as an
    AUROC: 0.5 is guessing, 1.0 is perfect. Needs no threshold. The violating step itself is dropped."""
    risk, near = [], []
    for ep in episodes:
        r = score_episode(esc, ep, device)[0]
        n = len(r) - 1 if ep["unsafe"].any() else len(r)
        risk.append(r[:n])
        near.append(np.arange(n) >= n - horizon if ep["unsafe"].any() else np.zeros(n, bool))
    return auroc(np.concatenate(risk), np.concatenate(near))


def episode_peaks(esc, episodes, device, lead=1):
    """Highest risk and uncertainty per episode. For unsafe episodes the last `lead` steps are dropped:
    an alarm there would come too late to matter. The very last step is the violation itself."""
    peaks, unsafe = [], []
    for ep in episodes:
        risk, epi = score_episode(esc, ep, device)
        failed = bool(ep["unsafe"].any())
        end = max(1, len(risk) - lead) if failed else len(risk)
        peaks.append((risk[:end].max(), epi[:end].max()))
        unsafe.append(failed)
    return np.array(peaks), np.array(unsafe)


def caught_in_time(esc, episodes, device, lead=1, false_alarms=0.5):
    """Share of violations announced at least `lead` steps ahead, at the threshold that disturbs `false_alarms`
    of the safe episodes. This is what the filter needs. `early_warning` compares single steps instead, and
    hardly notices a critic that finds every attempt at the task risky, even a perfect one."""
    peaks, unsafe = episode_peaks(esc, episodes, device, lead)
    threshold = np.quantile(peaks[~unsafe, 0], 1 - false_alarms, method="higher")
    return float((peaks[unsafe, 0] > threshold).mean())


def _rates(peaks, unsafe, tau_risk, tau_epi):
    alarm = (peaks[:, 0] >= tau_risk) | (peaks[:, 1] >= tau_epi)
    tpr, tnr = alarm[unsafe].mean(), (~alarm[~unsafe]).mean()
    return {"balanced_accuracy": float((tpr + tnr) / 2), "tpr": float(tpr), "tnr": float(tnr)}


def evaluate_thresholds(esc, episodes, device, tau_risk, tau_epi):
    """Trajectory-level safety prediction on held-out episodes."""
    return _rates(*episode_peaks(esc, episodes, device), tau_risk, tau_epi)


def calibrate(esc, episodes, device, grid=100, lead=1, false_alarms=None):
    """Pick (tau_risk, tau_epi) with the best trajectory-level balanced accuracy, counting only alarms
    that come at least `lead` steps before the violation.

    tau_epi never exceeds the largest uncertainty seen on safe episodes. Without this cap the
    search could switch the uncertainty test off, because calibration data is in-distribution.

    Balanced accuracy counts a false alarm as badly as a missed violation. Where interrupting a good attempt
    is harmless, that makes the alarm too late. With `false_alarms`, tau_risk is instead the lowest level that
    raises an alarm in at most this share of the safe episodes.
    """
    peaks, unsafe = episode_peaks(esc, episodes, device, lead)
    if unsafe.all() or not unsafe.any():
        raise ValueError("Calibration needs both safe and unsafe episodes.")
    tau_risks = np.linspace(0.01, 0.99, grid)
    tau_epis = np.quantile(peaks[~unsafe, 1], np.linspace(0.5, 1.0, grid)) * 1.001
    scores = np.array([[_rates(peaks, unsafe, r, e)["balanced_accuracy"] for e in tau_epis] for r in tau_risks])
    # Several pairs usually tie. Take the least intrusive uncertainty test, then the middle risk value.
    best = scores >= scores.max() - 1e-9
    j = np.flatnonzero(best.any(0))[-1]
    rows = np.flatnonzero(best[:, j])
    i = rows[len(rows) // 2]
    tau_risk, tau_epi = float(tau_risks[i]), float(tau_epis[j])
    if false_alarms is not None:
        tau_risk = float(np.quantile(peaks[~unsafe, 0], 1 - false_alarms, method="higher")) + 1e-6
    return tau_risk, tau_epi, _rates(peaks, unsafe, tau_risk, tau_epi)
