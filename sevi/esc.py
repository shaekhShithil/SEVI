"""Evidential Safety Critic (paper Section IV-A)."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sevi.networks import EnsembleMLP, ImageEncoder, StateScale, fit_state_scale, soft_update
from sevi.support import DataSupport


def nig_nll(z, m, nu, alpha, beta):
    """Negative log-likelihood of the Student-t posterior predictive (Eq. 12-13)."""
    omega = 2 * beta * (1 + nu)
    return (
        0.5 * (math.log(math.pi) - torch.log(nu))
        - alpha * torch.log(omega)
        + (alpha + 0.5) * torch.log((z - m) ** 2 * nu + omega)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )


def evidence_regularizer(z, m, nu, alpha):
    """Penalises confident errors (Eq. 14)."""
    return (z - m).abs() * (2 * nu + alpha)


class EvidentialNet(nn.Module):
    """f(s, a) -> NIG parameters (m, nu, alpha, beta), one set per critic (Eq. 9).

    Frozen visual embeddings are concatenated with one linear projection of state and action (Fig. 2).
    """

    def __init__(self, cameras, state_dim, action_dim, backbone, n_critics=2, latent=64):
        super().__init__()
        self.encoder = ImageEncoder(cameras, backbone)
        self.scale = StateScale(state_dim)
        self.state_action = nn.Linear(state_dim + action_dim, latent)
        self.head = EnsembleMLP(n_critics, self.encoder.out_dim + latent, 4, act=nn.SiLU)

    def latent(self, feats, action):
        state_action = self.state_action(torch.cat([self.scale(feats["state"]), action], dim=-1))
        return torch.cat([self.encoder(feats), state_action], dim=-1)

    def forward(self, feats, action):
        return self.evidence(self.latent(feats, action))

    def evidence(self, latent):
        m, nu, alpha, beta = self.head(latent).unbind(-1)
        # The bounds keep the uncertainty beta / (nu * (alpha - 1)) finite. Without them alpha drifts to
        # 1 and a few steps get values in the thousands, which makes tau_epi meaningless.
        return m, F.softplus(nu).clamp(1e-6, 100), (F.softplus(alpha) + 1).clamp(1.1, 5), F.softplus(beta).clamp(1e-6, 100)


class ESC:
    """Predicts future violation risk and epistemic uncertainty in one forward pass."""

    def __init__(self, cfg, cameras, state_dim, action_dim, backbone, device):
        self.cfg = cfg
        self.net = EvidentialNet(cameras, state_dim, action_dim, backbone).to(device).eval()
        self.target = copy.deepcopy(self.net).requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.support = None  # see `fit_support`

    def fit_scale(self, episodes):
        fit_state_scale(episodes, self.net, self.target)

    @torch.no_grad()
    def predict(self, feats, action):
        """Risk (Eq. 10) and epistemic uncertainty (Eq. 17), each the maximum over the twin critics. With
        `uncertainty=distance`, uncertainty is instead the distance to the training data, 1 being usual."""
        latent = self.net.latent(feats, action)
        m, nu, alpha, beta = self.net.evidence(latent)
        epistemic = (beta / (nu * (alpha - 1))).amax(0) if self.support is None else self.support(latent)
        return torch.sigmoid(m).amax(0), epistemic

    @torch.no_grad()
    def fit_support(self, buffer, batch_size=256):
        """Call after training, for `uncertainty=distance`. `buffer` holds the training episodes."""
        batches = [buffer.sample(batch_size) for _ in range(self.cfg.support_steps // batch_size)]
        self.support = DataSupport(torch.cat([self.net.latent(self.features(b["obs"]), b["action"]) for b in batches]))

    def features(self, obs, augment=False):
        """`augment` is for training: random shifts, and a varied look for some of the images."""
        return self.net.encoder.features(obs, augment, self.cfg.varied_images if augment else 0.0)

    @torch.no_grad()
    def td_target(self, unsafe, terminal, next_feats, next_action):
        """Risk Bellman target (Eq. 5). A violation is absorbing, and nothing follows a success."""
        next_risk = torch.sigmoid(self.target(next_feats, next_action)[0]).amax(0)
        return unsafe + (1 - unsafe) * (1 - terminal) * self.cfg.gamma * next_risk

    def update(self, batch):
        feats = self.features(batch["obs"], augment=True)
        next_feats = self.features(batch["next_obs"], augment=True)
        return self.update_from_features(batch, feats, next_feats)

    def update_from_features(self, batch, feats, next_feats):
        y = self.td_target(batch["unsafe"], batch["terminal"], next_feats, batch["next_action"])
        z = torch.logit(y.clamp(self.cfg.eps, 1 - self.cfg.eps))  # Eq. 6

        self.net.train()
        m, nu, alpha, beta = self.net(feats, batch["action"])
        self.net.eval()
        nll = nig_nll(z, m, nu, alpha, beta).mean()
        reg = evidence_regularizer(z, m, nu, alpha).mean()
        loss = nll + self.cfg.lambda_evi * reg  # Eq. 15

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        soft_update(self.target, self.net, self.cfg.tau)
        return {"esc/nll": nll.item(), "esc/reg": reg.item(), "esc/risk": torch.sigmoid(m).mean().item()}

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, state):
        self.net.load_state_dict(state)
        self.target.load_state_dict(state)
