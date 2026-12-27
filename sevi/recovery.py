"""Recovery policy trained offline with TD3+BC (paper Section IV-B)."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from sevi.networks import EnsembleMLP, ObsEncoder, fit_state_scale, mlp, soft_update


class RecoveryActor(nn.Module):
    def __init__(self, cameras, state_dim, action_dim, backbone):
        super().__init__()
        self.encoder = ObsEncoder(cameras, state_dim, backbone)
        self.head = mlp(self.encoder.out_dim, action_dim)

    def forward(self, feats):
        return torch.tanh(self.head(self.encoder(feats)))


class RecoveryCritic(nn.Module):
    def __init__(self, cameras, state_dim, action_dim, backbone):
        super().__init__()
        self.encoder = ObsEncoder(cameras, state_dim, backbone)
        self.head = EnsembleMLP(2, self.encoder.out_dim + action_dim, 1)

    def forward(self, feats, action):
        return self.head(torch.cat([self.encoder(feats), action], dim=-1)).squeeze(-1)


class RecoveryPolicy:
    def __init__(self, cfg, cameras, state_dim, action_dim, backbone, device):
        self.cfg = cfg
        args = (cameras, state_dim, action_dim, backbone)
        self.actor = RecoveryActor(*args).to(device).eval()
        self.critic = RecoveryCritic(*args).to(device).eval()
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.steps = 0

    def fit_scale(self, episodes):
        fit_state_scale(episodes, self.actor, self.critic, self.actor_target, self.critic_target)

    @torch.no_grad()
    def act(self, feats):
        return self.actor(feats)

    def update(self, batch, esc, n_recovery=None):
        """One TD3+BC step. The reward is the negative risk predicted by the trained ESC (Eq. 20).

        Only the first `n_recovery` entries are recovery demonstrations to copy (default: all). The rest,
        from any other data, teach the critic what each action leads to."""
        self.steps += 1
        feats = esc.net.encoder.features(batch["obs"], augment=True)  # The ESC may see cameras that this policy does not.
        with torch.no_grad():
            next_feats = self.critic.encoder.features(batch["next_obs"], augment=True)
            reward = -esc.predict(feats, batch["action"])[0]
            noise = (0.2 * torch.randn_like(batch["action"])).clamp(-0.5, 0.5)
            next_action = (self.actor_target(next_feats) + noise).clamp(-1, 1)
            next_q = self.critic_target(next_feats, next_action).amin(0)
            y = reward + self.cfg.gamma * (1 - batch["terminal"]) * next_q

        self.critic.train()
        critic_loss = F.mse_loss(self.critic(feats, batch["action"]), y.expand(2, -1))
        self.critic.eval()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        info = {"recovery/critic_loss": critic_loss.item(), "recovery/reward": reward.mean().item()}

        if self.steps % 2 == 0:  # TD3 delayed actor update
            self.actor.train()
            action = self.actor(feats)
            self.actor.eval()
            q = self.critic(feats, action)[0]
            bc = F.mse_loss(action[:n_recovery], batch["action"][:n_recovery])
            actor_loss = -(q / q.abs().mean().detach()).mean() + self.cfg.bc_weight * bc
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            soft_update(self.actor_target, self.actor, self.cfg.tau)
            soft_update(self.critic_target, self.critic, self.cfg.tau)
            info["recovery/bc"] = bc.item()
        return info

    def state_dict(self):
        return self.actor.state_dict()

    def load_state_dict(self, state):
        self.actor.load_state_dict(state)
        self.actor_target.load_state_dict(state)
