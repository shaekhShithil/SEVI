"""Task policy: image-based SAC with prior data (RLPD), using the settings of SERL.

SEVI does not change this algorithm. It only filters the actions sent to the robot.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sevi.networks import EnsembleMLP, ObsEncoder, fit_state_scale, mlp, soft_update, to_tensor_obs


class Critic(nn.Module):
    def __init__(self, cameras, state_dim, action_dim, backbone, n):
        super().__init__()
        self.encoder = ObsEncoder(cameras, state_dim, backbone)
        self.head = EnsembleMLP(n, self.encoder.out_dim + action_dim, 1)

    def forward(self, feats, action):
        return self.head(torch.cat([self.encoder(feats), action], dim=-1)).squeeze(-1)


class Actor(nn.Module):
    """Returns the mean and log standard deviation of the action before the tanh. With its own encoder it can
    learn what a precise grasp needs. SERL's actor only reads the critic's encoder (`encoder=None`)."""

    def __init__(self, encoder, embedding_dim, action_dim):
        super().__init__()
        self.encoder = encoder
        self.head = mlp(embedding_dim, 2 * action_dim)

    def forward(self, feats, shared):
        return self.head(self.encoder(feats) if self.encoder else shared(feats).detach()).chunk(2, dim=-1)


class RLPD:
    def __init__(self, cfg, cameras, state_dim, action_dim, backbone, device):
        self.cfg, self.device = cfg, device
        self.critic = Critic(cameras, state_dim, action_dim, backbone, cfg.n_critics).to(device).eval()
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        own = ObsEncoder(cameras, state_dim, backbone) if cfg.actor_encoder else None
        self.actor = Actor(own, self.critic.encoder.out_dim, action_dim).to(device).eval()
        self.log_alpha = torch.tensor(math.log(cfg.init_temperature), device=device, requires_grad=True)
        self.target_entropy = cfg.target_entropy * action_dim
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    def fit_scale(self, episodes):
        fit_state_scale(episodes, self.critic, self.critic_target, self.actor)

    def _sample(self, feats, deterministic=False):
        mean, log_std = self.actor(feats, self.critic.encoder)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.exp().clamp(1e-5, 5)
        dist = torch.distributions.Normal(mean, std)
        u = dist.rsample()
        log_prob = dist.log_prob(u) - 2 * (math.log(2) - u - F.softplus(-2 * u))  # tanh correction
        return torch.tanh(u), log_prob.sum(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, _ = self._sample(self.critic.encoder.features(to_tensor_obs(obs, self.device)), deterministic)
        return action[0].cpu().numpy()

    def update(self, batches, n_demos=0, imitate=False):
        """`len(batches)` critic updates (the update-to-data ratio), then one actor update. The first
        `n_demos` entries of each batch are demonstrations, used only if `bc_weight` is above 0.
        `imitate`: the actor only copies them, for `online.pretrain`."""
        for batch in batches:
            feats, info = self._update_critic(batch)
        info.update(self._update_actor(feats, batch["action"][:n_demos], imitate))
        return info

    def _update_critic(self, batch):
        encoder = self.critic.encoder
        feats = encoder.features(batch["obs"], augment=True)
        with torch.no_grad():
            next_feats = encoder.features(batch["next_obs"], augment=True)
            next_action, _ = self._sample(next_feats)
            subset = torch.randperm(self.cfg.n_critics, device=self.device)[:2]
            next_q = self.critic_target(next_feats, next_action)[subset].amin(0)
            y = batch["reward"] + self.cfg.gamma * (1 - batch["terminal"]) * next_q
        self.critic.train()
        q = self.critic(feats, batch["action"])
        self.critic.eval()
        loss = F.mse_loss(q, y.expand_as(q))
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        soft_update(self.critic_target, self.critic, self.cfg.tau)
        return feats, {"rl/critic_loss": loss.item(), "rl/q": q.mean().item()}

    def _update_actor(self, feats, demo_actions, imitate):
        embedding = self.critic.encoder(feats).detach()
        self.actor.train()
        action, log_prob = self._sample(feats)
        self.actor.eval()
        q = self.critic.head(torch.cat([embedding, action], dim=-1)).mean(0).squeeze(-1)
        alpha = self.log_alpha.exp()
        actor_loss = (alpha.detach() * log_prob - q).mean()
        if self.cfg.bc_weight > 0 and len(demo_actions):  # Not in RLPD: stay close to the demonstrations.
            copy_loss = F.mse_loss(action[: len(demo_actions)], demo_actions)  # Sampled actions: also reduces the noise.
            scale = 1.0 if self.cfg.bc_fixed else q.abs().mean().detach()
            actor_loss = copy_loss if imitate else actor_loss + self.cfg.bc_weight * scale * copy_loss
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        entropy = -log_prob.detach().mean()
        if not imitate:  # A copied policy is precise, so alpha would grow here and later push it into random motions.
            alpha_loss = alpha * (entropy - self.target_entropy)
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
        return {"rl/actor_loss": actor_loss.item(), "rl/entropy": entropy.item(), "rl/alpha": alpha.item()}

    def state_dict(self):
        return {"critic": self.critic.state_dict(), "actor": self.actor.state_dict(), "log_alpha": self.log_alpha.detach()}

    def load_state_dict(self, state):
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic"])
        self.actor.load_state_dict(state["actor"])
        self.log_alpha.data.copy_(state["log_alpha"])
