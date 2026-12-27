"""Episode files and the replay buffer.

An episode with T steps is a dict of NumPy arrays:
    obs      {camera: (T+1, 128, 128, 3) uint8, "state": (T+1, D) float32}
    action   (T, A) float32, the action that was executed, in [-1, 1]
    reward   (T,)   float32
    unsafe   (T,)   float32, the constraint signal c_t
    terminal (T,)   float32, 1 when the episode ended by success or violation (0 on timeout)
"""

from pathlib import Path

import h5py
import numpy as np
import torch


class EpisodeRecorder:
    def __init__(self, obs):
        self.obs, self.steps = [obs], []

    def add(self, action, next_obs, reward, terminal, unsafe):
        self.obs.append(next_obs)
        self.steps.append((np.asarray(action, np.float32), reward, unsafe, terminal))

    def __len__(self):
        return len(self.steps)

    def episode(self, last=None):
        """`last` keeps only that many final steps."""
        start = max(0, len(self.steps) - last) if last else 0
        action, reward, unsafe, terminal = zip(*self.steps[start:])
        return {
            "obs": {k: np.stack([o[k] for o in self.obs[start:]]) for k in self.obs[0]},
            "action": np.stack(action),
            "reward": np.asarray(reward, np.float32),
            "unsafe": np.asarray(unsafe, np.float32),
            "terminal": np.asarray(terminal, np.float32),
        }


def save_episode(path, episode):
    """Append one episode to an HDF5 file, so an interrupted collection keeps its data."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as f:
        group = f.create_group(f"{len(f):05d}")
        for k, v in episode["obs"].items():
            group.create_dataset(f"obs/{k}", data=v, compression="lzf" if v.ndim == 4 else None)
        for k in ("action", "reward", "unsafe", "terminal"):
            group.create_dataset(k, data=episode[k])


def count_episodes(path):
    if not Path(path).exists():
        return 0
    with h5py.File(path, "r") as f:
        return len(f)


def load_episodes(path):
    with h5py.File(path, "r") as f:
        return [
            {"obs": {k: v[()] for k, v in g["obs"].items()}, **{k: g[k][()] for k in ("action", "reward", "unsafe", "terminal")}}
            for g in f.values()
        ]


class ReplayBuffer:
    """Ring buffer that stores every image once; the next observation is simply the next slot."""

    def __init__(self, capacity, device):
        self.capacity, self.device = capacity, device
        self.head, self.data = 0, None

    def _allocate(self, obs, action):
        def zeros(x):
            x = np.asarray(x)
            return np.zeros((self.capacity, *x.shape), x.dtype)

        self.data = {
            "obs": {k: zeros(v) for k, v in obs.items()},
            "action": zeros(np.asarray(action, np.float32)),
            **{k: np.zeros(self.capacity, np.float32) for k in ("reward", "unsafe", "terminal")},
        }
        self.valid = np.zeros(self.capacity, bool)  # Slot holds a complete transition.

    def start_episode(self, obs, action_dim):
        """Call after every reset, before the first `add`."""
        if self.data is None:
            self._allocate(obs, np.zeros(action_dim, np.float32))
        self._write_obs(obs)

    def _write_obs(self, obs):
        for k, v in obs.items():
            self.data["obs"][k][self.head] = v
        self.valid[self.head] = False

    def add(self, action, next_obs, reward, terminal, unsafe):
        """`action` must be the executed action, which may come from the recovery policy."""
        i = self.head
        self.data["action"][i] = action
        self.data["reward"][i], self.data["terminal"][i], self.data["unsafe"][i] = reward, terminal, unsafe
        self.head = (i + 1) % self.capacity
        self._write_obs(next_obs)
        self.valid[i] = True

    def end_episode(self):
        """Keeps the final observation and moves on to a fresh slot."""
        self.head = (self.head + 1) % self.capacity
        self.valid[self.head] = False

    def add_episode(self, ep):
        obs = [{k: v[t] for k, v in ep["obs"].items()} for t in range(len(ep["action"]) + 1)]
        self.start_episode(obs[0], ep["action"].shape[1])
        for t in range(len(ep["action"])):
            self.add(ep["action"][t], obs[t + 1], ep["reward"][t], ep["terminal"][t], ep["unsafe"][t])
        self.end_episode()

    def __len__(self):
        return 0 if self.data is None else int(self.valid.sum())

    def sample(self, n, pos_fraction=0.0, pos_window=1):
        """Uniform sample, except that `pos_fraction` of the batch is drawn from the last `pos_window`
        steps up to and including a violation."""
        valid = np.flatnonzero(self.valid)
        idx = np.random.choice(valid, n)
        if pos_fraction > 0:
            violations = valid[self.data["unsafe"][valid] > 0]
            k = int(pos_fraction * n)
            ends = np.random.choice(violations, k)
            early = (ends - np.random.randint(0, pos_window, k)) % self.capacity
            # Slots between episodes are not valid, so this keeps only steps of the same episode.
            same = [self.valid[(e - np.arange(pos_window)[: (e - s) % self.capacity + 1]) % self.capacity].all() for e, s in zip(ends, early)]
            idx[:k] = np.where(same, early, ends)
        nxt = (idx + 1) % self.capacity
        # Next logged action. The last step before a timeout has none and repeats its own action.
        nxt_a = np.where(self.valid[nxt], nxt, idx)

        def gpu(x):
            return torch.as_tensor(x).to(self.device, non_blocking=True)

        d = self.data
        return {
            "obs": {k: gpu(v[idx]) for k, v in d["obs"].items()},
            "next_obs": {k: gpu(v[nxt]) for k, v in d["obs"].items()},
            "next_action": gpu(d["action"][nxt_a]),
            **{k: gpu(d[k][idx]) for k in ("action", "reward", "unsafe", "terminal")},
        }


def buffer_from_episodes(episodes, device, consume=False):
    """`consume` empties the list on the way, so that large data sets are not held in memory twice."""
    buffer = ReplayBuffer(sum(len(e["action"]) + 1 for e in episodes) + 1, device)
    if consume:
        episodes.reverse()
        while episodes:
            buffer.add_episode(episodes.pop())
    for ep in episodes:
        buffer.add_episode(ep)
    return buffer


def concat_batches(a, b):
    return {k: concat_batches(a[k], b[k]) if isinstance(a[k], dict) else torch.cat([a[k], b[k]]) for k in a}
