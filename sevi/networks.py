"""Networks shared by the safety critic, the recovery policy and the task policy."""

import pickle
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESNET10_URL = "https://github.com/rail-berkeley/serl/releases/download/resnet10/resnet10_params.pkl"
RESNET10_CACHE = Path.home() / ".serl" / "resnet10_params.pkl"


# ---------------------------------------------------------------------------
# Frozen ResNet-10 (PyTorch port of the pretrained encoder released with SERL)
# ---------------------------------------------------------------------------
def _same_pad(x, value=0.0):
    """Flax 'SAME' padding for a 3x3 kernel with stride 2 on an even-sized input."""
    return F.pad(x, (0, 1, 0, 1), value=value)


class _Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.stride = stride
        self.conv0 = nn.Conv2d(c_in, c_out, 3, stride, padding=1 if stride == 1 else 0, bias=False)
        self.norm0 = nn.GroupNorm(4, c_out)
        self.conv1 = nn.Conv2d(c_out, c_out, 3, 1, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, c_out)
        self.has_proj = c_in != c_out
        if self.has_proj:
            self.conv_proj = nn.Conv2d(c_in, c_out, 1, stride, bias=False)
            self.norm_proj = nn.GroupNorm(4, c_out)

    def forward(self, x):
        y = _same_pad(x) if self.stride == 2 else x
        y = F.relu(self.norm0(self.conv0(y)))
        y = self.norm1(self.conv1(y))
        residual = self.norm_proj(self.conv_proj(x)) if self.has_proj else x
        return F.relu(residual + y)


class ResNet10(nn.Module):
    """Maps uint8 images (B, 128, 128, 3) to feature maps (B, 512, 4, 4). Never trained."""

    out_shape = (512, 4, 4)

    def __init__(self, pretrained=True):
        super().__init__()
        self.conv_init = nn.Conv2d(3, 64, 7, 2, padding=3, bias=False)
        self.norm_init = nn.GroupNorm(4, 64)
        self.blocks = nn.ModuleList([_Block(64, 64, 1), _Block(64, 128, 2), _Block(128, 256, 2), _Block(256, 512, 2)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if pretrained:
            self._load_serl_weights()
        self.requires_grad_(False)
        self._compiled = None

    @torch.no_grad()
    def forward(self, img):
        # Training batches use a compiled graph (about 3x faster). Single frames run eagerly.
        if len(img) < 64 or not img.is_cuda:
            return self._forward(img)
        if self._compiled is None:
            self._compiled = torch.compile(self._forward)
        with torch.autocast("cuda", torch.bfloat16):
            return self._compiled(img).float()

    def _forward(self, img):
        x = (img.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        x = F.relu(self.norm_init(self.conv_init(x)))
        x = F.max_pool2d(_same_pad(x, value=-torch.inf), 3, 2)
        for block in self.blocks:
            x = block(x)
        return x

    def _load_serl_weights(self):
        if not RESNET10_CACHE.exists():
            RESNET10_CACHE.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading ResNet-10 weights to {RESNET10_CACHE}")
            urllib.request.urlretrieve(RESNET10_URL, RESNET10_CACHE)
        with open(RESNET10_CACHE, "rb") as f:
            params = _NumpyUnpickler(f).load()

        def conv(module, p):
            module.weight.data.copy_(torch.from_numpy(p["kernel"].transpose(3, 2, 0, 1).copy()))

        def norm(module, p):
            module.weight.data.copy_(torch.from_numpy(p["scale"].copy()))
            module.bias.data.copy_(torch.from_numpy(p["bias"].copy()))

        conv(self.conv_init, params["conv_init"])
        norm(self.norm_init, params["norm_init"])
        for i, block in enumerate(self.blocks):
            p = params[f"ResNetBlock_{i}"]
            conv(block.conv0, p["Conv_0"]), norm(block.norm0, p["MyGroupNorm_0"])
            conv(block.conv1, p["Conv_1"]), norm(block.norm1, p["MyGroupNorm_1"])
            if block.has_proj:
                conv(block.conv_proj, p["conv_proj"]), norm(block.norm_proj, p["norm_proj"])


def _jax_array_to_numpy(fun, args, arr_state, _aval_state):
    array = fun(*args)
    array.__setstate__(arr_state)
    return array


class _NumpyUnpickler(pickle.Unpickler):
    """Reads SERL's pickled JAX arrays as NumPy arrays, so JAX is not a dependency.

    Only the array constructors are allowed, so the file cannot run other code.
    """

    def find_class(self, module, name):
        if name == "_reconstruct_array" and module.startswith("jax"):
            return _jax_array_to_numpy
        if module.startswith("numpy") and name in ("_reconstruct", "ndarray", "dtype", "scalar"):
            return super().find_class(module, name)
        if module.startswith("jax"):  # Shape metadata, unused.
            return lambda *a, **k: None
        raise pickle.UnpicklingError(f"Blocked {module}.{name}")


# ---------------------------------------------------------------------------
# Trainable parts
# ---------------------------------------------------------------------------
def random_shift(img, pad=4):
    """DrQ augmentation: pad by edge replication, then crop at a random offset per image."""
    b, h, w, _ = img.shape
    dy = torch.randint(0, 2 * pad + 1, (b, 1), device=img.device)
    dx = torch.randint(0, 2 * pad + 1, (b, 1), device=img.device)
    rows = (torch.arange(h, device=img.device) + dy - pad).clamp(0, h - 1)
    cols = (torch.arange(w, device=img.device) + dx - pad).clamp(0, w - 1)
    batch = torch.arange(b, device=img.device).view(b, 1, 1)
    return img[batch, rows.unsqueeze(2), cols.unsqueeze(1)]


def vary_scene(img, fraction):
    """Changes the look of a random `fraction` of a uint8 batch (B, H, W, 3): lighting, contrast, colour
    and up to three distractor blocks. The safety labels stay the same."""
    b, h, w, _ = img.shape
    dev = img.device

    def rand(low, high, *shape):
        return low + (high - low) * torch.rand(b, *shape, device=dev)

    x = img.float()
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * rand(0.6, 1.4, 1, 1, 1) + mean  # contrast
    x = x * rand(0.4, 1.7, 1, 1, 1) * rand(0.8, 1.2, 1, 1, 3)  # lighting, colour
    rows, cols = torch.arange(h, device=dev).view(1, h, 1), torch.arange(w, device=dev).view(1, 1, w)
    for _ in range(3):
        height, width = rand(h / 20, h / 5, 1, 1), rand(w / 20, w / 5, 1, 1)
        top, left = rand(0, 1, 1, 1) * (h - height), rand(0, 1, 1, 1) * (w - width)
        block = (rows >= top) & (rows < top + height) & (cols >= left) & (cols < left + width)
        block &= rand(0, 1, 1, 1) < 0.5
        x = torch.where(block.unsqueeze(-1), rand(0, 255, 1, 1, 3), x)
    chosen = rand(0, 1, 1, 1, 1) < fraction
    return torch.where(chosen, x.clamp(0, 255).to(img.dtype), img)


class ImageEncoder(nn.Module):
    """Frozen ResNet features -> learned spatial pooling -> one embedding per camera."""

    def __init__(self, cameras, backbone, image_dim=256, pool=8):
        super().__init__()
        self.cameras = sorted(cameras)  # Embeddings are concatenated, so the order must never vary.
        self.out_dim = len(self.cameras) * image_dim
        self._backbone = [backbone]  # In a list: shared and frozen, so kept out of state_dict.
        c, h, w = backbone.out_shape
        self.pool = nn.ParameterDict({k: nn.Parameter(torch.randn(c, h, w, pool) / (c * h * w) ** 0.5) for k in self.cameras})
        self.proj = nn.ModuleDict(
            {k: nn.Sequential(nn.Dropout(0.1), nn.Linear(c * pool, image_dim), nn.LayerNorm(image_dim), nn.Tanh()) for k in self.cameras}
        )

    @property
    def backbone(self):
        return self._backbone[0]

    def features(self, obs, augment=False, varied=0.0):
        """Frozen part. Compute once per batch and reuse across networks. `varied` is the share of
        images whose look is changed, see `vary_scene`."""
        out = {"state": obs["state"]}
        for k in self.cameras:
            if obs[k].dim() == 5:  # Stored by `views`: pick one version per sample.
                pick = torch.randint(0, obs[k].shape[1], (len(obs[k]),), device=obs[k].device)
                out[k] = obs[k][torch.arange(len(pick), device=pick.device), pick].float()
                continue
            img = vary_scene(obs[k], varied) if varied > 0 else obs[k]
            out[k] = self.backbone(random_shift(img) if augment else img)
        return out

    def views(self, obs, n):
        """Replaces the images of a batch of observations (NumPy) by the frozen features of `n` randomly
        shifted versions. Stored in a replay buffer, they save running the ResNet at every update."""
        out = {"state": obs["state"]}
        for k in self.cameras:
            img = torch.as_tensor(obs[k], device=self.backbone.mean.device)
            feats = [self.backbone(random_shift(img)).to(torch.float16) for _ in range(n)]
            out[k] = torch.stack(feats, dim=1).cpu().numpy()
        return out

    def forward(self, feats):
        if not self.cameras:  # State only.
            return feats["state"][:, :0]
        x = [self.proj[k](torch.einsum("bchw,chwp->bcp", feats[k], self.pool[k]).flatten(1)) for k in self.cameras]
        return torch.cat(x, dim=-1)


class ObsEncoder(ImageEncoder):
    """Image embeddings plus an embedding of the robot state, as in SERL. Without cameras, only the state."""

    def __init__(self, cameras, state_dim, backbone, state_latent=64):
        super().__init__(cameras, backbone)
        self.out_dim += state_latent
        self.state = nn.Sequential(StateScale(state_dim), nn.Linear(state_dim, state_latent), nn.LayerNorm(state_latent), nn.Tanh())

    def forward(self, feats):
        return torch.cat([super().forward(feats), self.state(feats["state"])], dim=-1)


class EnsembleLinear(nn.Module):
    """`n` independent linear layers evaluated in parallel on inputs (n, B, d_in)."""

    def __init__(self, n, d_in, d_out):
        super().__init__()
        layers = [nn.Linear(d_in, d_out) for _ in range(n)]
        self.weight = nn.Parameter(torch.stack([l.weight.detach() for l in layers]))
        self.bias = nn.Parameter(torch.stack([l.bias.detach() for l in layers]))

    def forward(self, x):
        return torch.baddbmm(self.bias.unsqueeze(1), x, self.weight.transpose(1, 2))


class EnsembleMLP(nn.Module):
    """`n` independent MLPs with LayerNorm. (B, d_in) -> (n, B, d_out)."""

    def __init__(self, n, d_in, d_out, hidden=(256, 256), act=nn.Tanh):
        super().__init__()
        self.n = n
        layers, d = [], d_in
        for h in hidden:
            layers += [EnsembleLinear(n, d, h), nn.LayerNorm(h), act()]
            d = h
        self.net = nn.Sequential(*layers, EnsembleLinear(n, d, d_out))

    def forward(self, x):
        return self.net(x.unsqueeze(0).expand(self.n, -1, -1))


def mlp(d_in, d_out, hidden=(256, 256), act=nn.Tanh):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), act()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class StateScale(nn.Module):
    """Brings every state entry to a similar size. Without it a block sliding 3 cm is drowned out by
    velocities that are ten times larger. The scale comes from data and is saved with the network."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def forward(self, state):
        return ((state - self.mean) / self.std).clamp(-5, 5)


def fit_state_scale(episodes, *networks, floor=0.01):
    """Set the scale of all StateScale layers from recorded episodes. Call before training."""
    states = np.concatenate([ep["obs"]["state"] for ep in episodes])
    mean, std = states.mean(0), np.maximum(states.std(0), floor)
    for net in networks:
        for layer in net.modules():
            if isinstance(layer, StateScale):
                layer.mean.copy_(torch.as_tensor(mean)), layer.std.copy_(torch.as_tensor(std))


@torch.no_grad()
def soft_update(target, source, tau):
    for t, s in zip(target.parameters(), source.parameters()):
        t.lerp_(s, tau)


def to_tensor_obs(obs, device):
    """One environment observation -> batch of one on `device`."""
    return {k: torch.as_tensor(np.asarray(v), device=device).unsqueeze(0) for k, v in obs.items()}
