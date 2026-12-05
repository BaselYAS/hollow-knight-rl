"""Policy: CNN(17x86x86) + MLP(numbers) -> concat -> MultiDiscrete heads (3,3,2,2,2) + value. Sizes from cfg['model'].
variant 'lean' = numbers restricted to non-spatial fields (hkgym.obs_v1.LEAN_FIELDS); CNN still used.
use_image False -> MLP only."""
import torch
import torch.nn as nn
from torch.distributions import Categorical

NVEC = (3, 3, 2, 2, 2)


class RunningNorm(nn.Module):
    """observation normaliser (running mean/var), stored in the checkpoint."""
    def __init__(self, n, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n)); self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4)); self.clip = clip

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean; tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class Policy(nn.Module):
    def __init__(self, num_dim, cfg):
        super().__init__()
        m = cfg
        self.use_image = m.get("use_image", True)
        ch = m.get("conv_channels", [32, 64, 64])
        hid = m.get("hidden", 256)
        self.num_norm = RunningNorm(num_dim)
        self.mlp = nn.Sequential(nn.Linear(num_dim, m.get("mlp_hidden", 128)), nn.ReLU(),
                                 nn.Linear(m.get("mlp_hidden", 128), m.get("mlp_hidden", 128)), nn.ReLU())
        feat = m.get("mlp_hidden", 128)
        if self.use_image:
            self.cnn = nn.Sequential(  # 86 -> 20 -> 9 -> 7
                nn.Conv2d(17, ch[0], 8, 4), nn.ReLU(),
                nn.Conv2d(ch[0], ch[1], 4, 2), nn.ReLU(),
                nn.Conv2d(ch[1], ch[2], 3, 1), nn.ReLU(), nn.Flatten())
            with torch.no_grad():
                n = self.cnn(torch.zeros(1, 17, 86, 86)).shape[1]
            self.cnn_fc = nn.Sequential(nn.Linear(n, m.get("cnn_out", 256)), nn.ReLU())
            feat += m.get("cnn_out", 256)
        self.hornet_crop = self.use_image and m.get("hornet_crop", False)
        if self.hornet_crop:  # small branch for the 2x32x32 Hornet pose crop (ch 17,18 top-left)
            self.crop_cnn = nn.Sequential(nn.Conv2d(2, 16, 4, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2), nn.ReLU(), nn.Flatten(),
                                          nn.Linear(32 * 7 * 7, m.get("crop_out", 128)), nn.ReLU())
            feat += m.get("crop_out", 128)
        self.trunk = nn.Sequential(nn.Linear(feat, hid), nn.ReLU())
        self.pi = nn.Linear(hid, sum(NVEC))
        self.v = nn.Linear(hid, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01); nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.v.weight, 1.0); nn.init.zeros_(self.v.bias)

    def forward(self, num, img=None):
        z = [self.mlp(self.num_norm(num))]
        if self.use_image:
            z.append(self.cnn_fc(self.cnn(img[:, :17])))
            if self.hornet_crop:
                z.append(self.crop_cnn(img[:, 17:19, :32, :32]))
        h = self.trunk(torch.cat(z, -1))
        return self.pi(h), self.v(h).squeeze(-1)

    def dists(self, logits):
        return [Categorical(logits=l) for l in torch.split(logits, NVEC, -1)]

    def act(self, num, img, action=None, greedy=False):
        logits, v = self(num, img)
        ds = self.dists(logits)
        if action is None:
            action = torch.stack([d.probs.argmax(-1) if greedy else d.sample() for d in ds], -1)
        logp = sum(d.log_prob(action[..., i]) for i, d in enumerate(ds))
        ent = sum(d.entropy() for d in ds)
        return action, logp, ent, v


class RND(nn.Module):
    """Random Network Distillation curiosity on the number vector (off in stage-1 config)."""
    def __init__(self, num_dim, out=64):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(num_dim, 128), nn.ReLU(), nn.Linear(128, out))
        self.target, self.pred = mk(), mk()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.norm = RunningNorm(num_dim)

    def forward(self, num):
        x = self.norm(num)
        return ((self.pred(x) - self.target(x)) ** 2).mean(-1)


def expand_num_input(state_dict, new_dim):
    """Stage 2a warm start: a checkpoint trained with fewer numeric inputs gets new inputs APPENDED (e.g. is_dojo).
    The first numeric layer (mlp.0) gets ZERO weight columns and the obs normaliser gets mean 0 / var 1 for them, so the
    expanded net computes exactly the same function as the old one (the new inputs have no effect until PPO trains them).
    Returns (new state_dict, number of columns added)."""
    sd = dict(state_dict)
    W = sd["mlp.0.weight"]; old = W.shape[1]; add = new_dim - old
    if add <= 0:
        return sd, 0
    sd["mlp.0.weight"] = torch.cat([W, torch.zeros(W.shape[0], add, dtype=W.dtype, device=W.device)], 1)
    m, v = sd["num_norm.mean"], sd["num_norm.var"]
    sd["num_norm.mean"] = torch.cat([m, torch.zeros(add, dtype=m.dtype, device=m.device)])
    sd["num_norm.var"] = torch.cat([v, torch.ones(add, dtype=v.dtype, device=v.device)])
    return sd, add
