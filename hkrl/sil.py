"""Self-Imitation Learning (Oh et al. 2018) for the PPO trainer - "rare great fights must keep teaching".

SILBuffer keeps the best REAL training fights (by undiscounted episode return) in RAM, per step:
  num (float32), img (float16 - same precision the PPO rollout buffer uses; the velocity channels are continuous so uint8
  would be lossy), act (int64 x5), rew (env reward, no RND bonus / no truncation bootstrap), R (discounted return-to-go),
  prio (max(R - V, 0) in raw reward units; refreshed with the current critic every time a step is sampled).
Size is capped two ways: `capacity` episodes AND `max_steps` steps in total (the RAM budget). When either cap is exceeded
the episode with the LOWEST return is dropped (if that is the newcomer, it is simply not kept).
Sampling: P(step) ~ (prio + prio_eps) ^ alpha  (prioritised like the paper; no importance weights).
sil_loss(): -log pi(a|s) * max(R_n - V, 0) + vf_coef * 0.5 * max(R_n - V, 0)^2, R_n = R normalised with PPO's vnorm."""
import numpy as np
import torch


def discounted_returns(rew, gamma):
    R = np.zeros(len(rew), np.float64); acc = 0.0
    for t in range(len(rew) - 1, -1, -1):
        acc = float(rew[t]) + gamma * acc; R[t] = acc
    return R.astype(np.float32)


def step_bytes(num_dim, img_shape):
    """RAM per stored step: img fp16 + num fp32 + act 5xint64 + rew/R/prio fp32."""
    return int(np.prod(img_shape)) * 2 + num_dim * 4 + 5 * 8 + 3 * 4


class SILBuffer:
    def __init__(self, capacity=150, max_steps=8000, gamma=0.995, wins_only=True, min_return=None,
                 alpha=0.6, prio_eps=1.0, seed=0):
        self.capacity, self.max_steps, self.gamma = int(capacity), int(max_steps), float(gamma)
        self.wins_only, self.min_return = bool(wins_only), (None if min_return is None else float(min_return))
        self.alpha, self.prio_eps = float(alpha), float(prio_eps)
        self.eps = []            # list of episode dicts
        self.steps = 0
        self.added = self.rejected = 0
        self._next_id = 0
        self.rng = np.random.default_rng(seed)   # own RNG: never touches the global numpy / torch streams

    # ---------- filling ----------
    def eligible(self, ret, win):
        if self.wins_only and not win:
            return False
        if self.min_return is not None and ret < self.min_return:
            return False
        return True

    def add(self, num, img, act, rew, val, win):
        """One finished fight. num [T,nd], img [T,C,H,W], act [T,5], rew [T] env reward, val [T] rollout V (raw units).
        Returns True if the fight is in the buffer afterwards."""
        rew = np.asarray(rew, np.float32); T = len(rew); ret = float(rew.sum())
        if T == 0 or T > self.max_steps or not self.eligible(ret, win):
            self.rejected += 1; return False
        # cheap pre-check: full and not better than the worst kept fight -> skip the copy
        if self.eps and len(self.eps) >= self.capacity and ret <= min(e["ret"] for e in self.eps):
            self.rejected += 1; return False
        R = discounted_returns(rew, self.gamma)
        e = {"id": self._next_id, "ret": ret, "len": T, "win": bool(win),
             "num": np.asarray(num, np.float32).copy(), "img": np.asarray(img, np.float16).copy(),
             "act": np.asarray(act, np.int64).copy(), "rew": rew.copy(), "R": R,
             "prio": np.maximum(R - np.asarray(val, np.float32), 0.0).astype(np.float32)}
        self._next_id += 1
        self.eps.append(e); self.steps += T
        while len(self.eps) > self.capacity or self.steps > self.max_steps:
            worst = min(range(len(self.eps)), key=lambda i: (self.eps[i]["ret"], -self.eps[i]["id"]))  # tie: newest goes
            self.steps -= self.eps[worst]["len"]; self.eps.pop(worst)
        kept = any(x is e for x in self.eps)
        if kept: self.added += 1
        else: self.rejected += 1
        return kept

    # ---------- sampling ----------
    def sample(self, n):
        """-> list of (episode index, step index) pairs, prioritised by max(R - V, 0)."""
        p = np.concatenate([e["prio"] for e in self.eps]).astype(np.float64)
        w = (p + self.prio_eps) ** self.alpha; w /= w.sum()
        flat = self.rng.choice(len(p), size=n, replace=True, p=w)
        off = np.cumsum([0] + [e["len"] for e in self.eps])
        ei = np.searchsorted(off, flat, side="right") - 1
        return ei, flat - off[ei]

    def gather(self, ei, ti, dev):
        num = torch.from_numpy(np.stack([self.eps[i]["num"][t] for i, t in zip(ei, ti)])).to(dev)
        img = torch.from_numpy(np.stack([self.eps[i]["img"][t] for i, t in zip(ei, ti)])).to(dev).float()
        act = torch.from_numpy(np.stack([self.eps[i]["act"][t] for i, t in zip(ei, ti)])).to(dev)
        R = torch.from_numpy(np.array([self.eps[i]["R"][t] for i, t in zip(ei, ti)], np.float32)).to(dev)
        return num, img, act, R

    def update_prio(self, ei, ti, prio):
        for i, t, q in zip(ei, ti, prio):
            self.eps[i]["prio"][t] = max(float(q), 0.0)

    # ---------- stats ----------
    def nbytes(self):
        return sum(sum(e[k].nbytes for k in ("num", "img", "act", "rew", "R", "prio")) for e in self.eps)

    def stats(self):
        return {"sil_buf_eps": len(self.eps), "sil_buf_steps": self.steps,
                "sil_buf_mean_return": float(np.mean([e["ret"] for e in self.eps])) if self.eps else 0.0,
                "sil_buf_min_return": float(min(e["ret"] for e in self.eps)) if self.eps else 0.0,
                "sil_buf_gb": self.nbytes() / 1e9}


def sil_loss(lp, v, R_n, vf_coef):
    """lp = log pi(a|s) of the stored action, v = V(s) (normalised), R_n = normalised return. -> (loss, pg, vl, frac_pos)
    Both terms are zero for steps with R_n <= V (the fight was not better than expected there)."""
    diff = R_n - v
    pos = torch.clamp(diff, min=0.0)
    pg = -(lp * pos.detach()).mean()
    vl = 0.5 * (pos ** 2).mean()
    return pg + vf_coef * vl, pg, vl, float((diff > 0).float().mean())
