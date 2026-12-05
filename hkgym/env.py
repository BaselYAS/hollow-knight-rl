import base64
import json
import os
import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .client import HkClient, launch_game

INF = np.inf
DEFAULT_DISCRETE = [
    {}, {"move": -1}, {"move": 1}, {"jump": True}, {"attack": True},
    {"move": -1, "attack": True}, {"move": 1, "attack": True},
    {"move": -1, "jump": True}, {"move": 1, "jump": True},
    {"move": -1, "dash": True}, {"move": 1, "dash": True},
    {"cast": True}, {"vert": 1, "attack": True}, {"vert": -1, "attack": True},
]


class EpisodeLogger:
    def __init__(self, path):
        self.path = path
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    def log(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _default_reward(prev, obs, info):
    dmg = max(0, prev["hornet"]["hp"] - obs["hornet"]["hp"]) if prev else 0
    lost = max(0, prev["knight"]["hp"] - obs["knight"]["hp"]) if prev else 0
    return (0.1 * dmg - 1.0 * lost + 10.0 * bool(obs.get("win"))
            - 10.0 * bool(obs.get("loss")) - 0.001)


class HkGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, frame_skip=4, action_set="multi", discrete_actions=None,
                 obs_mode="dict", image=False, image_size=64, max_hazards=8,
                 reward_fn=None, max_episode_steps=5000, auto_launch=True,
                 client=None, loadout=None, timescale=1.0, log_path=None, uncapped=True):
        self.uncapped = uncapped
        self.frame_skip, self.action_set, self.obs_mode = frame_skip, action_set, obs_mode
        self.image, self.image_size, self.max_hazards = image, image_size, max_hazards
        self.reward_fn = reward_fn or _default_reward
        self.max_episode_steps, self.loadout, self.timescale = max_episode_steps, loadout, timescale
        self.discrete_actions = discrete_actions or DEFAULT_DISCRETE
        self.logger = EpisodeLogger(log_path) if log_path else None
        self.state_vocab = {}
        self.hazard_vocab = {}
        if client is None:
            if auto_launch:
                launch_game()
            client = HkClient().connect(retries=5, delay=1)
        self.client = client
        self._configured = False

        if action_set == "multi":
            self.action_space = spaces.MultiDiscrete([3, 3, 2, 2, 2, 2])
        elif action_set == "discrete":
            self.action_space = spaces.Discrete(len(self.discrete_actions))
        else:
            raise ValueError(action_set)

        def box(n):
            return spaces.Box(-INF, INF, (n,), np.float32)
        H = max_hazards
        d = {"knight": box(13), "hornet": box(10), "knight_to_hornet": box(2),
             "hazards": box(H * 5), "hazard_mask": spaces.Box(0, 1, (H,), np.float32),
             "arena": box(4), "fight_time": box(1)}
        if image:
            d["image"] = spaces.Box(0, 255, (image_size, image_size, 1), np.uint8)
        self._dict_space = spaces.Dict(d)
        if obs_mode == "dict":
            self.observation_space = self._dict_space
        else:
            n = sum(v.shape[0] for k, v in d.items() if k != "image")
            self.observation_space = box(n)
        self._prev = None
        self._reset_stats()

    def _vid(self, vocab, s):
        if s not in vocab:
            vocab[s] = len(vocab) + 1
        return vocab[s]

    def _reset_stats(self):
        self._steps = 0
        self._ret = 0.0
        self._dealt = 0
        self._taken = 0

    def _convert(self, o):
        k, h = o["knight"], o["hornet"]
        f = np.float32
        kv = [k["x"], k["y"], k["vx"], k["vy"], k["facing"], k["grounded"], k["dashing"],
              k["invuln"], k["attacking"], k["casting"], k["hp"], k["max_hp"], k["soul"]]
        hv = [h["present"], h["x"], h["y"], h["vx"], h["vy"], h["facing"], h["hp"], h["max_hp"],
              self._vid(self.state_vocab, h.get("state", "")), h.get("state_time", 0.0)]
        haz = np.zeros((self.max_hazards, 5), f)
        mask = np.zeros(self.max_hazards, f)
        for i, z in enumerate(o.get("hazards", [])[:self.max_hazards]):
            haz[i] = [self._vid(self.hazard_vocab, z["type"]), z["x"] - k["x"], z["y"] - k["y"],
                      z["vx"], z["vy"]]
            mask[i] = 1
        a = o["arena"]
        d = {"knight": np.array(kv, f), "hornet": np.array(hv, f),
             "knight_to_hornet": np.array([h["x"] - k["x"], h["y"] - k["y"]], f),
             "hazards": haz.reshape(-1), "hazard_mask": mask,
             "arena": np.array([a["xmin"], a["xmax"], a["ymin"], a["ymax"]], f),
             "fight_time": np.array([o.get("fight_time", 0.0)], f)}
        if self.image:
            w, hh = o.get("image_w", self.image_size), o.get("image_h", self.image_size)
            if "image" in o:
                d["image"] = np.frombuffer(base64.b64decode(o["image"]), np.uint8).reshape(hh, w, 1).copy()
            else:
                d["image"] = np.zeros((self.image_size, self.image_size, 1), np.uint8)
        if self.obs_mode == "flat":
            return np.concatenate([v.reshape(-1) for kk, v in d.items() if kk != "image"]).astype(f)
        return d

    def _action_dict(self, a):
        if self.action_set == "discrete":
            m = self.discrete_actions[int(a)]
            base = {"move": 0, "vert": 0, "jump": False, "attack": False, "dash": False,
                    "cast": False, "focus": False}
            base.update(m)
            return base
        a = [int(x) for x in a]
        return {"move": a[0] - 1, "vert": a[1] - 1, "jump": bool(a[2]), "attack": bool(a[3]),
                "dash": bool(a[4]), "cast": bool(a[5]), "focus": False}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if not self._configured:
            self.client.config(lockstep=True, timescale=self.timescale, frame_skip=self.frame_skip, uncapped=self.uncapped)
            self._configured = True
        t0 = time.time()
        raw = self.client.reset(self.loadout)
        self.last_reset_time = time.time() - t0
        self._prev = raw
        self._reset_stats()
        self._xr = [raw["knight"]["x"], raw["knight"]["x"], raw["knight"]["y"], raw["knight"]["y"]]
        return self._convert(raw), {"raw": raw, "hornet_state": raw["hornet"].get("state", "")}

    def step(self, action):
        raw = self.client.step(self._action_dict(action), self.frame_skip, self.image, self.image_size)
        prev = self._prev
        info = {"raw": raw, "hornet_state": raw["hornet"].get("state", "")}
        r = float(self.reward_fn(prev, raw, info))
        self._steps += 1
        self._ret += r
        self._dealt += max(0, prev["hornet"]["hp"] - raw["hornet"]["hp"])
        self._taken += max(0, prev["knight"]["hp"] - raw["knight"]["hp"])
        self._prev = raw
        kx, ky = raw["knight"]["x"], raw["knight"]["y"]
        self._xr = [min(self._xr[0], kx), max(self._xr[1], kx), min(self._xr[2], ky), max(self._xr[3], ky)]
        term = bool(raw.get("done"))
        trunc = (not term) and self._steps >= self.max_episode_steps
        if term or trunc:
            ep = {"return": self._ret, "length": self._steps, "win": bool(raw.get("win")),
                  "kill_time": raw.get("kill_time"), "damage_dealt": self._dealt,
                  "damage_taken": self._taken, "truncated": trunc, "error": raw.get("error"),
                  "hits_dealt": raw.get("hits_dealt"), "hits_taken": raw.get("hits_taken"),
                  "knight_range": [round(v, 2) for v in self._xr]}
            info["episode"] = ep
            if self.logger:
                self.logger.log(ep)
        return self._convert(raw), r, term, trunc, info

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass
