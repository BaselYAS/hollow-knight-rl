"""Gym-style env for v1: mod backend (HkClient or tests.fake_hk.FakeHkClient) + ObsBuilderV1 + Stage1Reward + detector.
Step cap = truncation (trainer bootstraps). Robustness: backend errors -> episode truncated with info['crash']=True and
an optional relaunch hook is called."""
import random
import time
import numpy as np
from hkgym.obs_v1 import ObsBuilderV1
from .reward import Stage1Reward
from .detector import ExploitDetector

NVEC = (3, 3, 2, 2, 2)  # move L/0/R, aim down/0/up, jump, attack, dash


def action_dict(a):
    return {"move": int(a[0]) - 1, "vert": int(a[1]) - 1, "jump": bool(a[2]), "attack": bool(a[3]), "dash": bool(a[4])}


class HkEnvV1:
    def __init__(self, client, cfg, relaunch=None):
        e = cfg["env"]
        self.client, self.relaunch = client, relaunch
        self.frame_skip, self.max_steps = e["frame_skip"], e["max_episode_steps"]
        self.loadout = e.get("loadout")
        self.check_masks = bool(e.get("check_masks", False))   # stage 3: reset obs must show the loadout's mask count
        self.builder = ObsBuilderV1(self.frame_skip, cfg["model"].get("variant", "full"),
                                     cfg["model"].get("use_image", True) and cfg["model"].get("hornet_crop", False),
                                     fight_timer=cfg["model"].get("fight_timer", False),
                                     mode_input=cfg["model"].get("mode_input", False))
        # stage 2a dojo: endless fight (mod keeps Knight + Hornet alive), fixed length, then truncation
        self.dojo_cfg = dict(cfg.get("dojo") or {})
        self.dojo_on = bool(self.dojo_cfg.get("enabled", False))
        self.is_dojo = False
        # stage 2a FINAL: consecutive dojo slots continue the SAME fight (no scene reload, chain keeps running)
        self.continuous = self.dojo_on and bool(self.dojo_cfg.get("continuous", False))
        self.slot_timer = bool(self.dojo_cfg.get("slot_timer", True))
        self.clock = 0          # steps since the last fresh reset (reward clock; runs on across dojo slots)
        self._dd0 = self._dt0 = 0   # mod counters (dmg dealt / taken) at the slot start -> per-slot numbers
        self._rng = random.Random(cfg.get("seed", 0) + 7)
        self.reward = Stage1Reward(cfg.get("reward"))
        self.detector = ExploitDetector(cfg.get("detector"))
        self.realtime = False
        self._configured = False
        rc = cfg.get("recording", {}) or {}
        self.bb = {"seconds": rc.get("blackbox_seconds", 30), "height": rc.get("blackbox_height", 360)} if rc.get("blackbox", True) else None
        # speed round - every switch defaults to the old behaviour (nothing extra is sent)
        sp = dict(cfg.get("speed") or {})
        stride = int(sp.get("blackbox_stride", 1) or 1)
        if self.bb is not None and stride > 1:
            self.bb["stride"] = stride          # mod keeps every Nth frame in the black box (60/N fps clip)
        self.screen = sp.get("screen") or None  # {"width","height","mode"} game window while training (mod restores it on disconnect)
        self.prof = {"step_s": 0.0, "steps": 0, "reset_s": 0.0, "resets": 0} if sp.get("profile", False) else None

    def set_realtime(self, on):
        self.realtime = on
        self.client.request({"cmd": "config", "realtime": bool(on)})

    def episode_loadout(self, dojo):
        """real fight -> the config loadout unchanged; dojo -> + {"dojo": true} (+ optional random start x)."""
        if not dojo:
            return self.loadout
        lo = dict(self.loadout or {}); lo["dojo"] = True
        if self.dojo_cfg.get("random_start", False):
            x0, x1 = self.dojo_cfg.get("start_x_range", [lo.get("arena_xmin", 14.0) + 3, lo.get("arena_xmax", 40.0) - 3])
            lo["start_x"] = round(self._rng.uniform(x0, x1), 2)
        return lo

    def reset(self, dojo=False):
        dojo = bool(dojo) and self.dojo_on
        self.is_dojo = dojo
        if not self._configured:
            self.client.request({"cmd": "config", "lockstep": True, "timescale": 1.0, "uncapped": not self.realtime})
            self._configured = True
            if self.screen:
                try:
                    self.client.request({"cmd": "config", "screen": dict(self.screen)})
                    print("[env] screen", self.screen, flush=True)
                except Exception as ex:
                    print("[env] screen config failed", ex, flush=True)
            if self.bb:  # 360p ~30 s rolling buffer of displayed frames (UPDATE 4 answer)
                try:
                    r = self.client.request({"cmd": "blackbox", "enable": True, **self.bb})
                    print("[env] blackbox", r, flush=True)
                except Exception as ex:
                    print("[env] blackbox enable failed", ex, flush=True)
        t0 = time.perf_counter() if self.prof is not None else 0.0
        r = self.client.request({"cmd": "reset", "loadout": self.episode_loadout(dojo)})
        if self.prof is not None:
            self.prof["reset_s"] += time.perf_counter() - t0; self.prof["resets"] += 1
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        obs = r["obs"]
        if self.check_masks:
            self.verify_masks(obs)
        self.builder.reset(); self.builder.is_dojo = float(dojo)
        self.builder.time_offset = 0.0
        self.clock = 0; self._dd0 = self._dt0 = 0
        if self.dojo_on:
            self.reward.reset(obs, dojo=dojo)
        else:
            self.reward.reset(obs)
        self.detector.reset()
        self.t = 0
        self.ep_max_steps = int(round(self.dojo_cfg.get("episode_s", 60.0) * 60.0 / self.frame_skip)) if dojo else self.max_steps
        self.ep = {"return": 0.0, "dmg_dealt": 0, "dmg_taken": 0, "len": 0, "win": False, "kill_time": None,
                   "terms": {}}
        if self.dojo_on:
            self.ep["mode"] = "dojo" if dojo else "real"
        self._last_raw = obs
        r = self.client.request({"cmd": "step", "action": {}, "frames": self.frame_skip, "vision": True})
        return self.builder.build(r["obs"])

    def verify_masks(self, obs):
        """stage 3: the mod sets PlayerData maxHealth/health from loadout.masks; the reset obs
        reports them (knight max_hp / hp). A mismatch means the fight is NOT the one we think -> stop loudly."""
        want = int((self.loadout or {}).get("masks", 5)); k = obs.get("knight") or {}
        got = (k.get("max_hp"), k.get("hp"))
        if got != (want, want):
            raise RuntimeError(f"masks check FAILED: loadout masks={want}, game max_hp/hp={got}" + (f" (env {self.tag})" if getattr(self, "tag", "") else ""))
        if not getattr(self, "_masks_ok_logged", False):
            print(f"[env{getattr(self, 'tag', '')}] masks check ok: {want} masks (max_hp={got[0]} hp={got[1]})", flush=True); self._masks_ok_logged = True

    def can_continue(self, term, trunc, info):
        """stage 2a final: the next slot can just continue this fight (dojo slot ran out its time, nothing broke)."""
        return bool(self.continuous and self.is_dojo and trunc and not term and not info.get("crash"))

    def continue_slot(self, o):
        """Start a new dojo slot WITHOUT a scene reset: only bookkeeping (episode dict, step counter, detector flags,
        per-slot chain stats, per-slot dmg offsets, slot-relative fight timer). The reward's chain state is NOT reset.
        o = the last observation (returned with its fight-timer input re-based to the new slot)."""
        raw = self._last_raw; ri = raw.get("reward_info") or {}
        self._dd0 = ri.get("dmg_dealt", 0); self._dt0 = ri.get("dmg_taken", 0)
        if self.slot_timer:
            self.builder.time_offset = float(raw.get("fight_time") or 0.0)
            if self.builder.fight_timer:
                o = {"num": np.array(o["num"], copy=True), "img": o["img"]}
                o["num"][self.builder.num_dim - 1 - (1 if self.builder.mode_input else 0)] = 0.0
        self.detector.reset()
        if hasattr(self.reward, "slot_stats_reset"):
            self.reward.slot_stats_reset()
        self.t = 0
        self.ep = {"return": 0.0, "dmg_dealt": 0, "dmg_taken": 0, "len": 0, "win": False, "kill_time": None,
                   "terms": {}, "mode": "dojo", "continued": True}
        return o

    def step(self, a):
        t0 = time.perf_counter() if self.prof is not None else 0.0
        try:
            r = self.client.request({"cmd": "step", "action": action_dict(a), "frames": self.frame_skip, "vision": True})
            if self.prof is not None:
                self.prof["step_s"] += time.perf_counter() - t0; self.prof["steps"] += 1
            if not r.get("ok"):
                raise RuntimeError(r.get("error"))
        except Exception as ex:  # crash / disconnect -> truncate, relaunch hook
            if self.relaunch:
                self.client = self.relaunch() or self.client
                self._configured = False
            info = {"crash": str(ex), "episode": self.ep, "flags": self.detector.flags}
            return self.builder.build(self._last_raw), 0.0, False, True, info
        obs = r["obs"]; self._last_raw = obs
        self.t += 1; self.clock += 1
        self.builder.push_action(a)
        weird = self.detector.check_step(obs, self.t)
        rew, terms = self.reward(obs, weird=weird, steps_left=max(0, self.ep_max_steps - self.t), elapsed_s=(self.clock if self.continuous else self.t) * self.frame_skip / 60.0)
        term = bool(obs.get("done")) or weird
        trunc = (not term) and self.t >= self.ep_max_steps
        e = self.ep
        e["return"] += rew; e["len"] = self.t
        # hit timing (game seconds) for tuning the stage-2 combo timer
        ts = round(self.t * self.frame_skip / 60.0, 3)
        dd = obs["reward_info"]["dmg_dealt"] - self._dd0; dt = obs["reward_info"]["dmg_taken"] - self._dt0
        if dd > e["dmg_dealt"]: e.setdefault("hit_t", []).append(ts)
        if dt > e["dmg_taken"]: e.setdefault("hurt_t", []).append(ts)
        if self.t % 5 == 0:   # 3x per game second: Knight + Hornet x (to separate "she ran away" gaps from "it didn't chase")
            e.setdefault("kx", []).append(round(float(obs["knight"]["x"]), 2))
            e.setdefault("hx", []).append(round(float(obs.get("hornet", {}).get("x", 0)), 2))
        e["dmg_dealt"] = dd; e["dmg_taken"] = dt
        for k, v in terms.items():
            e["terms"][k] = e["terms"].get(k, 0.0) + v
        if obs.get("win") and not self.is_dojo:
            e["win"], e["kill_time"] = True, obs.get("kill_time")
        if (self.reward.w.get("mode") == "combo"):
            e["combo_max"] = round(self.reward.combo_max, 3)
        if self.reward.w.get("mode") == "chain":   # stage 2a final: chain stats of this slot (shown with the reward terms)
            rw = self.reward
            e["chain_max"] = rw.chain_max; e["chain_mean"] = round(rw.chain_sum / rw.chain_n, 3) if rw.chain_n else 0.0
            e["combo_max"] = rw.chain_max
            e["terms"]["chain_max"] = float(rw.chain_max); e["terms"]["chain_mean"] = float(e["chain_mean"])
        info = {"episode": e, "flags": self.detector.flags, "terms": terms}
        return self.builder.build(obs), rew, term, trunc, info
