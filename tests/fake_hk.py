"""Synthetic HkGym backend: same request API as hkgym.client.HkClient, payload per docs/PROTOCOL_v1_vision.md.
Knight/Hornet/needle/spheres move as boxes in a 26x14 arena; Hornet takes damage when the Knight attacks nearby."""
import base64
import math
import numpy as np

ARENA = {"xmin": 14.0, "xmax": 40.0, "ymin": 27.0, "ymax": 41.0}


class FakeHkClient:
    def __init__(self, seed=0, hornet_hp=900, fight_frames=3000, cheat=None):
        self.rng = np.random.default_rng(seed)
        self.hornet_max, self.fight_frames, self.cheat = hornet_hp, fight_frames, cheat
        self.realtime = False
        self.blackbox_dumps = []

    # --- API ---
    def config(self, **kw):
        if "realtime" in kw:
            self.realtime = bool(kw["realtime"])
        return {"ok": True}

    def request(self, req):
        c = req.get("cmd")
        if c == "reset":
            return {"ok": True, "obs": self.reset(req.get("loadout"))}
        if c == "step":
            return {"ok": True, "obs": self.step(req.get("action"), req.get("frames", 4), req.get("vision", False))}
        if c == "config":
            return self.config(**{k: v for k, v in req.items() if k != "cmd"})
        if c == "blackbox_dump":
            self.blackbox_dumps.append(req["path"])
            return {"ok": True, "frames": 1800}
        return {"ok": True}

    def reset(self, loadout=None):
        self.f = 0
        self.k = np.array([20.0, 28.0]); self.kv = np.zeros(2)
        self.h = np.array([34.0, 28.0]); self.hv = np.zeros(2)
        lo = loadout or {}
        self.max_masks = int(lo.get("masks", 5))   # stage 3: the mod applies loadout.masks (maxHealth + health)
        self.hp, self.masks = self.hornet_max, self.max_masks
        self.dmg_dealt = self.dmg_taken = self.hits_dealt = self.hits_taken = 0
        self.attacking = 0; self.events = []
        self.done = self.win = self.loss = False
        self.idle = 0.0
        lo = loadout or {}
        self.dojo = bool(lo.get("dojo", False))   # stage 2a: mod keeps both alive (HP refilled), hits still counted
        self.resets = getattr(self, "resets", []) + [dict(lo)]
        if lo.get("start_x") is not None:
            self.k[0] = float(np.clip(lo["start_x"], 15, 39))
        return self._obs(True)

    def step(self, action, frames=4, vision=True):
        a = action or {}
        mv, vt = a.get("move", 0), a.get("vert", 0)
        self.kv[0] = 8.3 * mv
        if a.get("jump") and self.k[1] <= 28.01:
            self.kv[1] = 15
        if a.get("dash"):
            self.kv[0] = 20 * (mv or 1)
        self.attacking = 4 if a.get("attack") else max(0, self.attacking - 1)
        self.events = []
        for _ in range(frames):
            self.f += 1
            dt = 1 / 60
            self.kv[1] -= 50 * dt
            self.k += self.kv * dt
            if self.k[1] < 28:
                self.k[1], self.kv[1] = 28, 0
            self.k[0] = np.clip(self.k[0], 15, 39)
            t = self.f / 60
            if self.cheat != "idle":
                self.h = np.array([27 + 9 * math.cos(t * 0.7), 28 + 4 * abs(math.sin(t * 1.3))])
                self.hv = np.array([-6.3 * math.sin(t * 0.7), 5.2 * math.cos(t * 1.3) * np.sign(math.sin(t * 1.3))])
            else:
                self.idle += dt
            if self.cheat == "oob":
                self.k[1] = 60
        dist = np.linalg.norm(self.k - self.h)
        if (a.get("attack") and dist < 3) or self.cheat == "fastkill":
            dmg = 21
            self.hp -= dmg; self.dmg_dealt += dmg; self.hits_dealt += 1
            self.events.append({"frame": self.f, "amount": dmg,
                                "source": "Slash" if self.cheat != "weirddmg" else "Spike Collider", "attack_type": "Nail"})
        nd = np.linalg.norm(self.k - self._needle())
        if (dist < 1.2 or nd < 1.0) and self.f % 40 < frames:
            self.masks -= 1; self.dmg_taken += 1; self.hits_taken += 1
        if self.dojo:   # mod: Knight HP set back up, Hornet HP refilled below half (never dies)
            self.masks = self.max_masks
            if self.hp < self.hornet_max / 2: self.hp = self.hornet_max
        if self.hp <= 0:
            self.done = self.win = True
        elif self.masks <= 0:
            self.done = self.loss = True
        return self._obs(vision)

    # --- helpers ---
    def _needle(self):
        t = self.f / 60
        return np.array([27 + 12 * math.sin(t * 2.1), 31 + 3 * math.cos(t)])

    def _spheres(self):
        t = self.f / 60
        return [np.array([self.h[0] + 2.5 * math.cos(t * 3 + i * 2.1), self.h[1] + 2 + 2.5 * math.sin(t * 3 + i * 2.1)])
                for i in range(3)]

    def _px(self, c, w, h):
        A = ARENA
        sx, sy = 86 / (A["xmax"] - A["xmin"]), 86 / (A["ymax"] - A["ymin"])
        return ((c[0] - w / 2 - A["xmin"]) * sx, (A["ymax"] - c[1] - h / 2) * sy,
                (c[0] + w / 2 - A["xmin"]) * sx, (A["ymax"] - c[1] + h / 2) * sy)

    def _obj(self, typ, c, w, h, v):
        x0, y0, x1, y1 = self._px(c, w, h)
        return {"type": typ, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "vx": float(v[0]), "vy": float(v[1]),
                "wx": float(c[0]), "wy": float(c[1])}

    def _obs(self, vision):
        nd = self._needle(); sph = self._spheres()
        nv = np.array([25.2 * math.cos(self.f / 60 * 2.1), -3 * math.sin(self.f / 60)])
        hz = [{"type": "Needle", "kind": "needle", "x": nd[0], "y": nd[1], "vx": nv[0], "vy": nv[1], "w": 2.4, "h": 0.25}]
        hz += [{"type": "Sphere Ball", "kind": "sphere", "x": s[0], "y": s[1], "vx": 0.0, "vy": 0.0, "w": 1.2, "h": 1.2}
               for s in sph]
        o = {"frame": self.f, "fight_time": self.f / 60, "arena": dict(ARENA),
             "knight": {"x": float(self.k[0]), "y": float(self.k[1]), "vx": float(self.kv[0]), "vy": float(self.kv[1]),
                        "facing": 1 if self.kv[0] >= 0 else -1, "grounded": bool(self.k[1] <= 28.01),
                        "dashing": False, "attacking": self.attacking > 0, "hp": self.masks, "max_hp": self.max_masks, "soul": 0},
             "hornet": {"present": not self.win, "x": float(self.h[0]), "y": float(self.h[1]), "vx": float(self.hv[0]),
                        "vy": float(self.hv[1]), "facing": -1},
             "hazards": hz,
             "fair": {"wall_l": False, "wall_r": False, "wall_sliding": False,
                      "attack_dir": "side" if self.attacking else "", "double_jump_used": False, "jump_held": 0.0,
                      "hit_flash": False, "hornet_grounded": bool(self.h[1] < 28.2), "hornet_on_wall": False},
             "reward_info": {"hornet_hp": self.hp, "hornet_max_hp": self.hornet_max, "dmg_dealt": self.dmg_dealt,
                             "dmg_taken": self.dmg_taken, "hits_dealt": self.hits_dealt, "hits_taken": self.hits_taken},
             "flags": {"knight_oob": bool(self.k[1] > ARENA["ymax"]), "hornet_idle_s": self.idle,
                       "damage_events": self.events},
             "done": self.done, "win": self.win, "loss": self.loss,
             "kill_time": self.f / 60 if self.win else None, "error": ""}
        if vision:
            # gray frame: gradient background + bright blobs
            yy, xx = np.mgrid[0:86, 0:86]
            g = (40 + 30 * yy / 86).astype(np.float32)
            objs = [self._obj("knight", self.k + [0, 0.6], 0.9, 1.3, self.kv),
                    self._obj("hornet", self.h + [0, 0.8], 1.2, 2.0, self.hv),
                    self._obj("needle", nd, 2.4, 0.25, nv)]
            objs += [self._obj("sphere", s, 1.2, 1.2, (0, 0)) for s in sph]
            if self.attacking:
                fc = 1 if self.kv[0] >= 0 else -1
                objs.append(self._obj("slash", self.k + [1.4 * fc, 0.6], 2.0, 1.4, (0, 0)))
            for ob, val in zip(objs, (220, 170, 250, 200, 200, 200, 255)):
                g[max(0, int(ob["y0"])):int(ob["y1"]) + 1, max(0, int(ob["x0"])):int(ob["x1"]) + 1] = val
            g = np.clip(g + self.rng.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
            o["vision"] = {"w": 86, "h": 86, "gray": base64.b64encode(g.tobytes()).decode(), "hornet_crop": base64.b64encode(np.full((32, 32), 90, np.uint8).tobytes()).decode(), "view": dict(ARENA),
                           "objects": objs}
        return o
