"""PPO trainer for HkGym v1.  python train.py --config configs/stage1_glass_cannon.yaml [--fake] [--resume] [--total-steps N]
Single env (default) or env.num_envs game instances (vec2, train_vec). GAE; step-cap truncation bootstraps V(s_T). Value normalisation = running mean/std of value targets.
Logs: TensorBoard + CSV in run_dir. Checkpoints: last.pt (every save_every updates), best.pt (best mean return), ckpt_<n>.pt."""
import argparse, csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hkrl.model import Policy, RND, RunningNorm, expand_num_input
from hkrl.env_v1 import HkEnvV1, NVEC
from hkrl.recorder import RecordManager
from hkrl.obs_rec import ObsRecorder, NullRecorder
from hkrl.sil import SILBuffer, sil_loss, step_bytes


def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base:  # shallow-per-section inheritance
        b = load_cfg(os.path.join(os.path.dirname(path), base))
        for k, v in cfg.items():
            b[k] = {**b.get(k, {}), **v} if isinstance(v, dict) else v
        cfg = b
    return cfg


def make_client(cfg, fake):
    if fake:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
        from fake_hk import FakeHkClient
        return FakeHkClient(**cfg.get("fake", {})), None
    from hkgym.client import HkClient, launch_game
    def relaunch():  # crash hook: relaunch game + reconnect
        launch_game(); return HkClient().connect(retries=30, delay=2)
    launch_game()
    return HkClient().connect(retries=30, delay=2), relaunch


def make_client_i(cfg, fake, i):
    """vec2: client + crash hook for env i >= 1 (env 0 = make_client, unchanged).
    fake -> its own FakeHkClient (seed + i); real -> the 2nd game instance (vecctl: hk2 folder, port 52526)."""
    if fake:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
        from fake_hk import FakeHkClient
        fk = dict(cfg.get("fake", {})); fk["seed"] = int(fk.get("seed", 0)) + i
        return FakeHkClient(**fk), None
    import vecctl
    from hkgym.client import HkClient
    port = vecctl.port_of(i)
    vecctl.launch2(port=port)
    return HkClient(port=port).connect(retries=30, delay=2), vecctl.relaunch_fn(i)


def gae_per_env(val, rew, done, last_v, g, lam):
    """vec2: GAE for N envs at once. val/rew/done [T, N] (row t = step t of every env), last_v = N python floats (value
    of each env's obs after the rollout). Each column is exactly train()'s single-env loop (same float32 ops, incl. the
    python-double g * last_v), so env i's advantages never see env j's rewards or dones. Returns adv [T, N]."""
    T_, N = val.shape
    g_last = torch.tensor([g * lv for lv in last_v], dtype=val.dtype, device=val.device)
    adv = torch.zeros(T_, N, device=val.device); gae = 0.0
    for t in reversed(range(T_)):
        nonterm = 1.0 - done[t]
        if t == T_ - 1:
            delta = rew[t] + g_last * nonterm - val[t]
        else:
            delta = rew[t] + g * val[t + 1] * nonterm - val[t]
        gae = delta + g * lam * nonterm * gae
        adv[t] = gae
    return adv


DEV = torch.device("cpu")


def to_t(o):
    return torch.as_tensor(o["num"])[None].to(DEV), torch.as_tensor(o["img"])[None].to(DEV)


class Trainer:
    def __init__(self, cfg, fake=False, resume=False, run_dir=None, init_from=None):
        self.cfg, P = cfg, cfg["ppo"]
        torch.manual_seed(cfg.get("seed", 0)); np.random.seed(cfg.get("seed", 0))
        torch.set_num_threads(cfg.get("threads", 4))
        self.run_dir = run_dir or cfg["run_dir"]; os.makedirs(self.run_dir, exist_ok=True)
        client, relaunch = make_client(cfg, fake)
        self.env = HkEnvV1(client, cfg, relaunch)
        # vec2: env.num_envs game instances (default 1 = the old single-env trainer).
        # env.vec_path: true runs the vectorised loop with N=1 (test hook: must give the same numbers as train()).
        self.num_envs = int(cfg["env"].get("num_envs", 1) or 1)
        self.vec_path = self.num_envs > 1 or bool(cfg["env"].get("vec_path", False))
        self.envs = [self.env]
        for i in range(1, self.num_envs):
            c_i, rl_i = make_client_i(cfg, fake, i)
            e_i = HkEnvV1(c_i, cfg, rl_i); e_i.tag = str(i); self.envs.append(e_i)
        if self.num_envs > 1:
            self.env.tag = "0"
        nd = self.env.builder.num_dim
        global DEV
        d = cfg.get("device", "auto")
        DEV = torch.device("cuda" if d == "auto" and torch.cuda.is_available() else ("cpu" if d == "auto" else d))
        self.net = Policy(nd, cfg["model"]).to(DEV)
        self.vnorm = RunningNorm(1).to(DEV)
        self.rnd = RND(nd).to(DEV) if cfg.get("rnd", {}).get("enabled") else None
        params = list(self.net.parameters()) + (list(self.rnd.pred.parameters()) if self.rnd else [])
        self.opt = torch.optim.Adam(params, lr=P["lr"], eps=1e-5)
        rec = cfg.get("recording", {})
        obsr = ObsRecorder(**rec.get("obs", {})) if rec.get("obs_enabled") and not fake else NullRecorder()
        self.rec = RecordManager(rec, self.run_dir, client, obsr)
        self.obsr = obsr
        self.global_step = self.update = self.episodes = 0
        self.exams = 0
        # stage 2a (all OFF unless the config enables them): dojo schedule, exam fights, critic warm-up, entropy boost
        self.dojo_on = self.env.dojo_on
        self.real_every = int((cfg.get("dojo") or {}).get("real_every", 4))
        ex = cfg.get("exam") or {}
        self.exam_every = int(ex.get("every", 20)) if ex.get("enabled", False) else 0
        self.best_mean = -1e9
        self.recent = []
        # SIL: buffer of the best real fights, extra imitation passes after each update
        sc = cfg.get("sil") or {}
        self.sil = None
        if sc.get("enabled", False):
            self.sil = SILBuffer(capacity=sc.get("capacity", 150), max_steps=sc.get("max_steps", 8000), gamma=P["gamma"],
                                 wins_only=sc.get("wins_only", True), min_return=sc.get("min_return"),
                                 alpha=sc.get("alpha", 0.6), prio_eps=sc.get("prio_eps", 1.0), seed=cfg.get("seed", 0))
            gb = self.sil.max_steps * step_bytes(nd, (self.env.builder.n_ch, 86, 86)) / 1e9
            print(f"[sil] ON: capacity {self.sil.capacity} fights / max {self.sil.max_steps} steps (<= {gb:.2f} GB RAM), "
                  f"wins_only={self.sil.wins_only} min_return={self.sil.min_return} weight={sc.get('weight', 0.1)}", flush=True)
        # speed round: every switch defaults to the old behaviour
        sp = cfg.get("speed") or {}
        self.sp_one_sync = bool(sp.get("one_sync", False))        # one GPU->CPU copy per step instead of four
        self.sp_reuse_buf = bool(sp.get("reuse_buffers", False))  # allocate the 2048-step rollout buffer once (pinned on CUDA)
        self.sp_cpu_gae = bool(sp.get("cpu_gae", False))          # GAE loop on the CPU copy (no 2048x tiny GPU kernels)
        self.sp_amp = bool(sp.get("amp_update", False)) and DEV.type == "cuda"   # bf16 autocast in the PPO forward (NUMERICS CHANGE)
        self.sp_profile = bool(sp.get("profile", False))          # per-update timing -> speed_profile.jsonl (log only)
        self._Bbuf = None
        self._sil_ep = None   # per-step data of the current training fight (only kept while SIL is on and it is a real fight)
        if resume and os.path.exists(self.path("last.pt")):
            self.load(self.path("last.pt"))
        elif init_from:  # warm start: model weights incl. obs normaliser (num_norm lives in net) + value normaliser; fresh optimizer/counters
            ck = torch.load(init_from, weights_only=False, map_location=DEV)
            sd, added = expand_num_input(ck["net"], nd)   # new inputs (is_dojo) get zero columns -> same policy
            if added:
                print(f"init-from: +{added} numeric input(s), zero-initialised (policy unchanged at start)", flush=True)
            self.net.load_state_dict(sd); self.vnorm.load_state_dict(ck["vnorm"])
            if P.get("vnorm_reset", False):   # new reward scale: let the value normaliser re-learn its mean/std quickly
                self.vnorm.count.fill_(1e-4)
            print(f"init-from {init_from} (update {ck.get('update')}, step {ck.get('global_step')}); fresh optimizer", flush=True)
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(os.path.join(self.run_dir, "tb"))
        self.csv_path = self.path("progress.csv")
        with open(self.path("config_used.yaml"), "w") as f:
            yaml.safe_dump(cfg, f)

    def path(self, n):
        return os.path.join(self.run_dir, n)

    # ---------- checkpoints ----------
    def save(self, name):
        torch.save({"net": self.net.state_dict(), "vnorm": self.vnorm.state_dict(), "opt": self.opt.state_dict(),
                    "rnd": self.rnd.state_dict() if self.rnd else None, "global_step": self.global_step,
                    "update": self.update, "episodes": self.episodes, "best_mean": self.best_mean,
                    "best_ret": self.rec.best, "won_once": self.rec.won_once, "cfg": self.cfg, "exams": self.exams}, self.path(name))
        return self.path(name)

    def load(self, p):
        ck = torch.load(p, weights_only=False, map_location=DEV)
        self.net.load_state_dict(ck["net"]); self.vnorm.load_state_dict(ck["vnorm"]); self.opt.load_state_dict(ck["opt"])
        if self.rnd and ck.get("rnd"):
            self.rnd.load_state_dict(ck["rnd"])
        self.global_step, self.update, self.episodes = ck["global_step"], ck["update"], ck["episodes"]
        self.exams = ck.get("exams", 0)
        self.best_mean = ck["best_mean"]; self.rec.best = ck.get("best_ret", -1e9); self.rec.won_once = ck.get("won_once", False)
        print(f"resumed from {p} at step {self.global_step}")

    # ---------- logging ----------
    def log_episode(self, ep, flags, env_i=None):
        self.episodes += 1
        self.recent = (self.recent + [ep])[-100:]
        row = {"episode": self.episodes, "step": self.global_step, "return": round(ep["return"], 4),
               "win": int(ep["win"]), "kill_time": ep["kill_time"], "dmg_dealt": ep["dmg_dealt"],
               "dmg_taken": ep["dmg_taken"], "len": ep["len"], "flags": ";".join(f["kind"] for f in flags)}
        if self.dojo_on:   # stage 2a: dojo / real per fight (+ best combo)
            row["mode"] = ep.get("mode", ""); row["combo_max"] = ep.get("combo_max", "")
            if "chain_max" in ep:   # stage 2a final: chain stats per slot
                row["chain_max"] = ep["chain_max"]; row["chain_mean"] = ep["chain_mean"]
        elif "chain_max" in ep:   # stage 3: real fights only (no dojo) with the chain reward -> chain stats per fight
            row["chain_max"] = ep["chain_max"]; row["chain_mean"] = ep["chain_mean"]
        new = not os.path.exists(self.csv_path)
        if env_i is not None and self._csv_env_col(new):   # vec2: "env" column (only if this CSV was started with it)
            row["env"] = env_i
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
        for k in ("return", "dmg_dealt", "dmg_taken", "len"):
            self.tb.add_scalar(f"episode/{k}", ep[k], self.global_step)
        self.tb.add_scalar("episode/win_rate100", np.mean([e["win"] for e in self.recent]), self.global_step)
        if ep["win"]:
            self.tb.add_scalar("episode/kill_time", ep["kill_time"], self.global_step)
        if self.dojo_on:
            real = [e for e in self.recent if e.get("mode") == "real"]
            if real:
                self.tb.add_scalar("episode/real_win_rate", np.mean([e["win"] for e in real]), self.global_step)
            if "combo_max" in ep:
                self.tb.add_scalar(f"episode/combo_max_{ep.get('mode')}", ep["combo_max"], self.global_step)
        for k, v in ep["terms"].items():
            self.tb.add_scalar(f"reward_terms/{k}", v, self.global_step)

    def _csv_env_col(self, new):
        """vec2: add the env column only to a progress.csv that is new or already has it (a resumed single-env run's
        CSV keeps its old columns; the env is still in hits.jsonl and updates.csv)."""
        if new:
            return True
        if not hasattr(self, "_csv_has_env"):
            with open(self.csv_path) as f:
                self._csv_has_env = "env" in f.readline().strip().split(",")
        return self._csv_has_env

    # ---------- episodes outside training (flag replays) ----------
    def run_replay(self, item):
        ck = torch.load(item["ckpt"], weights_only=False, map_location=DEV)
        pol = Policy(self.env.builder.num_dim, self.cfg["model"]).to(DEV); pol.load_state_dict(ck["net"])
        self.env.set_realtime(True); self.obsr.start()
        o, done = self.env.reset(), False
        while not done:
            with torch.no_grad():
                a, *_ = pol.act(*to_t(o))
            o, r, term, trunc, info = self.env.step(a[0].cpu().numpy()); done = term or trunc
        video = self.obsr.stop(); self.env.set_realtime(False)
        self.rec.replay_result(item, info["flags"], video)

    def _save_win(self, ep, tag=None, env=None):
        """every WIN is kept - OBS replay buffer (with sound) + black-box frames + the weights."""
        import shutil
        env = env or self.env   # vec2: the env that won (default env 0 = the old single env)
        d = os.path.join(self.run_dir, "wins"); os.makedirs(d, exist_ok=True)
        tag = tag or f"win_{self.episodes:06d}"
        out = {"episode": self.episodes, "step": self.global_step, "ep": ep}
        n_prev = len([f for f in os.listdir(d) if f.endswith(".json")])
        # only SPECIAL wins matter now (new fastest kill, or >=3 masks left) -> those always get the full save
        if not hasattr(self, "_best_kill"):
            self._best_kill = 1e9
            for f in os.listdir(d):
                if f.endswith(".json"):
                    try: self._best_kill = min(self._best_kill, float(json.load(open(os.path.join(d, f)))["ep"].get("kill_time") or 1e9))
                    except Exception: pass
        kt = float(ep.get("kill_time") or 1e9); left = 5 - int(ep.get("dmg_taken") if ep.get("dmg_taken") is not None else 5)   # flawless = 0 taken (was "or 5" bug)
        special = left >= 5 or kt < 24.0   # clip only "insane" wins: flawless or under 24 s
        self._best_kill = min(self._best_kill, kt)
        if not special:   # disk guard: ordinary wins after the first 20 are just logged
            with open(os.path.join(d, tag + ".json"), "w") as f:
                json.dump(out, f, indent=1, default=str)
            return
        try:   # training runs the game ~2x fast -> record how fast, so the clip can be slowed back to real time
            out["wall_s"] = round(time.time() - getattr(self, "_ep_t0", time.time()), 2)
            out["game_s"] = round(ep["len"] * env.frame_skip / 60.0, 2)
            out["speed"] = round(out["game_s"] / max(out["wall_s"], 1e-3), 3)
            out["outro_s"] = 5.0
        except Exception as ex:
            out["speed_err"] = str(ex)
        rc_ = self.cfg.get("recording", {}) or {}
        media = rc_.get("win_media", True)   # False = no outro/OBS/blackbox (they filled the disk twice)
        if media:
            try:   # the clip stopped AT the killing blow (lockstep freezes the game) -> let the victory play out ~6 s first
                env.client.request({"cmd": "config", "realtime": True})
                env.client.request({"cmd": "free"}); time.sleep(5)
                env.client.request({"cmd": "config", "lockstep": True, "realtime": bool(env.realtime)})
            except Exception as ex:
                out["outro_err"] = str(ex)
            try:
                out["obs_replay"] = self.obsr.save_buffer()
            except Exception as ex:
                out["obs_err"] = str(ex)
            try:
                bb = os.path.join(d, tag + ".mjpeg")
                r = env.client.request({"cmd": "blackbox_dump", "path": bb})
                out["blackbox"] = bb if r.get("ok") else None
            except Exception as ex:
                out["bb_err"] = str(ex)
            try:
                ck = self.save("last.pt"); shutil.copy(ck, os.path.join(d, tag + ".pt")); out["ckpt"] = tag + ".pt"
            except Exception as ex:
                out["ck_err"] = str(ex)
        else:
            wc = rc_.get("win_ckpt", "flawless")   # "all" | "flawless" | "none"
            flawless = int(ep.get("dmg_taken") or 0) == 0
            if wc == "all" or (wc == "flawless" and flawless):
                try:
                    ck = self.save("last.pt"); shutil.copy(ck, os.path.join(d, tag + ".pt")); out["ckpt"] = tag + ".pt"
                    cap = int(rc_.get("win_ckpt_cap", 30))   # keep only the newest N win weights
                    pts = sorted((f for f in os.listdir(d) if f.endswith(".pt")), key=lambda f: os.path.getmtime(os.path.join(d, f)))
                    for f in pts[:-cap]: os.remove(os.path.join(d, f))
                except Exception as ex:
                    out["ck_err"] = str(ex)
        with open(os.path.join(d, tag + ".json"), "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"[win] saved {out}", flush=True)

    # ---------- stage 2a: dojo schedule + exam fights ----------
    def next_is_dojo(self):
        """every real_every-th training fight is a REAL 5-mask fight, the rest are dojo fights."""
        if self.real_every <= 0:   # stage 2a final: DOJO 24/7, no real training fights
            return self.dojo_on
        return self.dojo_on and (self.episodes + 1) % self.real_every != 0

    def reset_train(self, env=None):
        env = env or self.env   # vec2: any env (default env 0 = the old single env)
        if not self.dojo_on:
            return env.reset()   # stage 1e path, unchanged
        return env.reset(dojo=self.next_is_dojo())

    def _log_hits(self, ep, mode=None, env_i=None):
        try:   # per-fight hit timing -> hits.jsonl (combo timer data)
            row = {"ep": self.episodes, "step": self.global_step, "win": bool(ep.get("win")),
                   "hit_t": ep.get("hit_t", []), "hurt_t": ep.get("hurt_t", []),
                   "kx": ep.get("kx", []), "hx": ep.get("hx", []), "len_s": round(ep["len"] * self.env.frame_skip / 60.0, 2)}
            if mode is not None:
                row["mode"] = mode
            if env_i is not None:   # vec2: which game instance fought it
                row["env"] = env_i
            with open(os.path.join(self.run_dir, "hits.jsonl"), "a") as hf:
                hf.write(json.dumps(row) + "\n")
        except Exception as ex:
            print(f"[hits] {ex}", flush=True)

    def run_exam(self):
        """a REAL 5-mask fight with the deterministic (argmax) policy. Nothing from it enters the PPO batch
        (no buffer writes, no global_step); runs between training episodes so GAE never spans it. -> exam.csv"""
        self.exams += 1
        if self.env.realtime:
            self.env.set_realtime(False)
        o, done, info = self.env.reset(dojo=False), False, {}
        self._ep_t0 = time.time()
        while not done:
            with torch.no_grad():
                a, *_ = self.net.act(*to_t(o), greedy=True)
            o, r, term, trunc, info = self.env.step(a[0].cpu().numpy()); done = term or trunc
        ep = dict(info["episode"])
        row = {"exam": self.exams, "episode": self.episodes, "step": self.global_step, "update": self.update,
               "win": int(bool(ep["win"])), "kill_time": ep["kill_time"], "dmg": ep["dmg_dealt"],
               "masks_lost": ep["dmg_taken"], "len": ep["len"], "len_s": round(ep["len"] * self.env.frame_skip / 60.0, 2),
               "return": round(ep["return"], 4), "combo_max": ep.get("combo_max", ""),
               **({"chain_max": ep["chain_max"], "chain_mean": ep["chain_mean"]} if "chain_max" in ep else {}),
               "flags": ";".join(f["kind"] for f in info.get("flags", [])), "crash": int(bool(info.get("crash")))}
        if (self.cfg.get("exam") or {}).get("log_masks"):   # stage 3: which mask setting this exam was fought with
            row["masks"] = int((self.env.loadout or {}).get("masks", 5))
            if "ttk_bonus" in ep["terms"]:
                row["ttk_bonus"] = round(ep["terms"]["ttk_bonus"], 3)
        p = self.path("exam.csv"); new = not os.path.exists(p)
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
        for k in ("win", "dmg", "masks_lost", "len_s"):
            self.tb.add_scalar(f"exam/{k}", row[k], self.global_step)
        if ep["win"]:
            self.tb.add_scalar("exam/kill_time", ep["kill_time"], self.global_step)
        self._log_hits(ep, mode="exam")
        if ep["win"]:
            self._save_win(ep, tag=f"exam_win_{self.exams:05d}")
        print(f"[exam {self.exams}] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        return row

    # ---------- PPO ----------
    def train(self, total_steps):
        if self.vec_path:   # vec2: env.num_envs > 1 (or the vec_path test hook) -> train_vec; below = old trainer, unchanged
            return self.train_vec(total_steps)
        P = self.cfg["ppo"]; n, g, lam = P["n_steps"], P["gamma"], P["gae_lambda"]
        nd = self.env.builder.num_dim
        o = self.reset_train(); recording = False; self._ep_t0 = time.time()
        self._sil_new_ep()
        print(f"[obs_rec] replay buffer: {self.obsr.start_buffer()}", flush=True)
        t0 = time.time(); start_step = self.global_step
        while self.global_step < total_steps:
            frac = 1 - self.global_step / total_steps
            for gr in self.opt.param_groups:
                gr["lr"] = P["lr"] * (frac if P.get("lr_decay", True) else 1)
            ent_coef = P["ent_coef_end"] + (P["ent_coef"] - P["ent_coef_end"]) * frac
            # stage 2a: critic warm-up (policy frozen) for the first updates of this run, then an entropy boost that
            # decays linearly back to the normal schedule over ent_boost_updates (counted after the warm-up)
            warm = P.get("critic_warmup_updates", 0); critic_only = self.update < warm
            eb, ebn = P.get("ent_boost", 0.0), P.get("ent_boost_updates", 150)
            if eb and not critic_only and ebn > 0:
                u = self.update - warm
                if u < ebn and eb > ent_coef:
                    ent_coef = ent_coef + (eb - ent_coef) * (1 - u / ebn)
            # img stored fp16: 2048 steps x 17x86x86 = 0.5 GB
            B = self._rollout_buffer(n, nd)
            ents = []
            pf = self._prof_start() if self.sp_profile else None
            for i in range(n):
                if pf is not None: tA = time.perf_counter()
                num, img = to_t(o)
                with torch.no_grad():
                    a, lp, ent, v = self.net.act(num, img)
                if self.sp_one_sync:   # speed: same numbers, one device->host copy (a, logp, scaled value, entropy)
                    with torch.no_grad():
                        vv = v[0] * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0]
                        pk = torch.cat([a[0].to(lp.dtype), lp[:1], vv.reshape(1), ent[:1]]).cpu()
                    a_np = pk[:5].long().numpy(); ent_f = float(pk[7])
                    B["num"][i], B["img"][i] = torch.from_numpy(np.asarray(o["num"])), torch.from_numpy(np.asarray(o["img"]))
                    B["act"][i], B["logp"][i] = torch.from_numpy(a_np), pk[5]
                    B["val"][i] = float(pk[6])
                else:
                    B["num"][i], B["img"][i] = torch.from_numpy(np.asarray(o["num"])), torch.from_numpy(np.asarray(o["img"]))  # host copies (no GPU->CPU readback)
                    B["act"][i], B["logp"][i] = a[0].cpu(), lp[0].cpu()
                    B["val"][i] = float(v[0] * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0])
                    a_np = None
                if pf is not None: tB = time.perf_counter(); pf["act_s"] += tB - tA
                o2, r, term, trunc, info = self.env.step(a_np if a_np is not None else a[0].cpu().numpy())
                if pf is not None: tC = time.perf_counter(); pf["env_s"] += tC - tB
                r_env = r
                if self.rnd:
                    with torch.no_grad():
                        r += self.cfg["rnd"]["coef"] * float(self.rnd(to_t(o2)[0]))
                if trunc and not term:  # time limit / crash: bootstrap with V(s_T)
                    with torch.no_grad():
                        _, vT = self.net(*to_t(o2))
                    r += g * float(vT[0] * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0])
                if self._sil_ep is not None:   # SIL: env reward only (no RND bonus, no truncation bootstrap)
                    self._sil_ep["num"].append(np.array(o["num"], np.float32)); self._sil_ep["img"].append(np.asarray(o["img"], np.float16))
                    self._sil_ep["act"].append(a_np.copy() if a_np is not None else a[0].cpu().numpy()); self._sil_ep["val"].append(float(B["val"][i]))
                    self._sil_ep["rew"].append(r_env)
                B["rew"][i], B["done"][i] = r, float(term or trunc)
                self.global_step += 1; ents.append(ent_f if a_np is not None else float(ent))
                o = o2
                if pf is not None: pf["book_s"] += time.perf_counter() - tC
                if term or trunc:
                    if pf is not None: tE = time.perf_counter(); ex0 = pf["exam_s"]
                    ep = dict(info["episode"]); flags = info["flags"]
                    self.log_episode(ep, flags)
                    self._log_hits(ep, mode=ep.get("mode") if self.dojo_on else None)
                    self._sil_end_ep(ep, flags, info)
                    video = self.obsr.stop() if recording else None
                    if ep.get("win"):
                        self._save_win(ep)
                    ck = self.save("last.pt") if flags else None
                    self.rec.on_episode_end(self.episodes, ep, flags, ck, recorded=recording, video=video)
                    # flagged -> queued (recorder log + checkpoint copy) for a separate evaluator; training never pauses
                    other = False   # did anything else use the game since this episode ended (-> fresh reset needed)
                    while self.cfg.get("recording", {}).get("replay_inline", False) and self.rec.next_replay():
                        self.run_replay(self.rec.next_replay()); other = True
                    if self.exam_every and self.episodes % self.exam_every == 0:
                        # between two training episodes: B["done"][i] = 1 already cuts GAE here, exam steps never stored
                        if pf is not None: tX = time.perf_counter()
                        self.run_exam(); other = True
                        if pf is not None: pf["exam_s"] += time.perf_counter() - tX
                    recording = bool(self.rec.take_record_next())
                    if recording != self.env.realtime:
                        self.env.set_realtime(recording)
                    if recording:
                        self.obsr.start()
                    # stage 2a final: dojo slot boundary -> the same fight just goes on (no scene reload, chain kept);
                    # after an exam / replay / crash / out-of-arena -> fresh reset (into dojo mode)
                    if (not other and self.next_is_dojo() and self.env.can_continue(term, trunc, info)):
                        o = self.env.continue_slot(o)
                    else:
                        o = self.reset_train()
                    self._ep_t0 = time.time()
                    self._sil_new_ep()
                    if pf is not None: pf["epend_s"] += time.perf_counter() - tE - (pf["exam_s"] - ex0); pf["episodes"] += 1
            # GAE
            if pf is not None: tG = time.perf_counter(); pf["rollout_s"] = tG - pf["t0"]
            Bc = B
            B = {k: v.to(DEV, non_blocking=True) for k, v in B.items()} if self.sp_reuse_buf else {k: v.to(DEV) for k, v in B.items()}
            if not critic_only:   # warm-up: the obs normaliser is part of the policy -> frozen too
                self.net.num_norm.update(B["num"])
            with torch.no_grad():
                _, vl = self.net(*to_t(o))
                last_v = float(vl[0] * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0])
            G = Bc if self.sp_cpu_gae else B   # speed: same float32 ops on the host copy, then one transfer
            adv = torch.zeros(n, device=G["val"].device); gae = 0.0
            for i in reversed(range(n)):
                nv = last_v if i == n - 1 else G["val"][i + 1]
                nonterm = 1.0 - G["done"][i]
                delta = G["rew"][i] + g * nv * nonterm - G["val"][i]
                gae = delta + g * lam * nonterm * gae
                adv[i] = gae
            adv = adv.to(DEV)
            ret = adv + B["val"]
            self.vnorm.update(ret[:, None])
            ret_n = (ret - self.vnorm.mean[0]) / torch.sqrt(self.vnorm.var[0] + 1e-8)
            if self.rnd:
                self.rnd.norm.update(B["num"])
            try:   # keep a small sample of REAL inputs for the "what drives its decisions" analysis (explain/)
                if self.update % 5 == 0:
                    d = os.path.join(self.run_dir, "obs_samples"); os.makedirs(d, exist_ok=True)
                    idx = torch.randperm(B["num"].shape[0])[:96]
                    torch.save({"num": B["num"][idx].cpu(), "img": B["img"][idx].cpu(), "act": B["act"][idx].cpu(),
                                "update": self.update + 1, "step": self.global_step}, os.path.join(d, f"obs_{self.update + 1:05d}.pt"))
                    old_ = sorted(f for f in os.listdir(d) if f.startswith("obs_"))[:-40]   # keep the newest 40 (~1 GB)
                    for f in old_: os.remove(os.path.join(d, f))
            except Exception as ex:
                print(f"[obs_samples] {ex}", flush=True)
            if pf is not None: tU = time.perf_counter(); pf["gae_s"] = tU - tG
            stats = self.ppo_update(B, adv, ret_n, ent_coef, critic_only=critic_only)
            if pf is not None: tS = time.perf_counter(); pf["update_s"] = tS - tU
            if self.sil is not None:
                stats.update(self.sil_update(critic_only=critic_only, kl_stopped=bool(stats.get("kl_stop"))))
            if pf is not None: pf["sil_s"] = time.perf_counter() - tS
            self.update += 1
            sps = (self.global_step - start_step) / (time.time() - t0)
            stats.update({"entropy": np.mean(ents), "steps_per_s": sps, "lr": self.opt.param_groups[0]["lr"]})
            if warm or eb:
                stats.update({"ent_coef": ent_coef, "critic_only": float(critic_only)})
            for k, v in stats.items():
                self.tb.add_scalar(f"train/{k}", v, self.global_step)
            with open(self.path("updates.csv"), "a") as f:
                f.write(json.dumps({"update": self.update, "step": self.global_step, **{k: round(float(v), 5) for k, v in stats.items()}}) + "\n")
            print(f"upd {self.update} step {self.global_step} ep {self.episodes} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()), flush=True)
            if self.update % self.cfg["save_every"] == 0:
                self.save("last.pt"); self.save(f"ckpt_{self.update:05d}.pt")
            if len(self.recent) >= 5:
                m = np.mean([e["return"] for e in self.recent[-20:]])
                if m > self.best_mean:
                    self.best_mean = m; self.save("best.pt")
            if pf is not None:
                self._prof_end(pf)
        self.save("last.pt")
        return stats

    # ---------- vec2: N game instances, one batched policy forward per step ----------
    def _vec_obs(self, obs):
        """stack the N observations -> (num [N, nd], img [N, C, 86, 86]) on DEV (N=1: same tensors as to_t)"""
        return (torch.as_tensor(np.stack([np.asarray(o["num"]) for o in obs])).to(DEV),
                torch.as_tensor(np.stack([np.asarray(o["img"]) for o in obs])).to(DEV))

    def _vec_reset(self, i):
        """reset env i. N>1: a failed reset (game crashed / port gone) relaunches THAT instance and retries
        (env.vec_reset_retries, default 3); the masks check is never retried (wrong fight -> stop loudly as before)."""
        env = self.envs[i]
        if self.num_envs == 1:
            return self.reset_train(env)
        tries = int(self.cfg["env"].get("vec_reset_retries", 3))
        for k in range(tries + 1):
            try:
                return self.reset_train(env)
            except Exception as ex:
                if "masks check FAILED" in str(ex) or k == tries:
                    raise
                print(f"[vec] env {i} reset failed ({ex}) -> relaunch + retry {k + 1}/{tries}", flush=True)
                if env.relaunch:
                    try:
                        env.client = env.relaunch() or env.client
                    except Exception as ex2:
                        print(f"[vec] env {i} relaunch failed: {ex2}", flush=True)
                env._configured = False

    def _vec_step(self, i, a):
        """env i step (runs in a worker thread when N>1). N>1: any exception that escapes env.step (e.g. its relaunch
        hook failing) becomes a crash-truncation of that env only; the episode end then resets/relaunches it."""
        env = self.envs[i]
        if self.num_envs == 1:
            return env.step(a)
        try:
            return env.step(a)
        except Exception as ex:
            print(f"[vec] env {i} step failed: {ex}", flush=True)
            env._configured = False
            return env.builder.build(env._last_raw), 0.0, False, True, {"crash": str(ex), "episode": env.ep, "flags": env.detector.flags}

    def train_vec(self, total_steps):
        """Like train(), with N = env.num_envs games stepped concurrently (one thread per lockstep client) and ONE
        policy forward for all N per step. Rollout = n_steps_per_env x N (default ppo.n_steps / N, i.e. the same 2048
        total batch -> PPO maths, minibatches and lr/entropy schedules per env step unchanged). Buffer rows are
        t-major (row = t*N + i); GAE runs per env along t, bootstrapping each env from its own last value.
        Per env: obs, episode/reward/detector state (its own HkEnvV1), episode clock, SIL fight, crash recovery.
        Exams: env 0 only - when an exam is due it runs at env 0's next episode end (env 1 waits frozen meanwhile).
        OBS recording / inline replays: env 0 only. With N=1 this gives exactly the numbers of train()."""
        P = self.cfg["ppo"]; g, lam = P["gamma"], P["gae_lambda"]
        N = len(self.envs); E = self.cfg["env"]
        Tn = int(E.get("n_steps_per_env") or P["n_steps"] // N)
        nd = self.env.builder.num_dim
        tag = (lambda i: i) if N > 1 else (lambda i: None)   # env id in logs only when N > 1
        obs = [None] * N; ep_t0 = [0.0] * N; sil_eps = [None] * N
        for i in range(N):
            obs[i] = self._vec_reset(i); ep_t0[i] = time.time()
            self._sil_new_ep(self.envs[i]); sil_eps[i] = self._sil_ep
        recording = False; self._ep_t0 = ep_t0[0]
        print(f"[obs_rec] replay buffer: {self.obsr.start_buffer()}", flush=True)
        if N > 1:
            print(f"[vec] {N} envs x {Tn} steps per rollout = batch {Tn * N}", flush=True)
        pool = ThreadPoolExecutor(max_workers=N, thread_name_prefix="hkenv") if N > 1 else None
        exam_due = False
        t0 = time.time(); start_step = self.global_step
        try:
            while self.global_step < total_steps:
                frac = 1 - self.global_step / total_steps
                for gr in self.opt.param_groups:
                    gr["lr"] = P["lr"] * (frac if P.get("lr_decay", True) else 1)
                ent_coef = P["ent_coef_end"] + (P["ent_coef"] - P["ent_coef_end"]) * frac
                warm = P.get("critic_warmup_updates", 0); critic_only = self.update < warm
                eb, ebn = P.get("ent_boost", 0.0), P.get("ent_boost_updates", 150)
                if eb and not critic_only and ebn > 0:
                    u = self.update - warm
                    if u < ebn and eb > ent_coef:
                        ent_coef = ent_coef + (eb - ent_coef) * (1 - u / ebn)
                B = self._rollout_buffer(Tn * N, nd)
                ents = []; ep_n = [0] * N; win_n = [0] * N; crash_n = [0] * N
                pf = self._prof_start() if self.sp_profile else None
                for t in range(Tn):
                    if pf is not None: tA = time.perf_counter()
                    num, img = self._vec_obs(obs)
                    with torch.no_grad():   # ONE forward for all N envs, one device->host copy
                        a, lp, ent, v = self.net.act(num, img)
                        vv = v * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0]
                        pk = torch.cat([a.to(lp.dtype).reshape(-1), lp, vv, ent]).cpu()
                    a_np = pk[:5 * N].long().numpy().reshape(N, 5)
                    lp_c, vv_c, ent_c = pk[5 * N:6 * N], pk[6 * N:7 * N], pk[7 * N:8 * N]
                    for i in range(N):
                        row = t * N + i
                        B["num"][row], B["img"][row] = torch.from_numpy(np.asarray(obs[i]["num"])), torch.from_numpy(np.asarray(obs[i]["img"]))
                        B["act"][row], B["logp"][row] = torch.from_numpy(a_np[i]), lp_c[i]
                        B["val"][row] = float(vv_c[i])
                    if pf is not None: tB = time.perf_counter(); pf["act_s"] += tB - tA
                    if pool is not None:   # all games step at the same time (lockstep TCP, one thread each)
                        res = list(pool.map(lambda i: self._vec_step(i, a_np[i]), range(N)))
                    else:
                        res = [self._vec_step(0, a_np[0])]
                    if pf is not None: tC = time.perf_counter(); pf["env_s"] += tC - tB
                    for i in range(N):
                        o2, r, term, trunc, info = res[i]; row = t * N + i; env = self.envs[i]
                        r_env = r
                        if self.rnd:
                            with torch.no_grad():
                                r += self.cfg["rnd"]["coef"] * float(self.rnd(to_t(o2)[0]))
                        if trunc and not term:  # time limit / crash: bootstrap with V(s_T)
                            with torch.no_grad():
                                _, vT = self.net(*to_t(o2))
                            r += g * float(vT[0] * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0])
                        if sil_eps[i] is not None:   # SIL: env reward only (no RND bonus, no truncation bootstrap)
                            se = sil_eps[i]
                            se["num"].append(np.array(obs[i]["num"], np.float32)); se["img"].append(np.asarray(obs[i]["img"], np.float16))
                            se["act"].append(a_np[i].copy()); se["val"].append(float(B["val"][row])); se["rew"].append(r_env)
                        B["rew"][row], B["done"][row] = r, float(term or trunc)
                        self.global_step += 1; ents.append(float(ent_c[i]))
                        obs[i] = o2
                        if not (term or trunc):
                            continue
                        if pf is not None: tE = time.perf_counter(); ex0 = pf["exam_s"]
                        ep = dict(info["episode"]); flags = info["flags"]
                        ep_n[i] += 1; win_n[i] += int(bool(ep.get("win"))); crash_n[i] += int(bool(info.get("crash")))
                        self.log_episode(ep, flags, **({"env_i": i} if N > 1 else {}))
                        self._log_hits(ep, mode=ep.get("mode") if self.dojo_on else None, env_i=tag(i))
                        self._sil_ep = sil_eps[i]; self._sil_end_ep(ep, flags, info)
                        rec_i = recording and i == 0
                        video = self.obsr.stop() if rec_i else None
                        if ep.get("win"):
                            self._ep_t0 = ep_t0[i]; self._save_win(ep, env=env)
                        ck = self.save("last.pt") if flags else None
                        self.rec.on_episode_end(self.episodes, ep, flags, ck, recorded=rec_i, video=video)
                        other = False
                        if i == 0:
                            while self.cfg.get("recording", {}).get("replay_inline", False) and self.rec.next_replay():
                                self.run_replay(self.rec.next_replay()); other = True
                        if self.exam_every and self.episodes % self.exam_every == 0:
                            exam_due = True
                        if exam_due and i == 0:   # exams: env 0 only, between two of its training fights (GAE cut by done=1)
                            exam_due = False
                            if pf is not None: tX = time.perf_counter()
                            self.run_exam(); other = True
                            if pf is not None: pf["exam_s"] += time.perf_counter() - tX
                        if i == 0:
                            recording = bool(self.rec.take_record_next())
                            if recording != self.env.realtime:
                                self.env.set_realtime(recording)
                            if recording:
                                self.obsr.start()
                        if (not other and self.next_is_dojo() and env.can_continue(term, trunc, info)):
                            obs[i] = env.continue_slot(obs[i])
                        else:
                            obs[i] = self._vec_reset(i)
                        ep_t0[i] = time.time(); self._ep_t0 = ep_t0[0]
                        self._sil_new_ep(env); sil_eps[i] = self._sil_ep
                        if pf is not None: pf["epend_s"] += time.perf_counter() - tE - (pf["exam_s"] - ex0); pf["episodes"] += 1
                    if pf is not None: pf["book_s"] += time.perf_counter() - tC
                # GAE (per env along t)
                if pf is not None: tG = time.perf_counter(); pf["rollout_s"] = tG - pf["t0"]
                Bc = B
                B = {k: v.to(DEV, non_blocking=True) for k, v in B.items()} if self.sp_reuse_buf else {k: v.to(DEV) for k, v in B.items()}
                if not critic_only:
                    self.net.num_norm.update(B["num"])
                with torch.no_grad():
                    _, vl = self.net(*self._vec_obs(obs))
                    last_v = [float(x) for x in (vl * torch.sqrt(self.vnorm.var[0] + 1e-8) + self.vnorm.mean[0]).cpu()]
                G = Bc if self.sp_cpu_gae else B
                adv = gae_per_env(G["val"].view(Tn, N), G["rew"].view(Tn, N), G["done"].view(Tn, N), last_v, g, lam)
                adv = adv.reshape(-1).to(DEV)
                ret = adv + B["val"]
                self.vnorm.update(ret[:, None])
                ret_n = (ret - self.vnorm.mean[0]) / torch.sqrt(self.vnorm.var[0] + 1e-8)
                if self.rnd:
                    self.rnd.norm.update(B["num"])
                try:
                    if self.update % 5 == 0:
                        d = os.path.join(self.run_dir, "obs_samples"); os.makedirs(d, exist_ok=True)
                        idx = torch.randperm(B["num"].shape[0])[:96]
                        torch.save({"num": B["num"][idx].cpu(), "img": B["img"][idx].cpu(), "act": B["act"][idx].cpu(),
                                    "update": self.update + 1, "step": self.global_step}, os.path.join(d, f"obs_{self.update + 1:05d}.pt"))
                        old_ = sorted(f for f in os.listdir(d) if f.startswith("obs_"))[:-40]
                        for f in old_: os.remove(os.path.join(d, f))
                except Exception as ex:
                    print(f"[obs_samples] {ex}", flush=True)
                if pf is not None: tU = time.perf_counter(); pf["gae_s"] = tU - tG
                stats = self.ppo_update(B, adv, ret_n, ent_coef, critic_only=critic_only)
                if pf is not None: tS = time.perf_counter(); pf["update_s"] = tS - tU
                if self.sil is not None:
                    stats.update(self.sil_update(critic_only=critic_only, kl_stopped=bool(stats.get("kl_stop"))))
                if pf is not None: pf["sil_s"] = time.perf_counter() - tS
                self.update += 1
                sps = (self.global_step - start_step) / (time.time() - t0)
                stats.update({"entropy": np.mean(ents), "steps_per_s": sps, "lr": self.opt.param_groups[0]["lr"]})
                if warm or eb:
                    stats.update({"ent_coef": ent_coef, "critic_only": float(critic_only)})
                if N > 1:   # per-env episode accounting of this rollout (log only)
                    for i in range(N):
                        stats.update({f"eps_env{i}": ep_n[i], f"wins_env{i}": win_n[i], f"crashes_env{i}": crash_n[i]})
                for k, v in stats.items():
                    self.tb.add_scalar(f"train/{k}", v, self.global_step)
                with open(self.path("updates.csv"), "a") as f:
                    f.write(json.dumps({"update": self.update, "step": self.global_step, **{k: round(float(v), 5) for k, v in stats.items()}}) + "\n")
                print(f"upd {self.update} step {self.global_step} ep {self.episodes} " + " ".join(f"{k}={v:.4g}" for k, v in stats.items()), flush=True)
                if self.update % self.cfg["save_every"] == 0:
                    self.save("last.pt"); self.save(f"ckpt_{self.update:05d}.pt")
                if len(self.recent) >= 5:
                    m = np.mean([e["return"] for e in self.recent[-20:]])
                    if m > self.best_mean:
                        self.best_mean = m; self.save("best.pt")
                if pf is not None:
                    self._prof_end(pf)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        self.save("last.pt")
        return stats

    # ---------- speed round ----------
    def _rollout_buffer(self, n, nd):
        """fresh zero buffers (old behaviour) or, with speed.reuse_buffers, one buffer set allocated once (pinned host
        memory on CUDA -> faster async upload). Every row is overwritten each rollout, so reuse gives identical batches."""
        mk = lambda: {"num": torch.zeros(n, nd), "img": torch.zeros(n, self.env.builder.n_ch, 86, 86, dtype=torch.float16), "act": torch.zeros(n, 5, dtype=torch.long),
                      "logp": torch.zeros(n), "val": torch.zeros(n), "rew": torch.zeros(n), "done": torch.zeros(n)}
        if not self.sp_reuse_buf:
            return mk()
        if self._Bbuf is None:
            self._Bbuf = mk()
            if DEV.type == "cuda":
                self._Bbuf = {k: v.pin_memory() for k, v in self._Bbuf.items()}
        elif DEV.type == "cuda":
            torch.cuda.current_stream().synchronize()   # the previous async upload has finished before we overwrite
        return self._Bbuf

    def _prof_start(self):
        ep = self.env.prof
        return {"t0": time.perf_counter(), "act_s": 0.0, "env_s": 0.0, "book_s": 0.0, "epend_s": 0.0, "exam_s": 0.0, "episodes": 0,
                "env0": dict(ep) if ep else None, "exams0": self.exams}

    def _prof_end(self, pf):
        """speed.profile: one JSON line per update (wall seconds per phase). Only writes speed_profile.jsonl."""
        e0, e1 = pf.pop("env0"), self.env.prof
        row = {"update": self.update, "step": self.global_step, "wall_s": round(time.perf_counter() - pf.pop("t0"), 3)}
        row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in pf.items()})
        row["exams"] = self.exams - row.pop("exams0")
        if e0 is not None and e1 is not None:
            d = {k: e1[k] - e0[k] for k in e1}
            row.update({"env_req_s": round(d["step_s"], 3), "env_req_n": d["steps"], "reset_req_s": round(d["reset_s"], 3), "resets": d["resets"],
                        "ms_per_env_req": round(1000 * d["step_s"] / max(d["steps"], 1), 2),
                        "ms_per_reset": round(1000 * d["reset_s"] / max(d["resets"], 1), 1)})
        row["sps"] = round(self.cfg["ppo"]["n_steps"] / max(row["wall_s"], 1e-9), 2)
        with open(self.path("speed_profile.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    # ---------- SIL (Self-Imitation Learning, Oh et al. 2018) ----------
    def _sil_new_ep(self, env=None):
        """start collecting the next training fight - only REAL fights (no dojo; exams/replays never pass through here)"""
        env = env or self.env
        self._sil_ep = ({"num": [], "img": [], "act": [], "val": [], "rew": []}
                        if self.sil is not None and not env.is_dojo else None)

    def _sil_end_ep(self, ep, flags, info):
        e, self._sil_ep = self._sil_ep, None
        if e is None or not e["rew"]:
            return
        if (self.dojo_on and ep.get("mode") != "real") or info.get("crash"):
            return
        if flags and (self.cfg.get("sil") or {}).get("skip_flagged", True):   # exploit-detector flags -> never imitate
            return
        kept = self.sil.add(np.stack(e["num"]), np.stack(e["img"]), np.stack(e["act"]), e["rew"], e["val"], bool(ep.get("win")))
        if kept:
            print(f"[sil] kept fight {self.episodes} (return {sum(e['rew']):.1f}, {len(e['rew'])} steps) -> "
                  f"{len(self.sil.eps)} fights / {self.sil.steps} steps", flush=True)

    def sil_update(self, critic_only=False, kl_stopped=False):
        """sil.updates extra minibatches from the buffer after the PPO update. Skipped during the critic warm-up (policy
        frozen), when PPO stopped early on target_kl, or while the buffer holds fewer than sil.min_steps steps."""
        sc, P = self.cfg.get("sil") or {}, self.cfg["ppo"]
        mb = int(sc.get("minibatch", P["minibatch"])); w, vfc = float(sc.get("weight", 0.1)), float(sc.get("vf_coef", 0.01))
        out = {"sil_loss": 0.0, "sil_pg": 0.0, "sil_vl": 0.0, "sil_frac_positive": 0.0, "sil_mb": 0, "sil_skipped": 1.0}
        if not (critic_only or kl_stopped or self.sil.steps < int(sc.get("min_steps", mb)) or not self.sil.eps):
            std, mean = torch.sqrt(self.vnorm.var[0] + 1e-8), self.vnorm.mean[0]
            k = 0
            for _ in range(int(sc.get("updates", 2))):
                ei, ti = self.sil.sample(mb)
                num, img, act, R = self.sil.gather(ei, ti, DEV)
                _, lp, _, v = self.net.act(num, img, act)
                loss, pg, vl, fp = sil_loss(lp, v, (R - mean) / std, vfc)
                self.opt.zero_grad(); (w * loss).backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), P["max_grad_norm"]); self.opt.step()
                with torch.no_grad():   # refresh the sampled steps' priorities with the critic used for this pass
                    self.sil.update_prio(ei, ti, (R - (v * std + mean)).cpu().numpy())
                out["sil_loss"] += w * loss.item(); out["sil_pg"] += pg.item(); out["sil_vl"] += vl.item()
                out["sil_frac_positive"] += fp; k += 1
            for kk in ("sil_loss", "sil_pg", "sil_vl", "sil_frac_positive"):
                out[kk] /= max(k, 1)
            out["sil_mb"], out["sil_skipped"] = k, 0.0
        out.update(self.sil.stats())
        return out

    def ppo_update(self, B, adv, ret_n, ent_coef, critic_only=False):
        P = self.cfg["ppo"]; n = len(adv); mb = P["minibatch"]
        out = {"pg_loss": 0.0, "v_loss": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}; k = 0
        tkl = P.get("target_kl")   # "speed limit" - stop this update once the policy moved too far
        stopped = False
        for _ in range(P["epochs"]):
            if stopped: break
            perm = torch.randperm(n, device=DEV)
            for s in range(0, n, mb):
                idx = perm[s:s + mb]
                if self.sp_amp:   # speed.amp_update: bf16 autocast forward (numbers differ slightly from fp32)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, lp, ent, v = self.net.act(B["num"][idx], B["img"][idx], B["act"][idx])
                    lp, ent, v = lp.float(), ent.float(), v.float()
                else:
                    _, lp, ent, v = self.net.act(B["num"][idx], B["img"][idx].float(), B["act"][idx])
                if tkl and not critic_only and k > 0:
                    with torch.no_grad():
                        d_ = lp - B["logp"][idx]; kl_now = float(((torch.exp(d_) - 1) - d_).mean())
                    if kl_now > 1.5 * tkl:
                        stopped = True; out["kl_stop"] = 1.0; break
                a = adv[idx]; a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = torch.exp(lp - B["logp"][idx])
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - P["clip"], 1 + P["clip"]) * a).mean()
                vl = 0.5 * ((v - ret_n[idx]) ** 2).mean()
                loss = pg + P["vf_coef"] * vl - ent_coef * ent.mean()
                if critic_only:   # stage 2a warm-up: only the value head learns, the policy is frozen
                    loss = P["vf_coef"] * vl
                if self.rnd and not critic_only:
                    loss = loss + self.rnd(B["num"][idx]).mean()
                self.opt.zero_grad(); loss.backward()
                if critic_only:
                    vp = {id(q) for q in self.net.v.parameters()}
                    for q in self.opt.param_groups[0]["params"]:
                        if id(q) not in vp:
                            q.grad = None   # Adam skips params without grad -> trunk/CNN/policy head unchanged
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), P["max_grad_norm"]); self.opt.step()
                with torch.no_grad():
                    lr_ = lp - B["logp"][idx]
                    out["approx_kl"] += float(((torch.exp(lr_) - 1) - lr_).mean())
                    out["clipfrac"] += float(((ratio - 1).abs() > P["clip"]).float().mean())
                out["pg_loss"] += pg.item(); out["v_loss"] += vl.item(); k += 1
        kls = out.pop("kl_stop", 0.0)
        res = {kk: vv / max(k, 1) for kk, vv in out.items()}; res["kl_stop"] = kls; res["mb_done"] = k
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--fake", action="store_true")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--total-steps", type=int)
    ap.add_argument("--run-dir"); ap.add_argument("--init-from", help="checkpoint .pt: load weights + normalisers, fresh optimizer"); ap.add_argument("--obs", action="store_true", help="enable OBS recording ")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.obs: cfg.setdefault("recording", {})["obs_enabled"] = True
    if a.fake:
        tr = Trainer(cfg, fake=True, resume=a.resume, run_dir=a.run_dir, init_from=a.init_from); tr.train(a.total_steps or cfg["total_steps"]); return
    # real game: mod is installed only while training runs; on any exit (normal, crash, Ctrl+C, jobstop/SIGTERM) the game is
    # closed and the mod moved back to the mod master folder (hkgym.paths.MOD_MASTER) so the user's normal play is vanilla.
    import atexit, signal, modctl
    vec = int(cfg["env"].get("num_envs", 1) or 1) > 1   # vec2: also the 2nd instance's mod (hk2 folder, vecctl.py)
    def cleanup(*_):
        if getattr(cleanup, "done", False): return
        cleanup.done = True
        try: print("cleanup:", modctl.stop_game(), modctl.uninstall(), flush=True)   # stop_game = every hollow_knight.exe (both)
        except Exception as e: print("cleanup error", e, flush=True)
        if vec:
            try:
                import vecctl; print("cleanup hk2:", vecctl.uninstall2(), flush=True)
            except Exception as e: print("cleanup hk2 error", e, flush=True)
    atexit.register(cleanup)
    for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try: signal.signal(sig, lambda *x: (cleanup(), sys.exit(1)))
            except Exception: pass
    modctl.stop_game(); print("install:", modctl.install(), flush=True)
    if vec:
        import vecctl
        if not os.path.exists(os.path.join(vecctl.HK2, vecctl.EXE)):
            sys.exit(f"num_envs > 1 needs the 2nd game folder {vecctl.HK2} - run examples/run_stage.py / vecctl.prepare_hk2() first")
        print("install hk2:", vecctl.install2(), flush=True)
    try:
        tr = Trainer(cfg, fake=False, resume=a.resume, run_dir=a.run_dir, init_from=a.init_from)
        tr.train(a.total_steps or cfg["total_steps"])
    finally:
        cleanup()


if __name__ == "__main__":
    main()
