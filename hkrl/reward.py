"""Stage-1 reward (weights from config 'reward'). Uses obs['reward_info'] only (never seen by the policy)."""
DEFAULTS = {"damage": 10.0, "mask_lost": -1.0, "win": 10.0, "death": -5.0, "step": -0.001, "weird": -1.0}


class Stage1Reward:
    def __init__(self, weights=None):
        self.w = {**DEFAULTS, **(weights or {})}
        self.prev = None

    def reset(self, obs, dojo=False):
        self.prev = obs
        self.masks = 0; self.score = 0.0
        # stage 2a combo state (only used when reward mode == "combo")
        self.dojo = bool(dojo); self.combo = 0.0; self.clean = 0; self.last_hit_t = None; self.combo_max = 0.0
        if self.w.get("mode") == "chain":   # stage 2a final: fresh scene -> fresh chain
            self.chain_reset()

    # ------------------------------------------------------------------ stage 2a: combo / clean-streak reward
    COMBO_DEFAULTS = {"base": 1.0, "ref_dmg": 0.0, "a": 0.1, "b": 0.05, "k": 2.0, "combo_cap": 15.0, "clean_cap": 20,
                      "combo_timeout_s": 4.0, "quick_w": 1.0, "quick_floor_s": 0.25, "quick_cap": 2.0, "win_per_mask": 5.0}

    def _combo_call(self, obs, elapsed_s):
        """(stage 2a, aggression). Per hit (state BEFORE this hit = the streak already built):
             hit reward = base [* dmg/ref_dmg if ref_dmg] * (1 + a*combo) * (1 + b*clean)
           combo: +1 per hit, + min(quick_cap, quick_w / max(gap, quick_floor_s)) for a short gap since the previous hit,
                  capped at combo_cap; RESET to 0 after combo_timeout_s without a hit (no pause when Hornet runs away);
           clean: +1 per hit landed without being hit (cap clean_cap).
           being hit: -k per hit taken, resets clean AND combo.
           real fight win: + win_per_mask x masks left (wins only); death pays nothing; dojo has no win.
           RULE: k must stay below (hits per mask) x base, otherwise trading hits loses money and hiding (0) wins."""
        c = {**self.COMBO_DEFAULTS, **(self.w.get("combo") or {})}
        ri = obs.get("reward_info") or {}
        p = self.prev or obs; pri = p.get("reward_info") or {}
        hits = max(0, int(ri.get("hits_dealt", 0)) - int(pri.get("hits_dealt", 0)))
        dmg = max(0, ri.get("dmg_dealt", 0) - pri.get("dmg_dealt", 0))
        if "hits_taken" in ri:   # mod counter (counts dojo hits too, where the HP is refilled)
            hurt = max(0, int(ri["hits_taken"]) - int(pri.get("hits_taken", 0)))
        else:                    # reset obs has no reward_info -> HP drop
            hurt = max(0, p["knight"]["hp"] - obs["knight"]["hp"])
        t = {"hit": 0.0, "hurt": 0.0}
        if self.last_hit_t is not None and elapsed_s - self.last_hit_t > c["combo_timeout_s"]:
            self.combo = 0.0          # timed out (whether or not a hit lands this step)
        if hurt:
            t["hurt"] = -c["k"] * hurt
            self.combo = 0.0; self.clean = 0
            self.masks += hurt
        if hits:
            dmg_per = dmg / hits
            for _ in range(hits):
                mult = (1 + c["a"] * self.combo) * (1 + c["b"] * self.clean)
                # ref_dmg 0/None = pure per-hit reward; >0 scales by damage (spells in stage 2b)
                t["hit"] += c["base"] * (dmg_per / c["ref_dmg"] if c["ref_dmg"] else 1.0) * mult
                inc = 1.0
                if self.last_hit_t is not None and self.combo > 0:   # quick-follow-up bonus (only inside a live combo)
                    gap = elapsed_s - self.last_hit_t
                    inc += min(c["quick_cap"], c["quick_w"] / max(gap, c["quick_floor_s"]))
                self.combo = min(c["combo_cap"], self.combo + inc)
                self.clean = min(c["clean_cap"], self.clean + 1)
                self.last_hit_t = elapsed_s
            self.combo_max = max(self.combo_max, self.combo)
        if obs.get("win") and not self.dojo and c["win_per_mask"]:
            t["win_bonus"] = c["win_per_mask"] * max(0, obs["knight"]["hp"])
        self.prev = obs
        return sum(t.values()), t

    # ------------------------------------------------------------------ stage 2a FINAL ("dojo"): chain reward
    CHAIN_DEFAULTS = {"base": 10.0, "cap": 20, "timeout_s": 2.0, "alpha_window_s": 2.0,
                      "ttk_k": 0.0, "ttk_ref_s": 30.0, "ttk_cap": 250.0}   # stage 3: ttk_k > 0 turns the win bonus on

    def chain_reset(self):
        """full chain reset (fresh scene only - NOT at a dojo slot boundary, the chain runs on across slots)."""
        self.hit_count = 0; self.last_hit_t = None
        self.slot_stats_reset()

    def slot_stats_reset(self):
        """per-slot logging stats only (chain max / mean over the hits of this slot); the chain itself is untouched."""
        self.chain_max = 0; self.chain_sum = 0; self.chain_n = 0

    def _chain_call(self, obs, elapsed_s):
        """(final). Per hit (one damage event on Hornet = mod counter hits_dealt):
             hit_count += 1 (cap `cap`) BEFORE scoring;  reward = base + alpha * hit_count
             alpha = clamp(1 - gap / alpha_window_s, 0, 1), gap = game s since the previous hit (first hit of a chain -> 0)
           chain (hit_count) -> 0 after `timeout_s` without a hit (no pause when Hornet runs away) or when the Knight is hit;
           a chain that was reset has no previous hit, so its first hit pays exactly `base`.
           No penalties, no win bonus, no death term. elapsed_s must be a clock that keeps running across dojo slots."""
        c = {**self.CHAIN_DEFAULTS, **(self.w.get("chain") or {})}
        if not hasattr(self, "hit_count"):
            self.chain_reset()
        ri = obs.get("reward_info") or {}
        p = self.prev or obs; pri = p.get("reward_info") or {}
        hits = max(0, int(ri.get("hits_dealt", 0)) - int(pri.get("hits_dealt", 0)))
        if "hits_taken" in ri:   # mod counter (counts dojo hits too, where the HP is refilled)
            hurt = max(0, int(ri["hits_taken"]) - int(pri.get("hits_taken", 0)))
        else:
            hurt = max(0, p["knight"]["hp"] - obs["knight"]["hp"])
        t = {"hit": 0.0}
        if self.last_hit_t is not None and elapsed_s - self.last_hit_t >= c["timeout_s"] - 1e-9:
            self.hit_count = 0; self.last_hit_t = None          # 2 s without a hit -> chain over
        if hurt:
            self.hit_count = 0; self.last_hit_t = None          # Knight hit -> chain over
            self.masks += hurt
        for _ in range(hits):
            gap = (elapsed_s - self.last_hit_t) if self.last_hit_t is not None else float("inf")
            alpha = min(1.0, max(0.0, 1.0 - gap / c["alpha_window_s"]))
            self.hit_count = min(int(c["cap"]), self.hit_count + 1)
            t["hit"] += c["base"] + alpha * self.hit_count
            self.last_hit_t = elapsed_s
            self.chain_max = max(self.chain_max, self.hit_count); self.chain_sum += self.hit_count; self.chain_n += 1
        self.combo_max = float(self.chain_max)
        if c.get("mask_cost") and hurt and not self.dojo:   # in-the-moment price of losing a mask (real fights).
            # Plain instant cost, NOT potential-based: Phi = c*masks_left would add a per-step drain (gamma-1)*Phi that rewards
            # ending fights early. Safe from hiding while mask_cost < hits-per-mask x avg hit value (~9 x ~14 = ~125 now).
            t["mask_cost"] = -float(c["mask_cost"]) * hurt
        if c.get("ttk_k"):   # stage 3: time-to-kill bonus on a REAL WIN only (0 on a loss); off when ttk_k 0
            t["ttk_bonus"] = self.ttk_bonus(obs, elapsed_s, c) if (obs.get("win") and not self.dojo) else 0.0
        self.prev = obs
        return sum(t.values()), t

    @staticmethod
    def ttk_bonus(obs, elapsed_s, c):
        """K * T_ref / kill_time, capped (30 s -> 100, 20 s -> 150, 10 s -> 250 cap with K 100, T_ref 30, cap 250).
        kill_time = the mod's fight-clock kill time; falls back to the env's episode clock."""
        kt = obs.get("kill_time")
        kt = float(kt) if kt is not None and float(kt) > 0 else float(elapsed_s)
        return min(float(c.get("ttk_cap", 250.0)), float(c["ttk_k"]) * float(c.get("ttk_ref_s", 30.0)) / max(kt, 1e-3))

    def _ratio_score(self, dmg, elapsed_s):
        """the fight is scored by two metrics only -
        damage per second (dmg / max(t, floor)) and damage per mask (dmg / (masks lost + 1))."""
        r = self.w["ratio"]
        dps = dmg / max(elapsed_s, r.get("t_floor_s", 10.0))
        dpm = dmg / (self.masks + 1.0)
        return r.get("w_dps", 5.0) * dps + r.get("w_dpm", 1.0) * dpm

    def _ratio_call(self, obs, weird, elapsed_s):
        """Per-step reward = change in the fight score, so a fight's rewards sum to its final score (dense, exact)."""
        ri = obs.get("reward_info") or {"dmg_dealt": 0, "hornet_max_hp": 900}
        p = self.prev or obs
        lost = max(0, p["knight"]["hp"] - obs["knight"]["hp"])
        self.masks += lost
        score = self._ratio_score(ri["dmg_dealt"], elapsed_s)
        sc = self.w["ratio"].get("scale", 0.1)
        t = {"score": sc * (score - self.score)}
        # winning must clearly beat almost-winning, and a clean win more -> bonus per mask LEFT, wins only
        wpm = self.w["ratio"].get("win_per_mask", 0.0)
        if wpm and obs.get("win"):
            t["win_bonus"] = sc * wpm * max(0, obs["knight"]["hp"])
        self.score = score; self.prev = obs
        return sum(t.values()), t

    def _death(self, obs, ri):
        """death penalty shrinks with progress: -(base + scale*(1 - dealt%)) ; floor = -base."""
        w = self.w
        if "death_base" not in w:
            return w["death"]
        frac = min(1.0, max(0.0, ri.get("dmg_dealt", 0) / max(1, ri.get("hornet_max_hp", 900))))
        return -(w["death_base"] + w["death_scale"] * (1.0 - frac))

    def _step(self, t):
        """time penalty rises: flat until ramp_start, linear to step_max at ramp_end, then flat."""
        w = self.w
        if "step_ramp" not in w:
            return w["step"]
        a, b = w["step_ramp"]["start_s"], w["step_ramp"]["end_s"]
        lo, hi = w["step"], w["step_ramp"]["max"]
        if t <= a: return lo
        if t >= b: return hi
        return lo + (hi - lo) * (t - a) / (b - a)

    def __call__(self, obs, weird=False, steps_left=0, elapsed_s=0.0):
        """returns (reward, terms dict)."""
        if self.w.get("mode") == "combo":
            return self._combo_call(obs, elapsed_s)
        if self.w.get("mode") == "chain":
            return self._chain_call(obs, elapsed_s)
        if "ratio" in self.w:
            return self._ratio_call(obs, weird, elapsed_s)
        # the reset obs has no reward_info -> treat it as "nothing dealt yet"
        ri = obs.get("reward_info") or {"dmg_dealt": 0, "hornet_max_hp": 900}
        p = self.prev or obs; pri = p.get("reward_info") or {"dmg_dealt": 0}
        dmg = max(0, ri["dmg_dealt"] - pri["dmg_dealt"])
        lost = max(0, p["knight"]["hp"] - obs["knight"]["hp"])  # masks lost (HP drop; heals ignored)
        t = {"damage": self.w["damage"] * dmg / max(1, ri["hornet_max_hp"]),
             "mask_lost": self.w["mask_lost"] * lost,
             "win": self.w["win"] * bool(obs.get("win")),
             "death": self._death(obs, ri) if (obs.get("loss") or weird) else 0.0,
             # no escape through death -> dying also pays the time penalty for the rest of the fight
             "death_time": (self.w["step"] * steps_left) if ((obs.get("loss") or weird) and self.w.get("death_charges_time")) else 0.0,  # weird exits too (agent used out-of-bounds as an escape, 28 Nov)
             "step": self._step(elapsed_s),
             "weird": self.w["weird"] * bool(weird)}
        self.prev = obs
        return sum(t.values()), t
