"""Exploit detector: per-step + end-of-episode flags (thresholds from config 'detector')."""
NORMAL_SOURCES = ("slash", "altslash", "upslash", "downslash", "knight", "hero", "nail")
DEFAULTS = {"min_kill_time": 15.0, "hornet_idle_s": 8.0, "end_on_oob": True,
            "normal_sources": list(NORMAL_SOURCES)}


class ExploitDetector:
    def __init__(self, cfg=None):
        self.c = {**DEFAULTS, **(cfg or {})}
        self.reset()

    def reset(self):
        self.flags = []

    def _add(self, kind, step, detail):
        if not any(f["kind"] == kind for f in self.flags):
            self.flags.append({"kind": kind, "step": step, "detail": detail})

    def check_step(self, obs, step):
        """returns True if the episode must end (weird / out of arena)."""
        fl = obs.get("flags", {})
        end = False
        if fl.get("knight_oob") or obs.get("error") == "out_of_arena":
            self._add("knight_out_of_bounds", step, {"x": obs["knight"]["x"], "y": obs["knight"]["y"]})
            end = self.c["end_on_oob"]
        if fl.get("hornet_idle_s", 0) > self.c["hornet_idle_s"]:
            self._add("hornet_idle", step, {"idle_s": fl["hornet_idle_s"]})
        normal = tuple(s.lower() for s in self.c["normal_sources"])
        for ev in fl.get("damage_events", []):
            src = str(ev.get("source", "")).lower()
            if ev.get("amount", 0) > 0 and not any(n in src for n in normal):
                self._add("damage_without_normal_hit", step, ev)
        if obs.get("win") and obs.get("kill_time") is not None and obs["kill_time"] < self.c["min_kill_time"]:
            self._add("impossibly_fast_kill", step, {"kill_time": obs["kill_time"]})
        return end

    @property
    def flagged(self):
        return bool(self.flags)
