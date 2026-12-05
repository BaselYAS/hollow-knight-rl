"""Recording orchestration.
- next-episode recording: every N episodes / new best return / first win -> next episode in REAL-TIME mode + OBS.
- flagged episode -> black-box dump (mod), checkpoint copy with id, episode log; queued for real-time replays of that
  checkpoint with OBS until the same flag kind reproduces or K tries."""
import json
import os
import shutil
import time


class RecordManager:
    def __init__(self, cfg, run_dir, client, obs_recorder):
        self.c = {"every_n_episodes": 200, "record_new_best": True, "record_first_win": True,
                  "replay_tries": 5, "blackbox": True, **(cfg or {})}
        self.dir = os.path.join(run_dir, "recordings"); os.makedirs(self.dir, exist_ok=True)
        self.client, self.obs = client, obs_recorder
        self.best, self.won_once, self.record_next = -1e9, False, False
        self.queue = []  # [{ckpt, kinds, tries, id}]
        self.log_path = os.path.join(self.dir, "events.jsonl")

    def _log(self, rec):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_episode_end(self, ep_idx, ep, flags, ckpt_path, recorded=False, video=None):
        """call after each training episode; returns flagged-id or None."""
        if recorded:
            self._log({"event": "recorded", "episode": ep_idx, "video": video, "ep": ep})
        reasons = []
        if self.c["every_n_episodes"] and ep_idx % self.c["every_n_episodes"] == 0:
            reasons.append("periodic")
        if self.c["record_new_best"] and ep["return"] > self.best:
            self.best = ep["return"]; reasons.append("new_best")
        if self.c["record_first_win"] and ep.get("win") and not self.won_once:
            self.won_once = True; reasons.append("first_win")
        if reasons and ep_idx > 0:
            self.record_next = reasons
        if not flags:
            return None
        fid = f"flag_{ep_idx:06d}_{flags[0]['kind']}"
        d = os.path.join(self.dir, fid); os.makedirs(d, exist_ok=True)
        if ckpt_path and os.path.exists(ckpt_path):
            shutil.copy(ckpt_path, os.path.join(d, "checkpoint.pt"))
        bb = None
        if self.c["blackbox"]:
            try:
                bb = os.path.join(self.c.get("blackbox_dir", d), fid + ".mjpeg")
                r = self.client.request({"cmd": "blackbox_dump", "path": bb})
                if not r.get("ok"):
                    bb = None
            except Exception as ex:
                print(f"[recorder] blackbox dump failed: {ex}")
        with open(os.path.join(d, "episode.json"), "w") as f:
            json.dump({"episode": ep_idx, "ep": ep, "flags": flags, "blackbox": bb}, f, indent=1, default=str)
        self.queue.append({"id": fid, "ckpt": os.path.join(d, "checkpoint.pt"),
                           "kinds": [x["kind"] for x in flags], "tries": 0})
        self._log({"event": "flagged", "id": fid, "flags": flags, "blackbox": bb})
        return fid

    def take_record_next(self):
        r, self.record_next = self.record_next, False
        return r

    def next_replay(self):
        return self.queue[0] if self.queue else None

    def replay_result(self, item, flags, video):
        item["tries"] += 1
        hit = any(f["kind"] in item["kinds"] for f in flags)
        self._log({"event": "replay", "id": item["id"], "try": item["tries"], "reproduced": hit, "video": video})
        if hit or item["tries"] >= self.c["replay_tries"]:
            self.queue.pop(0)
        return hit
