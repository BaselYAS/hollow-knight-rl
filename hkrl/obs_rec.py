"""OBS Studio recording control via obs-websocket v5 (obsws-python). Optional; off unless --obs.
OBS setup: Tools > WebSocket Server Settings: enable, port 4455, password -> env OBS_WS_PASSWORD.
Profile: 1920x1080 @ 60 fps, Game Capture of hollow_knight.exe + desktop audio."""
import os
import time
import json

OBS_JSON = os.path.join(os.environ.get("HKRL_HOME", os.path.join(os.path.expanduser("~"), "hkrl")), "obs.json")  # optional: {"host","port","password"}


def load_obs_json(path=None):
    try:
        with open(path or os.environ.get("HKRL_OBS_JSON", OBS_JSON)) as f: return json.load(f)
    except Exception: return {}


class ObsRecorder:
    def __init__(self, host="localhost", port=4455, password=None, enabled=True):
        self.enabled, self.cl = enabled, None
        self.host, self.port = host, port
        self.password = password if password is not None else (os.environ.get("OBS_WS_PASSWORD") or load_obs_json().get("password", ""))
        if password is None and port == 4455: self.port = int(load_obs_json().get("port", port))

    def _client(self):
        if self.cl is None:
            import obsws_python as obs
            self.cl = obs.ReqClient(host=self.host, port=self.port, password=self.password, timeout=5)
        return self.cl

    def start(self):
        if not self.enabled:
            return False
        try:
            cl = self._client()
            if not cl.get_record_status().output_active:
                cl.start_record()
            return True
        except Exception as ex:  # OBS not running -> training continues, note in log
            print(f"[obs_rec] start failed: {ex}"); self.cl = None
            return False

    def stop(self):
        """returns output file path (or None)."""
        if not self.enabled or self.cl is None:
            return None
        try:
            time.sleep(0.5)  # tail
            return self.cl.stop_record().output_path
        except Exception as ex:
            print(f"[obs_rec] stop failed: {ex}"); self.cl = None
            return None


    # ---- replay buffer, so a WIN can be saved after it happens (first win wasn't filmed) ----
    def start_buffer(self, seconds=150):
        if not self.enabled:
            return False
        try:
            cl = self._client()
            for cat in ("SimpleOutput", "AdvOut"):
                try:
                    cl.set_profile_parameter(cat, "RecRB", "true"); cl.set_profile_parameter(cat, "RecRBTime", str(seconds))
                except Exception:
                    pass
            if not cl.get_replay_buffer_status().output_active:
                cl.start_replay_buffer()
            return True
        except Exception as ex:
            print(f"[obs_rec] replay buffer start failed: {ex}"); self.cl = None
            return False

    def save_buffer(self):
        """saves the last ~150 s; returns the file path (or None)."""
        if not self.enabled:
            return None
        try:
            cl = self._client()
            if not cl.get_replay_buffer_status().output_active:
                return None
            cl.save_replay_buffer(); time.sleep(3)
            return cl.get_last_replay_buffer_replay().saved_replay_path
        except Exception as ex:
            print(f"[obs_rec] replay save failed: {ex}"); self.cl = None
            return None


class NullRecorder(ObsRecorder):
    def __init__(self):
        super().__init__(enabled=False)
