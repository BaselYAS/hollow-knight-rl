import json
import os
import socket
import subprocess
import sys
import time


class HkClient:
    def __init__(self, host="127.0.0.1", port=52525, timeout=30):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock = None
        self.f = None

    def connect(self, retries=1, delay=1.0):
        last = None
        for i in range(max(1, retries)):
            try:
                self._open()
                return self
            except OSError as e:
                last = e
                if i < retries - 1:
                    time.sleep(delay)
        raise ConnectionError(f"cannot connect to {self.host}:{self.port}: {last}")

    def _open(self):
        self._close_sock()
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")

    def _close_sock(self):
        for o in (self.f, self.sock):
            try:
                if o:
                    o.close()
            except OSError:
                pass
        self.f = self.sock = None

    def _roundtrip(self, req):
        if self.sock is None:
            self._open()
        self.f.write((json.dumps(req) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise ConnectionError("connection closed")
        return json.loads(line)

    def request(self, req):
        try:
            resp = self._roundtrip(req)
        except (OSError, ValueError):
            self._open()
            resp = self._roundtrip(req)
        if not resp.get("ok", False):
            raise RuntimeError(resp.get("error", "server error"))
        return resp

    def ping(self):
        return self.request({"cmd": "ping"})

    def config(self, **kw):
        return self.request({"cmd": "config", **kw})

    def reset(self, loadout=None):
        r = {"cmd": "reset"}
        if loadout:
            r["loadout"] = loadout
        return self.request(r)["obs"]

    def step(self, action, frames=4, image=False, image_size=64):
        return self.request({"cmd": "step", "action": action, "frames": int(frames),
                             "image": bool(image), "image_size": int(image_size)})["obs"]

    def debug(self, **kw):
        """Test hooks, e.g. debug(hornet_hp=1)."""
        return self.request({"cmd": "debug", **kw})

    def free(self):
        return self.request({"cmd": "free"})

    def close(self):
        self._close_sock()


def launch_game(exe_path=None, host="127.0.0.1", port=52525, timeout=180):
    try:
        socket.create_connection((host, port), timeout=2).close()
        return
    except OSError:
        pass
    from .paths import GAME_DIR as gd
    if exe_path:
        subprocess.Popen([exe_path])
    elif sys.platform == "win32" and os.path.isfile(os.path.join(gd, "steam_appid.txt")):
        # start directly, NOT through Steam (the Steam client may not be logged on here) -
        # steam_appid.txt lets the exe run without the Steam client being logged on (same as instance 2 / hk2)
        print("launch_game: starting hollow_knight.exe directly (steam_appid.txt)", flush=True)
        subprocess.Popen([os.path.join(gd, "hollow_knight.exe")], cwd=gd)
    elif sys.platform == "win32":
        os.startfile("steam://rungameid/367520")
    else:
        raise RuntimeError("game not running; pass exe_path or start it manually")
    t0 = time.time(); fallback = exe_path is None and sys.platform == "win32"
    while time.time() - t0 < timeout:
        if fallback and time.time() - t0 > 45:  # steam:// URI sometimes never starts the game -> start the exe directly (Steam is running)
            fallback = False
            if b"hollow_knight.exe" not in subprocess.run(["tasklist", "/FI", "IMAGENAME eq hollow_knight.exe"], capture_output=True).stdout.lower():
                print("launch_game: steam URI did not start the game in 45 s -> starting hollow_knight.exe directly", flush=True)
                subprocess.Popen([os.path.join(gd, "hollow_knight.exe")], cwd=gd)
        try:
            c = HkClient(host, port, timeout=5)
            c.connect(1)
            c.ping()
            c.close()
            return
        except Exception:
            time.sleep(2)
    raise TimeoutError("game did not come up")
