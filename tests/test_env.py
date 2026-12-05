import base64
import json
import socketserver
import sys
import threading
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hkgym import HkClient, HkGymEnv  # noqa: E402


def make_obs(st, image=False, size=64):
    hp = st["hp"]
    o = {"frame": st["n"], "time": st["n"] * 0.02, "fight_time": st["n"] * 0.02,
         "knight": dict(x=0.0, y=0.0, vx=0.0, vy=0.0, facing=1, grounded=True, dashing=False,
                        invuln=False, attacking=False, casting=False, hp=5, max_hp=5, soul=0),
         "hornet": dict(present=True, x=5.0, y=0.0, vx=0.0, vy=0.0, facing=-1, hp=hp, max_hp=10,
                        state="Idle", state_time=0.1),
         "hazards": [dict(type="Needle", x=2.0, y=1.0, vx=1.0, vy=0.0)],
         "arena": dict(xmin=-10, xmax=10, ymin=-1, ymax=10),
         "dmg_dealt": 0, "dmg_taken": 0, "hits_dealt": 0, "hits_taken": 0, "error": None, "timescale": 1.0,
         "done": hp <= 0, "win": hp <= 0, "loss": False, "kill_time": 1.5 if hp <= 0 else None}
    if image:
        o["image"] = base64.b64encode(bytes([7]) * (size * size)).decode()
        o["image_w"] = o["image_h"] = size
    return o


class H(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        st = srv.st
        for line in self.rfile:
            req = json.loads(line)
            if srv.drop_next:
                srv.drop_next = False
                return
            c = req["cmd"]
            if c == "ping":
                r = {"ok": True, "version": 1, "in_game": True, "scene": "X"}
            elif c == "config":
                r = {"ok": True}
            elif c == "reset":
                st.update(hp=10, n=0)
                r = {"ok": True, "obs": make_obs(st)}
            elif c == "step":
                st["n"] += 1
                if req["action"]["attack"]:
                    st["hp"] -= 2
                r = {"ok": True, "obs": make_obs(st, req.get("image"), req.get("image_size", 64))}
            else:
                r = {"ok": False, "error": "bad"}
            self.wfile.write((json.dumps(r) + "\n").encode())


@pytest.fixture
def server():
    class S(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True
    s = S(("127.0.0.1", 0), H)
    s.st = {"hp": 10, "n": 0}
    s.drop_next = False
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def mk(server, **kw):
    c = HkClient(port=server.server_address[1], timeout=5).connect()
    return HkGymEnv(client=c, auto_launch=False, **kw)


def test_client_roundtrip_and_error(server):
    c = HkClient(port=server.server_address[1]).connect()
    assert c.ping()["ok"]
    assert c.reset()["hornet"]["hp"] == 10
    with pytest.raises(RuntimeError):
        c.request({"cmd": "nope"})


def test_reconnect(server):
    c = HkClient(port=server.server_address[1]).connect()
    c.ping()
    server.drop_next = True
    assert c.ping()["ok"]


@pytest.mark.parametrize("mode", ["dict", "flat"])
def test_obs_spaces(server, mode):
    env = mk(server, obs_mode=mode, image=(mode == "dict"))
    o, info = env.reset()
    assert env.observation_space.contains(o)
    o, r, term, trunc, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(o)
    assert info["hornet_state"] == "Idle" and "Idle" in env.state_vocab


def test_discrete_reward_termination(server):
    env = mk(server, action_set="discrete", discrete_actions=[{}, {"attack": True}])
    env.reset()
    o, r, term, trunc, _ = env.step(0)
    assert r == pytest.approx(-0.001) and not term
    for _ in range(5):
        o, r, term, trunc, info = env.step(1)
    assert term and info["episode"]["win"] and info["episode"]["damage_dealt"] == 10
    assert info["episode"]["kill_time"] == 1.5


def test_multi_attack_and_truncate(server, tmp_path):
    p = tmp_path / "l.jsonl"
    env = mk(server, max_episode_steps=2, log_path=str(p))
    env.reset()
    env.step(np.array([1, 1, 0, 0, 0, 0]))
    _, _, term, trunc, info = env.step(np.array([1, 1, 0, 0, 0, 0]))
    assert trunc and not term
    assert json.loads(p.read_text().splitlines()[0])["length"] == 2


def test_image(server):
    env = mk(server, image=True, image_size=16)
    env.reset()
    o, *_ = env.step(env.action_space.sample())
    assert o["image"].shape == (16, 16, 1) and o["image"].dtype == np.uint8 and o["image"][0, 0, 0] == 7


def test_episode_info_error_and_range(server):
    env = mk(server, action_set="discrete", discrete_actions=[{"attack": True}])
    env.reset()
    for _ in range(5):
        o, r, term, trunc, info = env.step(0)
    ep = info["episode"]
    assert "error" in ep and ep["error"] is None
    assert ep["knight_range"] == [0.0, 0.0, 0.0, 0.0]
