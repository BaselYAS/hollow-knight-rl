import os, sys, copy
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from fake_hk import FakeHkClient
from hkgym.obs_v1 import (ObsBuilderV1, NUM_FIELDS, N_NUM, paint_box, paint_group, CH, LEAN_FIELDS, build_numbers)
from hkrl.reward import Stage1Reward
from hkrl.detector import ExploitDetector
from hkrl.model import Policy
from hkrl.env_v1 import HkEnvV1
import train as T

CFG = T.load_cfg(os.path.join(os.path.dirname(HERE), "configs", "test_fake.yaml"))


def run(c, n, act=None):
    b = ObsBuilderV1(4); o = c.reset(); out = None
    for _ in range(n):
        o = c.step(act or {"move": 1, "attack": True}, 4, True); out = b.build(o); b.push_action([2, 1, 0, 1, 0])
    return o, out, b


def test_numbers_len_and_order():
    assert len(NUM_FIELDS) == 86 and N_NUM == 86
    assert NUM_FIELDS[0:2] == ["k_x", "k_y"] and NUM_FIELDS[17:19] == ["k_masks", "k_soul"]
    assert NUM_FIELDS[19:28] == ["h_x", "h_y", "h_rel_x", "h_rel_y", "h_vx", "h_vy", "h_facing", "h_grounded", "h_on_wall"]
    assert NUM_FIELDS[28] == "z0_rel_x" and NUM_FIELDS[63] == "z3_spikes"
    assert NUM_FIELDS[64:68] == ["d_floor", "d_left", "d_right", "d_ceiling"]
    assert NUM_FIELDS[68] == "a1_move_l" and NUM_FIELDS[85] == "a2_dash"
    assert not any("hp" in f or "state" in f for f in NUM_FIELDS)  # fairness: no Hornet HP / FSM


def test_numbers_values():
    o, out, _ = run(FakeHkClient(), 5)
    v = out["num"]; A = o["arena"]
    assert v.shape == (86,)
    assert v[0] == pytest.approx((o["knight"]["x"] - A["xmin"]) / (A["xmax"] - A["xmin"]), abs=1e-5)
    assert v[17] == pytest.approx(o["knight"]["hp"] / 5)
    assert list(v[68:77]) == [0, 0, 1, 0, 1, 0, 0, 1, 0]  # last action encoding
    assert v[28 + 6:28 + 9].sum() == 1  # hazard type one-hot


def test_obs_ignores_hp_fields():
    o, _, _ = run(FakeHkClient(), 3)
    o2 = copy.deepcopy(o); o2["reward_info"]["hornet_hp"] = 1; o2["hornet"]["hp"] = 1; o2["hornet"]["state"] = "X"
    assert np.array_equal(build_numbers(o, []), build_numbers(o2, []))


def test_image_channels():
    o, out, b = run(FakeHkClient(), 12)
    img = out["img"]
    assert img.shape == (17, 86, 86) and img.dtype == np.float32
    assert img[0:4].max() <= 1 and img[0:4].min() >= 0
    for ch in (4, 7, 8, 11, 14):  # knight, slash (attacking), hornet, needle, sphere masks present
        assert set(np.unique(img[ch])) <= {0.0, 1.0} and img[ch].sum() >= 25, ch
    assert not np.array_equal(img[0], img[3])  # history differs
    assert len(b.frames) == 10


def test_history_lags():
    b = ObsBuilderV1(4); c = FakeHkClient(); c.reset()
    grays = []
    for i in range(12):
        o = c.step({}, 4, True); out = b.build(o); grays.append(b.frames[-1])
    for k, lag in enumerate((0, 1, 3, 9)):
        assert np.allclose(out["img"][k], grays[-1 - lag] / 255.0)


def test_box_sizing():
    assert paint_box(10, 10, 20, 30) == (8, 32, 8, 22)          # +2 px margin
    r0, r1, c0, c1 = paint_box(40, 40, 40.5, 40.3)               # tiny -> min 5x5
    assert r1 - r0 >= 5 and c1 - c0 >= 5
    assert paint_box(-5, -5, 1, 1) == (0, 3, 0, 3)               # clipped at border


def test_overlap_closer_wins():
    img = np.zeros((17, 86, 86), np.float32)
    far = {"x0": 40, "y0": 40, "x1": 50, "y1": 50, "vx": 20.0, "vy": 0}
    near = {"x0": 44, "y0": 44, "x1": 54, "y1": 54, "vx": -20.0, "vy": 0}
    paint_group(img, CH["needle"], [near, far], knight_px=(60, 60))
    assert img[CH["needle"] + 1, 46, 46] == -1.0  # overlap -> near (to knight) value
    img2 = np.zeros_like(img)
    paint_group(img2, CH["needle"], [far, near], knight_px=(30, 30))
    assert img2[CH["needle"] + 1, 46, 46] == 1.0
    assert img[CH["hornet"]].sum() == 0  # other types untouched


def test_reward_terms():
    c = FakeHkClient(); r = Stage1Reward(); o0 = c.reset(); r.reset(o0)
    o = copy.deepcopy(o0); o["reward_info"]["dmg_dealt"] = 90; o["knight"]["hp"] = 4
    rew, t = r(o)
    assert t["damage"] == pytest.approx(10 * 90 / 900) and t["mask_lost"] == -1 and t["step"] == -0.001
    o2 = copy.deepcopy(o); o2["win"] = True
    assert r(o2)[1]["win"] == 10
    o3 = copy.deepcopy(o2); o3["win"] = False; o3["loss"] = True
    assert r(o3)[1]["death"] == -5 and r(o3, weird=True)[1]["weird"] == -1


@pytest.mark.parametrize("cheat,kind", [("oob", "knight_out_of_bounds"), ("idle", "hornet_idle"),
                                         ("fastkill", "impossibly_fast_kill"), ("weirddmg", "damage_without_normal_hit")])
def test_detector_flags(cheat, kind):
    c = FakeHkClient(cheat=cheat, hornet_hp=200); d = ExploitDetector(); c.reset()
    ended = False
    for s in range(200):
        a = {"attack": True} if cheat == "weirddmg" else {}
        if cheat == "weirddmg":
            c.k[:] = c.h  # stand on Hornet so attack lands
        o = c.step(a, 4, False); ended = d.check_step(o, s) or ended
        if o["done"]:
            break
    assert kind in [f["kind"] for f in d.flags]
    if cheat == "oob":
        assert ended


def test_clean_run_no_flags():
    c = FakeHkClient(); d = ExploitDetector(); c.reset()
    for s in range(100):
        d.check_step(c.step({"move": 1}, 4, False), s)
    assert d.flags == []


def test_truncation():
    env = HkEnvV1(FakeHkClient(hornet_hp=10 ** 6), CFG); env.reset()
    for i in range(100):
        o, r, term, trunc, info = env.step([1, 1, 0, 0, 0])
    assert trunc and not term and info["episode"]["len"] == 100


def test_model_variants():
    for variant, nd in (("full", 86), ("lean", len(LEAN_FIELDS))):
        p = Policy(nd, {**CFG["model"], "variant": variant})
        a, lp, ent, v = p.act(torch.zeros(3, nd), torch.zeros(3, 19 if p.hornet_crop else 17, 86, 86))
        assert a.shape == (3, 5) and v.shape == (3,)
    p = Policy(86, {**CFG["model"], "use_image": False})
    assert p.act(torch.zeros(2, 86), None)[0].shape == (2, 5)


def test_ppo_checkpoint_resume(tmp_path):
    cfg = copy.deepcopy(CFG)
    tr = T.Trainer(cfg, fake=True, run_dir=str(tmp_path))
    stats = tr.train(384)
    assert tr.update == 3 and np.isfinite(stats["v_loss"])
    assert (tmp_path / "last.pt").exists() and (tmp_path / "progress.csv").exists()
    w = tr.net.pi.weight.detach().clone()
    tr2 = T.Trainer(cfg, fake=True, run_dir=str(tmp_path), resume=True)
    assert tr2.global_step == 384 and torch.equal(tr2.net.pi.weight, w)
    tr2.train(512); assert tr2.update == 4


def test_flag_records_and_replays(tmp_path):
    cfg = copy.deepcopy(CFG); cfg["fake"] = {"cheat": "oob"}
    tr = T.Trainer(cfg, fake=True, run_dir=str(tmp_path)); tr.train(128)
    ev = (tmp_path / "recordings" / "events.jsonl").read_text()
    assert "flagged" in ev and "replay" in ev and "knight_out_of_bounds" in ev
    assert tr.env.client.blackbox_dumps


def test_hornet_crop_channels():
    import base64
    from hkgym.obs_v1 import ObsBuilderV1
    b = ObsBuilderV1(4, "full", hornet_crop=True)
    c1 = np.full((32, 32), 255, np.uint8); c0 = np.zeros((32, 32), np.uint8)
    mk = lambda c: {"vision": {"w": 86, "h": 86, "gray": base64.b64encode(np.zeros((86, 86), np.uint8).tobytes()).decode(),
                               "hornet_crop": base64.b64encode(c.tobytes()).decode(), "objects": []}}
    b.build_image(mk(c0)); img = b.build_image(mk(c1))
    assert img.shape == (19, 86, 86) and img[17, :32, :32].min() == 1.0 and img[18, :32, :32].max() == 0.0 and img[17, 40:].max() == 0
