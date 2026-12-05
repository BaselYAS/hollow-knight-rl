"""Self-Imitation Learning: episode buffer (top-K by return, wins_only, RAM cap), SIL loss,
trainer integration (real fights only, skips on target_kl stop / critic warm-up, logging), and SIL OFF = old trainer.
Fake backend only."""
import copy, json, os, subprocess, sys
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
from hkrl.sil import SILBuffer, discounted_returns, sil_loss, step_bytes
import train as T

T.time.sleep = lambda s: None
S3 = os.path.join(ROOT, "configs", "stage3_3masks.yaml")
S3SIL = os.path.join(ROOT, "configs", "stage3_3masks_sil.yaml")
ND, IMG = 4, (3, 8, 8)


def fight(ret, T_=10, win=True, val=0.0):
    rew = np.zeros(T_, np.float32); rew[-1] = ret
    return dict(num=np.zeros((T_, ND)), img=np.zeros((T_,) + IMG), act=np.zeros((T_, 5), np.int64), rew=rew,
                val=np.full(T_, val, np.float32), win=win)


# ---------------------------------------------------------------- buffer
def test_discounted_returns():
    R = discounted_returns([1.0, 0.0, 2.0], 0.5)
    assert R == pytest.approx([1 + 0.25 * 2, 0.5 * 2, 2.0])


def test_buffer_keeps_top_k_by_return():
    b = SILBuffer(capacity=3, max_steps=10_000, gamma=0.99)
    for r in [5, 1, 9, 3, 7, 2]:
        b.add(**fight(r))
    assert sorted(e["ret"] for e in b.eps) == [5, 7, 9] and b.steps == 30


def test_wins_only_filter_and_min_return():
    b = SILBuffer(capacity=10, max_steps=10_000)                     # default wins_only=True
    assert not b.add(**fight(100, win=False)) and b.add(**fight(1, win=True))
    assert [e["win"] for e in b.eps] == [True]
    b2 = SILBuffer(capacity=10, max_steps=10_000, wins_only=False, min_return=50)
    assert b2.add(**fight(100, win=False)) and not b2.add(**fight(10, win=True))
    assert [e["ret"] for e in b2.eps] == [100]


def test_memory_budget_respected():
    b = SILBuffer(capacity=150, max_steps=100)
    for r in range(10):
        b.add(**fight(r, T_=40))
        assert b.steps <= 100 and sum(e["len"] for e in b.eps) == b.steps
        assert b.nbytes() <= 100 * step_bytes(ND, IMG)
    assert sorted(e["ret"] for e in b.eps) == [8, 9]                    # 2 x 40 steps fit, the best two
    assert not b.add(**fight(1000, T_=101))                              # longer than the whole budget -> rejected
    assert b.eps[0]["img"].dtype == np.float16 and b.eps[0]["num"].dtype == np.float32




def test_prioritised_sampling_prefers_large_R_minus_V():
    b = SILBuffer(capacity=10, max_steps=10_000, alpha=1.0, prio_eps=1e-3, seed=1)
    b.add(**fight(1.0, T_=10, val=0.0)); b.add(**fight(100.0, T_=10, val=0.0))
    ei, ti = b.sample(2000)
    hi = int(np.argmax([e["ret"] for e in b.eps]))
    assert np.mean(ei == hi) > 0.9
    b.update_prio(ei, ti, np.full(len(ei), -5.0))                        # R <= V now -> priority clipped to 0
    assert all((e["prio"][t] >= 0) for e in b.eps for t in range(e["len"]))


# ---------------------------------------------------------------- loss
def test_sil_loss_zero_when_R_le_V():
    lp = torch.tensor([-1.0, -2.0], requires_grad=True); v = torch.tensor([1.0, 3.0], requires_grad=True)
    loss, pg, vl, fp = sil_loss(lp, v, torch.tensor([1.0, 2.0]), vf_coef=0.01)
    loss.backward()
    assert loss.item() == 0.0 and fp == 0.0
    assert torch.all(lp.grad == 0) and torch.all(v.grad == 0)


def test_sil_loss_positive_when_R_gt_V_and_pushes_both_up():
    lp = torch.tensor([-1.0, -2.0], requires_grad=True); v = torch.tensor([0.0, 5.0], requires_grad=True)
    loss, pg, vl, fp = sil_loss(lp, v, torch.tensor([2.0, 1.0]), vf_coef=0.5)
    loss.backward()
    assert loss.item() > 0 and fp == 0.5
    assert pg.item() == pytest.approx(-(-1.0 * 2.0) / 2) and vl.item() == pytest.approx(0.5 * 4 / 2)
    assert lp.grad[0] < 0 and lp.grad[1] == 0          # descent raises log pi only where R > V
    assert v.grad[0] < 0 and v.grad[1] == 0            # and raises V only there


# ---------------------------------------------------------------- configs


# ---------------------------------------------------------------- trainer
def cfg3(sil=None, **over):
    c = T.load_cfg(S3)
    c["ppo"].update({"n_steps": 256, "minibatch": 64, "epochs": 1, "critic_warmup_updates": 0})
    c["threads"] = 2; c["device"] = "cpu"
    c["fake"] = {"seed": 0, "hornet_hp": 300}
    c["recording"] = {**c["recording"], "obs_enabled": False, "blackbox": False}
    c["exam"] = {**c["exam"], "every": 2}
    if sil is not None:
        c["sil"] = sil
    for k, v in over.items(): c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    return c


def weights(tr):
    return {k: v.clone() for k, v in tr.net.state_dict().items()}


def test_sil_disabled_block_identical_to_no_block(tmp_path):
    t1 = T.Trainer(cfg3(), fake=True, run_dir=str(tmp_path / "a")); t1.train(512)
    t2 = T.Trainer(cfg3(sil={"enabled": False, "capacity": 3}), fake=True, run_dir=str(tmp_path / "b")); t2.train(512)
    assert t2.sil is None
    w1, w2 = weights(t1), weights(t2)
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
    assert open(tmp_path / "a" / "progress.csv").read() == open(tmp_path / "b" / "progress.csv").read()
    u1 = [json.loads(l) for l in open(tmp_path / "a" / "updates.csv")]; u2 = [json.loads(l) for l in open(tmp_path / "b" / "updates.csv")]
    for x in u1 + u2: x.pop("steps_per_s")
    assert u1 == u2


def test_sil_on_stores_only_real_wins_and_logs(tmp_path):
    tr = T.Trainer(cfg3(sil={"enabled": True, "min_steps": 1}), fake=True, run_dir=str(tmp_path))
    exam_calls = []; orig = tr.run_exam
    tr.run_exam = lambda: (exam_calls.append(len(tr.sil.eps)), orig())[1]
    tr.train(1536)
    import csv
    rows = list(csv.DictReader(open(tmp_path / "progress.csv")))
    wins = [r for r in rows if r["win"] == "1"]
    assert wins and len(tr.sil.eps) == len(wins)                         # every training win kept, nothing else
    assert all(e["win"] for e in tr.sil.eps)
    assert sorted(e["ret"] for e in tr.sil.eps) == pytest.approx(sorted(float(r["return"]) for r in wins), abs=1e-3)
    assert exam_calls                                                     # exams ran; their fights never entered the buffer
    ups = [json.loads(l) for l in open(tmp_path / "updates.csv")]
    for k in ("sil_loss", "sil_frac_positive", "sil_buf_eps", "sil_buf_steps", "sil_buf_mean_return"):
        assert k in ups[-1]
    assert any(u["sil_skipped"] == 0 and u["sil_mb"] == 2 for u in ups)


def test_sil_skipped_on_kl_stop_and_warmup(tmp_path):
    tr = T.Trainer(cfg3(sil={"enabled": True, "min_steps": 1}), fake=True, run_dir=str(tmp_path))
    tr.sil.add(**{**fight(500.0, T_=20), "num": np.zeros((20, tr.env.builder.num_dim)),
                  "img": np.zeros((20, tr.env.builder.n_ch, 86, 86))})
    w0 = weights(tr)
    for kw in ({"kl_stopped": True}, {"critic_only": True}):
        s = tr.sil_update(**kw)
        assert s["sil_skipped"] == 1.0 and s["sil_mb"] == 0
        assert all(torch.equal(w0[k], v) for k, v in tr.net.state_dict().items())
    s = tr.sil_update()
    assert s["sil_skipped"] == 0.0 and s["sil_mb"] == 2 and s["sil_frac_positive"] > 0 and s["sil_loss"] != 0
    assert any(not torch.equal(w0[k], v) for k, v in tr.net.state_dict().items())




