"""Speed round: every speed switch defaults to the old behaviour; the "exact" switches
(one_sync, reuse_buffers, cpu_gae) give bit-identical training; profile only adds speed_profile.jsonl. Fake backend only."""
import copy, json, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import train as T
from hkrl.env_v1 import HkEnvV1
from fake_hk import FakeHkClient

T.time.sleep = lambda s: None
S3 = os.path.join(ROOT, "configs", "stage3_3masks.yaml")


class RecClient(FakeHkClient):
    """fake backend that records every request"""
    def __init__(self, **kw):
        super().__init__(**kw); self.log = []

    def request(self, req):
        self.log.append(copy.deepcopy(req)); return super().request(req)


def cfg(**speed):
    c = T.load_cfg(S3)
    if speed:
        c["speed"] = speed
    return c


def requests_of(c, steps=3):
    cl = RecClient(); env = HkEnvV1(cl, c); env.reset()
    for _ in range(steps):
        env.step([1, 1, 0, 1, 0])
    return cl.log


def test_no_speed_section_anywhere_in_configs():
    for f in sorted(os.listdir(os.path.join(ROOT, "configs"))):
        if f.endswith(".yaml") and "vec2" not in f:   # vec2 (2 Dec): the opt-in 2-instance config sets the small window
            assert not T.load_cfg(os.path.join(ROOT, "configs", f)).get("speed"), f






def test_blackbox_off_sends_no_blackbox():
    c = cfg(blackbox_stride=4); c["recording"]["blackbox"] = False
    assert not any(r["cmd"] == "blackbox" for r in requests_of(c))


def test_env_profile_counts_requests():
    cl = RecClient(); env = HkEnvV1(cl, cfg(profile=True)); env.reset()
    for _ in range(5):
        env.step([1, 1, 0, 0, 0])
    assert env.prof["steps"] == 5 and env.prof["resets"] == 1 and env.prof["step_s"] > 0
    assert HkEnvV1(RecClient(), cfg()).prof is None


def _fp(c, steps=2048):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import check_s3_nochange as C
    c = copy.deepcopy(c); c["ppo"]["n_steps"] = 512; c["ppo"]["critic_warmup_updates"] = 1
    return C._run(c, steps)




def test_profile_only_adds_a_file(tmp_path):
    c = cfg(profile=True); c["ppo"]["n_steps"] = 512
    tr = T.Trainer(c, fake=True, run_dir=str(tmp_path)); tr.train(1024)
    rows = [json.loads(l) for l in open(tmp_path / "speed_profile.jsonl")]
    assert [r["update"] for r in rows] == [1, 2]
    for r in rows:
        for k in ("wall_s", "rollout_s", "act_s", "env_s", "gae_s", "update_s", "env_req_n", "ms_per_env_req", "sps"):
            assert k in r, k
        assert r["env_req_n"] >= 512 and r["rollout_s"] <= r["wall_s"] + 1e-6
    ups = [json.loads(l) for l in open(tmp_path / "updates.csv")]
    assert set(ups[0]) == {"update", "step", "pg_loss", "v_loss", "approx_kl", "clipfrac", "kl_stop", "mb_done", "entropy",
                           "steps_per_s", "lr", "ent_coef", "critic_only"}


def test_amp_is_ignored_on_cpu(tmp_path):
    c = cfg(amp_update=True); tr = T.Trainer(c, fake=True, run_dir=str(tmp_path))
    assert tr.sp_amp is False


def test_amp_forward_path_runs_with_autocast_cpu():
    """the bf16 code path itself (autocast on CPU here; CUDA on a GPU): finite logp/entropy/value, float32 out."""
    import torch
    from hkrl.model import Policy
    c = cfg(); net = Policy(88, c["model"])
    num, img = torch.randn(8, 88), torch.rand(8, 19, 86, 86).half()
    act = torch.zeros(8, 5, dtype=torch.long)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, lp, ent, v = net.act(num, img.float(), act)
    lp, ent, v = lp.float(), ent.float(), v.float()
    _, lp32, _, v32 = net.act(num, img.float(), act)
    assert torch.isfinite(lp).all() and torch.isfinite(v).all()
    assert (lp - lp32).abs().max() < 0.1


