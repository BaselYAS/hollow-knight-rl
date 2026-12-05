"""vec2: env.num_envs game instances. Fake backend only.
- default (no num_envs) = the old single-env trainer; the vectorised loop with N=1 gives the SAME numbers as train()
- N=2: two fake clients, batched policy forward, per-env GAE, per-env episode accounting, exams on env 0 only,
  a crash of one env does not kill training (that env is relaunched + reset), masks check per env (never retried)
- vecctl helpers (hk2 copy, instance-2 mod cfg) on temp folders; the mod's port/no_save switches default to the old values."""
import copy, csv, json, os, re, sys, tempfile
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "tools")]
import train as T
import vecctl
from fake_hk import FakeHkClient

T.time.sleep = lambda s: None
S3 = os.path.join(ROOT, "configs", "stage3_3masks.yaml")
S3FAKE = os.path.join(ROOT, "configs", "test_stage3_fake.yaml")   # exam every 3rd fight


class CountClient(FakeHkClient):
    """fake backend that counts steps / resets and can fail on chosen step or reset numbers"""
    def __init__(self, fail_steps=(), fail_resets=(), **kw):
        super().__init__(**kw); self.n_step = 0; self.n_reset = 0
        self.fail_steps, self.fail_resets = set(fail_steps), set(fail_resets)

    def request(self, req):
        c = req.get("cmd")
        if c == "step":
            self.n_step += 1
            if self.n_step in self.fail_steps:
                raise ConnectionError(f"fake crash at step {self.n_step}")
        if c == "reset":
            self.n_reset += 1
            if self.n_reset in self.fail_resets:
                raise ConnectionError(f"fake crash at reset {self.n_reset}")
        return super().request(req)


def run(cfg, steps, clients=None, monkeypatch=None):
    """Trainer on the fake backend; clients = {i: (client, relaunch)} replaces env i's client (i>=1 via make_client_i)."""
    if clients and monkeypatch is not None:
        if 0 in clients:
            monkeypatch.setattr(T, "make_client", lambda c, f: clients[0])
        monkeypatch.setattr(T, "make_client_i", lambda c, f, i: clients[i])
    rd = tempfile.mkdtemp(prefix="vec2_")
    tr = T.Trainer(cfg, fake=True, run_dir=rd)
    tr.train(steps)
    return tr, rd


def rows(rd, name):
    p = os.path.join(rd, name)
    if not os.path.exists(p):
        return []
    if name.endswith(".csv") and name != "updates.csv":
        return list(csv.DictReader(open(p)))
    return [json.loads(l) for l in open(p)]


# ---------------- defaults / identity ----------------
def test_default_is_single_env_old_path():
    c = T.load_cfg(S3)
    assert "num_envs" not in c["env"]
    tr = T.Trainer(c, fake=True, run_dir=tempfile.mkdtemp())
    assert tr.num_envs == 1 and tr.vec_path is False and tr.envs == [tr.env]


def test_no_num_envs_in_existing_configs():
    for f in sorted(os.listdir(os.path.join(ROOT, "configs"))):
        if f.endswith(".yaml") and "vec2" not in f:
            assert int(T.load_cfg(os.path.join(ROOT, "configs", f))["env"].get("num_envs", 1)) == 1, f




# ---------------- GAE ----------------
def old_gae(val, rew, done, last_v, g, lam):
    """train()'s single-env loop, verbatim"""
    n = len(val); adv = torch.zeros(n); gae = 0.0
    for i in reversed(range(n)):
        nv = last_v if i == n - 1 else val[i + 1]
        nonterm = 1.0 - done[i]
        delta = rew[i] + g * nv * nonterm - val[i]
        gae = delta + g * lam * nonterm * gae
        adv[i] = gae
    return adv


def test_gae_per_env_equals_single_env_loop_per_column():
    rng = np.random.default_rng(1); Tn, N, g, lam = 300, 3, 0.998, 0.95
    val = torch.tensor(rng.normal(size=(Tn, N)), dtype=torch.float32)
    rew = torch.tensor(rng.normal(size=(Tn, N)) * 5, dtype=torch.float32)
    done = torch.tensor(rng.random((Tn, N)) < 0.02, dtype=torch.float32)
    last_v = [float(x) for x in torch.tensor(rng.normal(size=N), dtype=torch.float32)]
    adv = T.gae_per_env(val, rew, done, last_v, g, lam)
    for i in range(N):
        assert torch.equal(adv[:, i], old_gae(val[:, i], rew[:, i], done[:, i], last_v[i], g, lam)), i


def test_gae_envs_do_not_leak_into_each_other():
    Tn, g, lam = 50, 0.99, 0.95
    val = torch.zeros(Tn, 2); rew = torch.zeros(Tn, 2); done = torch.zeros(Tn, 2)
    rew[10, 1] = 100.0; done[20, 1] = 1.0           # env 1: a big reward and an episode end
    adv = T.gae_per_env(val, rew, done, [0.0, 5.0], g, lam)
    assert torch.all(adv[:, 0] == 0)                 # env 0 sees nothing of env 1
    assert adv[10, 1] == 100.0 and adv[5, 1] > 0 and adv[11, 1] == 0
    assert adv[-1, 1] == pytest.approx(g * 5.0)      # env 1 bootstraps from ITS last value only after its done


# ---------------- N = 2 ----------------
def cfg2(base=S3FAKE, **env):
    c = T.load_cfg(base); c["env"]["num_envs"] = 2; c["env"].update(env)
    c["ppo"]["critic_warmup_updates"] = 0
    return c


def test_two_fake_clients_batch_and_accounting(monkeypatch):
    c0, c1 = CountClient(seed=0), CountClient(seed=1)
    tr, rd = run(cfg2(), 4096, {0: (c0, None), 1: (c1, None)}, monkeypatch)
    assert len(tr.envs) == 2 and tr.envs[1].client is c1
    ups = rows(rd, "updates.csv"); prog = rows(rd, "progress.csv"); hits = rows(rd, "hits.jsonl"); exams = rows(rd, "exam.csv")
    assert [u["step"] for u in ups] == [2048, 4096]           # total batch stays n_steps (2 x 1024)
    assert tr.global_step == 4096
    exam_steps = sum(int(e["len"]) + 1 for e in exams)        # exam fights: steps + the reset's initial step
    assert c1.n_step == 2048 + c1.n_reset                     # env 1: 1024 per rollout (+1 initial step per reset)
    assert c0.n_step == 2048 + c0.n_reset - len(exams) + exam_steps
    # per-env episode accounting: progress.csv / hits.jsonl / updates.csv agree
    for i in (0, 1):
        n_prog = sum(1 for r in prog if r["env"] == str(i))
        assert n_prog == sum(1 for h in hits if h.get("env") == i and h.get("mode") != "exam")
        assert n_prog == sum(int(u[f"eps_env{i}"]) for u in ups)
        assert sum(1 for r in prog if r["env"] == str(i) and r["win"] == "1") == sum(int(u[f"wins_env{i}"]) for u in ups)
    assert {r["env"] for r in prog} == {"0", "1"}
    assert int(prog[-1]["episode"]) == len(prog) == tr.episodes
    # exams on env 0 only: env 1 was reset only for its own training fights
    assert exams and c1.n_reset == 1 + sum(int(u["eps_env1"]) for u in ups)
    assert c0.n_reset == 1 + sum(int(u["eps_env0"]) for u in ups) + len(exams)
    assert all(getattr(e, "_masks_ok_logged", False) for e in tr.envs)   # masks check ran on both


def test_crash_of_one_env_does_not_kill_training(monkeypatch):
    c0 = CountClient(seed=0)
    c1 = CountClient(seed=1, fail_steps={300}, fail_resets={4})   # dies mid-fight, then its next reset fails once too
    relaunched = []
    def relaunch():
        nc = CountClient(seed=11); relaunched.append(nc); return nc
    tr, rd = run(cfg2(), 4096, {0: (c0, None), 1: (c1, relaunch)}, monkeypatch)
    ups = rows(rd, "updates.csv")
    assert tr.global_step == 4096 and len(ups) == 2
    assert sum(u["crashes_env1"] for u in ups) >= 1 and sum(u["crashes_env0"] for u in ups) == 0
    assert relaunched and tr.envs[1].client is relaunched[-1]
    assert tr.envs[0].client is c0


def test_crash_reset_retries_then_relaunch(monkeypatch):
    c1 = CountClient(seed=1, fail_resets={2, 3})                  # two failed resets in a row after the first fight
    new = []
    def relaunch():
        new.append(CountClient(seed=21)); return new[-1]
    c = cfg2(vec_reset_retries=3)
    tr, rd = run(c, 2048, {0: (CountClient(seed=0), None), 1: (c1, None)}, monkeypatch)
    assert tr.global_step == 2048   # no relaunch hook (fake): the same client is retried and comes back
    c1b = CountClient(seed=1, fail_resets={2, 3, 4, 5, 6})
    with pytest.raises(ConnectionError):   # beyond the retries -> stops loudly (does not loop forever)
        run(c, 2048, {0: (CountClient(seed=0), None), 1: (c1b, None)}, monkeypatch)


def test_masks_check_per_env_is_never_retried(monkeypatch):
    class WrongMasks(CountClient):
        def reset(self, loadout=None):
            o = super().reset(loadout); o["knight"]["max_hp"] = o["knight"]["hp"] = 5; return o
    with pytest.raises(RuntimeError, match=r"masks check FAILED.*env 1"):
        run(cfg2(), 2048, {0: (CountClient(seed=0), None), 1: (WrongMasks(seed=1), None)}, monkeypatch)


def test_win_saving_per_env(monkeypatch):
    """a win on env 1 is saved like a win on env 0 (wins/*.json), with that env's episode"""
    c = cfg2(); c["recording"]["win_ckpt"] = "all"
    tr, rd = run(c, 6144, {0: (CountClient(seed=0), None), 1: (CountClient(seed=1), None)}, monkeypatch)
    prog = rows(rd, "progress.csv"); wins_d = os.path.join(rd, "wins")
    won = [r for r in prog if r["win"] == "1"]
    assert won, "no fake win in 6144 steps"
    files = {f for f in os.listdir(wins_d) if f.startswith("win_") and f.endswith(".json")}
    assert {f"win_{int(r['episode']):06d}.json" for r in won} <= files


def test_n_steps_per_env_override(monkeypatch):
    c = cfg2(n_steps_per_env=1024); c["ppo"]["n_steps"] = 2048
    tr, rd = run(c, 2048, {0: (CountClient(seed=0), None), 1: (CountClient(seed=1), None)}, monkeypatch)
    assert [u["step"] for u in rows(rd, "updates.csv")] == [2048]


def test_resumed_single_env_csv_keeps_its_columns(monkeypatch):
    """vec2 resuming a run whose progress.csv has no env column -> rows keep the old columns (no misaligned CSV)"""
    c = T.load_cfg(S3FAKE); c["ppo"]["critic_warmup_updates"] = 0
    tr, rd = run(c, 2048)
    c2 = cfg2()
    monkeypatch.setattr(T, "make_client_i", lambda cc, f, i: (CountClient(seed=i), None))
    tr2 = T.Trainer(c2, fake=True, run_dir=rd, resume=True); tr2.train(4096)
    hdr = open(os.path.join(rd, "progress.csv")).readline().strip().split(",")
    assert "env" not in hdr
    assert all(len(r) == len(hdr) for r in csv.reader(open(os.path.join(rd, "progress.csv"))))
    assert any("env" in h for h in rows(rd, "hits.jsonl"))




# ---------------- mod + vecctl ----------------
def test_mod_port_and_no_save_default_to_old_behaviour():
    s = open(os.path.join(ROOT, "mod", "HkGym", "HkGym.cs")).read()
    assert "public static int Port = 52525; public static bool NoSave = false;" in s
    assert "public static int Port => GymConf.Port;" in s
    assert re.search(r"if \(GymConf\.NoSave\)", s)   # save hook only registered with no_save
    assert "SaveGame(" not in s.replace("hook_SaveGame", "").replace("SaveGame_int_Action1", "").replace("no_save: SaveGame(", "")


def test_vecctl_prepare_install_remove(tmp_path):
    src = tmp_path / "Hollow Knight"; mods = src / "hollow_knight_Data" / "Managed" / "Mods"
    (mods / "HkGym").mkdir(parents=True); (mods / "Other").mkdir()
    (src / vecctl.EXE).write_bytes(b"exe"); (src / "hollow_knight_Data" / "data.unity3d").write_bytes(b"x" * 100)
    (mods / "HkGym" / "HkGym.dll").write_bytes(b"live mod of instance 1"); (mods / "Other" / "o.dll").write_bytes(b"o")
    dst = tmp_path / "hk2"
    r = vecctl.prepare_hk2(str(src), str(dst), log=lambda *a: None)
    assert r["linked"] + r["copied"] == 3
    assert (dst / vecctl.EXE).read_bytes() == b"exe" and (dst / "steam_appid.txt").read_text() == "367520"
    assert not (dst / "hollow_knight_Data" / "Managed" / "Mods" / "HkGym").exists()   # never copies instance 1's live mod
    assert (dst / "hollow_knight_Data" / "Managed" / "Mods" / "Other" / "o.dll").exists()
    assert vecctl.prepare_hk2(str(src), str(dst), log=lambda *a: None)["already"] == 3   # idempotent
    master = tmp_path / "mods_disabled" / "HkGym"; master.mkdir(parents=True); (master / "HkGym.dll").write_bytes(b"new")
    print(vecctl.install2(52526, True, master=str(master), dst=str(dst)))
    live = dst / "hollow_knight_Data" / "Managed" / "Mods" / "HkGym"
    assert (live / "HkGym.dll").read_bytes() == b"new"
    cfg = (live / "HkGym.cfg").read_text()
    assert "port=52526" in cfg and "no_save=1" in cfg and not (master / "HkGym.cfg").exists()
    assert not (mods / "HkGym" / "HkGym.cfg").exists()          # instance 1 untouched
    assert vecctl.uninstall2(str(dst)) == "hk2 mod uninstalled" and not live.exists()
    assert (src / vecctl.EXE).read_bytes() == b"exe"             # source intact
    assert vecctl.remove_hk2(str(dst)).startswith("removed") and (src / vecctl.EXE).exists()
    other = tmp_path / "notours"; other.mkdir(); (other / "f").write_text("x")
    with pytest.raises(RuntimeError):
        vecctl.prepare_hk2(str(src), str(other), log=lambda *a: None)
    with pytest.raises(RuntimeError):
        vecctl.remove_hk2(str(other))


def test_vecctl_refuses_launch_from_ssh(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 1 5.6.7.8 22")
    monkeypatch.setattr(vecctl, "port_up", lambda p, host="127.0.0.1": False)
    with pytest.raises(RuntimeError, match="SSH"):
        vecctl.launch2(port=52526)


