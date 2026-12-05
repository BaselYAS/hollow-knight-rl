"""Stage 2a: combo reward, dojo schedule, is_dojo input expansion, critic warm-up / entropy boost,
exam fights outside the PPO batch, and the stage-1e no-change fingerprint. Fake backend only."""
import copy, csv, json, os, subprocess, sys
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
from hkrl.reward import Stage1Reward
from hkrl.model import Policy, expand_num_input
import train as T

T.time.sleep = lambda s: None   # skip the 5 s win-outro wall-clock wait in _save_win


# ---------------------------------------------------------------- combo reward
def ob(t_hits=0, t_hurt=0, hp=5, win=False):
    return {"knight": {"hp": hp}, "win": win,
            "reward_info": {"hits_dealt": t_hits, "dmg_dealt": 21 * t_hits, "hits_taken": t_hurt, "dmg_taken": t_hurt}}


def fight(events, cfg=None, dojo=False, dt=1 / 15):
    """events: list of (time_s, 'hit'|'hurt'|'win'); one reward call per event (+ steps in between don't matter)."""
    r = Stage1Reward({"mode": "combo", "combo": cfg or {}})
    hits = hurts = 0; hp = 5
    r.reset({"knight": {"hp": 5}}, dojo=dojo)
    total = 0.0; terms = {}
    for t, e in events:
        if e == "hit": hits += 1
        if e == "hurt": hurts += 1; hp = hp if dojo else hp - 1
        rew, tt = r(ob(hits, hurts, hp, win=(e == "win")), elapsed_s=t)
        total += rew
        for k, v in tt.items(): terms[k] = terms.get(k, 0) + v
    return total, terms, r


def test_six_clean_quick_hits_beat_five_hits_hurt_one_hit():
    clean = fight([(1 + 0.5 * i, "hit") for i in range(6)])[0]
    mixed = fight([(1 + 0.5 * i, "hit") for i in range(5)] + [(3.6, "hurt"), (4.0, "hit")])[0]
    assert clean > mixed
    assert clean > 6.0            # streak multipliers on top of 6 x base
    assert clean - mixed > 2.0    # the hit taken costs more than k=2 (the lost streak on top)


def test_quick_hits_worth_more_than_slow_hits():
    quick = fight([(1 + 0.4 * i, "hit") for i in range(5)])[0]
    slow = fight([(1 + 3.5 * i, "hit") for i in range(5)])[0]   # still inside the 4 s timeout
    assert quick > slow > 5.0


def test_combo_resets_after_timeout_no_pause():
    _, _, r = fight([(1.0, "hit"), (1.3, "hit"), (1.6, "hit")])
    assert r.combo > 3
    r(ob(3, 0), elapsed_s=1.6 + 4.01)            # 4 s without a hit -> combo gone (Hornet ran away: no pause)
    assert r.combo == 0.0 and r.clean == 3        # clean streak only resets on being hit
    # the first hit after the timeout pays the un-boosted combo (clean bonus only)
    rew, t = r(ob(4, 0), elapsed_s=6.0)
    assert t["hit"] == pytest.approx(1.0 * (1 + 0.05 * 3))


def test_hurt_resets_combo_and_clean_and_costs_k():
    _, _, r = fight([(1.0, "hit"), (1.3, "hit")], cfg={"k": 2.0})
    rew, t = r(ob(2, 1, hp=4), elapsed_s=1.5)
    assert t["hurt"] == -2.0 and r.combo == 0 and r.clean == 0


def test_caps_hold():
    cfg = {"combo_cap": 5.0, "clean_cap": 4, "a": 0.1, "b": 0.05}
    total, terms, r = fight([(1 + 0.1 * i, "hit") for i in range(60)], cfg=cfg)
    assert r.combo == 5.0 and r.clean == 4 and r.combo_max == 5.0
    max_mult = (1 + 0.1 * 5) * (1 + 0.05 * 4)
    rew, t = r(ob(61, 0), elapsed_s=7.1)
    assert t["hit"] == pytest.approx(max_mult)          # never above the capped multiplier
    assert total <= 60 * max_mult + 1e-9


def test_quick_bonus_capped():
    _, _, r = fight([(1.0, "hit"), (1.0 + 1 / 15, "hit")], cfg={"quick_cap": 2.0})
    assert r.combo == pytest.approx(1 + 1 + 2.0)        # gap 0.067 s -> 1/0.25 = 4 -> capped at 2


def test_win_bonus_real_only_and_no_death_penalty():
    _, t_real, _ = fight([(1.0, "hit"), (2.0, "win")])
    assert t_real["win_bonus"] == pytest.approx(5.0 * 5)
    _, t_dojo, _ = fight([(1.0, "hit"), (2.0, "win")], dojo=True)
    assert "win_bonus" not in t_dojo
    r = Stage1Reward({"mode": "combo"}); r.reset({"knight": {"hp": 1}})
    o = ob(0, 1, hp=0); o["loss"] = True; o["done"] = True
    rew, t = r(o, elapsed_s=3.0)
    assert rew == pytest.approx(-2.0) and set(t) == {"hit", "hurt"}   # only the -k for the hit, nothing for dying


def test_k_rule_documented_trading_beats_hiding():
    # with k below hits-per-mask x base, trading (3 hits per mask taken) still pays more than hiding (0)
    ev = []
    t = 1.0
    for _ in range(4):
        for _ in range(3): ev.append((t, "hit")); t += 0.5
        ev.append((t, "hurt")); t += 0.5
    assert fight(ev, cfg={"k": 2.0})[0] > 0


# ---------------------------------------------------------------- configs
def cfg2a(**over):
    c = T.load_cfg(os.path.join(ROOT, "configs", "stage2a_aggro.yaml"))
    c["ppo"].update({"n_steps": 128, "minibatch": 64, "epochs": 1})
    c["threads"] = 2; c["device"] = "cpu"
    c["fake"] = {"seed": 0, "hornet_hp": 300}
    c["recording"] = {**c["recording"], "obs_enabled": False, "blackbox": False}
    c["dojo"] = {**c["dojo"], "episode_s": 4.0}          # 60 steps per dojo fight in tests
    c["env"] = {**c["env"], "max_episode_steps": 80}
    for k, v in over.items(): c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    return c




# ---------------------------------------------------------------- dojo schedule + env






# ---------------------------------------------------------------- input expansion




# ---------------------------------------------------------------- critic warm-up + entropy boost




# ---------------------------------------------------------------- exam fights




# ---------------------------------------------------------------- stage 1e unchanged
