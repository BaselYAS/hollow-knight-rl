"""Stage 2a FINAL "Dojo": chain reward, dojo 24/7 with slots that continue the same
fight (no reset, chain kept), no mode input (plain warm start), exam fights every Nth slot. Fake backend only."""
import csv, json, os, sys
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
from hkrl.reward import Stage1Reward
import train as T

T.time.sleep = lambda s: None


# ---------------------------------------------------------------- chain reward
def ob(hits=0, hurt=0, hp=5):
    return {"knight": {"hp": hp}, "win": False,
            "reward_info": {"hits_dealt": hits, "dmg_dealt": 21 * hits, "hits_taken": hurt, "dmg_taken": hurt}}


class Fight:
    def __init__(self, **cfg):
        self.r = Stage1Reward({"mode": "chain", "chain": cfg})
        self.r.reset({"knight": {"hp": 5}}, dojo=True)
        self.hits = self.hurt = 0

    def at(self, t, hits=0, hurt=0):
        self.hits += hits; self.hurt += hurt
        return self.r(ob(self.hits, self.hurt), elapsed_s=t)[0]


def test_first_hit_is_base():
    assert Fight().at(1.0, hits=1) == pytest.approx(10.0)


def test_second_hit_0_6s_later():
    f = Fight(); f.at(1.0, hits=1)
    assert f.at(1.6, hits=1) == pytest.approx(10 + 0.7 * 2)            # 11.4


def test_chain_resets_after_2s():
    f = Fight(); f.at(1.0, hits=1); f.at(1.5, hits=1); assert f.r.hit_count == 2
    assert f.at(3.4, hits=0) == 0.0 and f.r.hit_count == 2              # 1.9 s: still alive
    assert f.at(3.5, hits=0) == 0.0 and f.r.hit_count == 0              # 2.0 s without a hit -> chain over
    assert f.at(3.6, hits=1) == pytest.approx(10.0) and f.r.hit_count == 1   # first hit of a new chain


def test_timeout_when_hornet_runs_away_no_pause():
    f = Fight(); f.at(1.0, hits=1); f.at(1.2, hits=1)
    assert f.at(5.0, hits=1) == pytest.approx(10.0) and f.r.hit_count == 1   # long gap -> new chain, base only


def test_chain_resets_on_being_hit():
    f = Fight(); f.at(1.0, hits=1); f.at(1.4, hits=1); f.at(1.8, hits=1); assert f.r.hit_count == 3
    assert f.at(1.9, hurt=1) == 0.0 and f.r.hit_count == 0              # no penalty, chain gone
    assert f.at(2.0, hits=1) == pytest.approx(10.0) and f.r.hit_count == 1


def test_cap_20():
    f = Fight(); t = 1.0; rs = []
    for _ in range(30):
        rs.append(f.at(t, hits=1)); t += 0.5                             # alpha = 0.75
    assert f.r.hit_count == 20 and f.r.chain_max == 20
    assert rs[24] == pytest.approx(10 + 0.75 * 20) and rs[29] == rs[24]
    assert max(rs) == pytest.approx(25.0)


def test_hiding_pays_zero_and_no_penalties():
    f = Fight(); tot = 0.0
    for i in range(1, 2000):
        tot += f.at(i / 15, hurt=1 if i % 50 == 0 else 0)
    assert tot == 0.0


def test_hit_count_counts_events_not_damage():
    f = Fight(); f.at(1.0, hits=1)
    r = f.r(ob(2, 0) | {"reward_info": {"hits_dealt": 2, "dmg_dealt": 500, "hits_taken": 0}}, elapsed_s=1.0)[0]
    assert r == pytest.approx(10 + 1.0 * 2)                              # same step: gap 0 -> alpha 1


def test_two_hits_in_one_step():
    f = Fight()
    assert f.at(1.0, hits=2) == pytest.approx(10.0 + 10 + 1.0 * 2)       # 1st: chain start (0), 2nd: gap 0


# ---------------------------------------------------------------- config


def cfgd(**over):
    c = T.load_cfg(os.path.join(ROOT, "configs", "stage2a_dojo.yaml"))
    c["ppo"].update({"n_steps": 60, "minibatch": 30, "epochs": 1})       # 1 rollout = 1 slot
    c["threads"] = 2; c["device"] = "cpu"
    c["fake"] = {"seed": 0, "hornet_hp": 300}
    c["recording"] = {**c["recording"], "obs_enabled": False, "blackbox": False}
    c["dojo"] = {**c["dojo"], "episode_s": 4.0}                          # 60 steps per slot
    c["env"] = {**c["env"], "max_episode_steps": 80}
    for k, v in over.items(): c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    return c




# ---------------------------------------------------------------- dojo 24/7, continuous slots




# ---------------------------------------------------------------- exam every Nth slot
