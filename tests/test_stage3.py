"""Stage 3 "two masks": real fights only, Knight with 2 masks, chain reward + time-to-kill bonus on wins,
exam every Nth fight with the masks setting logged. Fake backend only."""
import csv, os, sys
import numpy as np
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
from hkrl.reward import Stage1Reward
import train as T

T.time.sleep = lambda s: None
CFG = os.path.join(ROOT, "configs", "stage3_2masks.yaml")


def ob(hits=0, hurt=0, hp=2, win=False, loss=False, kill_time=None):
    return {"knight": {"hp": hp}, "win": win, "loss": loss, "kill_time": kill_time,
            "reward_info": {"hits_dealt": hits, "dmg_dealt": 21 * hits, "hits_taken": hurt, "dmg_taken": hurt}}


def s3_reward():
    r = Stage1Reward(T.load_cfg(CFG)["reward"]); r.reset(ob()); return r


# ---------------------------------------------------------------- time-to-kill bonus










def test_ttk_off_by_default_2a_unchanged():
    c2 = T.load_cfg(os.path.join(ROOT, "configs", "stage2a_dojo_v2.yaml"))
    assert "ttk_k" not in c2["reward"]["chain"]
    r = Stage1Reward(c2["reward"]); r.reset(ob(), dojo=False)
    rew, t = r(ob(win=True, kill_time=10.0), elapsed_s=10.0)
    assert rew == 0.0 and "ttk_bonus" not in t


# ---------------------------------------------------------------- config




# ---------------------------------------------------------------- trainer on the fake backend
def cfgd(**over):
    c = T.load_cfg(CFG)
    c["ppo"].update({"n_steps": 64, "minibatch": 32, "epochs": 1})
    c["threads"] = 2; c["device"] = "cpu"
    c["fake"] = {"seed": 0, "hornet_hp": 300}
    c["recording"] = {**c["recording"], "obs_enabled": False, "blackbox": False}
    c["env"] = {**c["env"], "max_episode_steps": 80}
    for k, v in over.items(): c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) else v
    return c












