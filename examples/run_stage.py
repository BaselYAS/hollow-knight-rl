"""Example launcher: build the mod, start the game(s) and train one curriculum stage.

Run it from an interactive Windows desktop session (not over SSH - launching the game from SSH can log Steam off).
Paths come from hkgym/paths.py (set HK_GAME_DIR / HKRL_HOME first).

    python examples/run_stage.py configs/stage1e_ratio.yaml
    python examples/run_stage.py configs/stage2a_dojo_v2.yaml --init-from runs/stage1e_ratio/last.pt
    python examples/run_stage.py configs/stage3_3masks_vec2.yaml --init-from runs/stage2a_dojo_v2/last.pt
    python examples/run_stage.py configs/stage4_2masks_vec2.yaml --init-from runs/stage3_3masks/last.pt

If the config's run_dir already has last.pt, training resumes from it instead of warm-starting.
Configs with env.num_envs: 2 also prepare a second game copy (hkgym.paths.HK2_DIR, hard links where possible).
train.py itself installs the mod on start and removes it again on exit, so normal play stays vanilla.
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import modctl, vecctl                       # noqa: E402
from train import load_cfg                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--init-from", help="checkpoint to warm-start from (ignored when the run dir already has last.pt)")
a = ap.parse_args()

if vecctl.in_ssh():
    sys.exit("refusing: SSH session - run this from the desktop session")
cfg = load_cfg(a.config)
run_dir = cfg["run_dir"]
resume = os.path.exists(os.path.join(run_dir, "last.pt"))
two_games = int(cfg["env"].get("num_envs", 1) or 1) > 1

if two_games:
    print("second game folder:", vecctl.HK2, flush=True)
    vecctl.prepare_hk2()

print("building the mod", flush=True)
if subprocess.run([sys.executable, "build_mod.py"]).returncode:
    sys.exit("mod build failed")

print("stop game:", modctl.stop_game(), "| install:", modctl.install(), flush=True)
if two_games:
    print("install 2nd copy:", vecctl.install2(), flush=True)

subprocess.run([sys.executable, "launch_game.py"])
if two_games:
    print("2nd game:", vecctl.launch2(), flush=True)

args = ["--config", a.config]
if resume:
    args.append("--resume")
elif a.init_from:
    args += ["--init-from", a.init_from]
sys.argv = ["train.py"] + args
print("starting: train.py", " ".join(args), flush=True)
import runpy                                # noqa: E402
runpy.run_path("train.py", run_name="__main__")
