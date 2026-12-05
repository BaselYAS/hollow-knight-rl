"""Machine-specific paths, all in one place. Set the environment variables to match your PC.

HK_GAME_DIR  your Hollow Knight install folder (the value below is only the usual Steam default - a placeholder)
HKRL_HOME    a working folder for this project (mod master copy, save backups, 2nd game copy); default ~/hkrl
"""
import os

GAME_DIR = os.environ.get("HK_GAME_DIR", r"C:\Program Files (x86)\Steam\steamapps\common\Hollow Knight")
WORK_DIR = os.environ.get("HKRL_HOME", os.path.join(os.path.expanduser("~"), "hkrl"))
MOD_MASTER = os.path.join(WORK_DIR, "mods_disabled", "HkGym")   # built mod; train.py copies it in/out of the game
HK2_DIR = os.path.join(WORK_DIR, "hk2")                          # 2nd game copy for two-instance training
SAVE_BACKUP = os.path.join(WORK_DIR, "backup", "saves")
