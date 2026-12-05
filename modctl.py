"""Mod install/uninstall + reliable game stop. The built mod lives in hkgym.paths.MOD_MASTER when not training,
so normal play stays vanilla."""
import os, shutil, subprocess, time
from hkgym.paths import GAME_DIR, MOD_MASTER
G = GAME_DIR
MODS = os.path.join(G, "hollow_knight_Data", "Managed", "Mods")
LIVE = os.path.join(MODS, "HkGym")
OFF = MOD_MASTER
EXE = "hollow_knight.exe"


def game_running():
    out = subprocess.run(f'tasklist /FI "IMAGENAME eq {EXE}" /NH', shell=True, capture_output=True, text=True).stdout
    return EXE.lower() in out.lower()


def stop_game(timeout=20):
    """Kill the game and VERIFY the process is gone. Returns 'stopped'/'not running'; raises if it survives."""
    if not game_running():
        return "not running"
    subprocess.run(f"taskkill /IM {EXE} /F /T", shell=True, capture_output=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not game_running():
            return "stopped"
        time.sleep(0.5)
    raise RuntimeError("hollow_knight.exe still running after taskkill")


def install():
    """Copy mods_disabled\\HkGym -> Mods\\HkGym (the disabled copy stays as the master)."""
    if not os.path.isdir(OFF):
        if os.path.isdir(LIVE): return "already live (no disabled copy?)"
        raise FileNotFoundError(OFF)
    if os.path.isdir(LIVE): shutil.rmtree(LIVE)
    shutil.copytree(OFF, LIVE)
    return "installed " + LIVE


def uninstall():
    """Remove Mods\\HkGym (master copy kept in mods_disabled). Game must not be running (dll locked)."""
    if not os.path.isdir(LIVE):
        return "not installed"
    if not os.path.isdir(OFF):  # keep a master copy before removing
        os.makedirs(os.path.dirname(OFF), exist_ok=True); shutil.move(LIVE, OFF); return "moved to " + OFF
    for _ in range(20):
        try: shutil.rmtree(LIVE); return "uninstalled (master in mods_disabled)"
        except PermissionError: time.sleep(0.5)
    raise RuntimeError("could not remove " + LIVE)
