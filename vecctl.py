"""vec2: the SECOND Hollow Knight instance for num_envs=2 training.

Instance 1 = the normal Steam install (modctl.py, port 52525, launched via the Steam URI by hkgym.client.launch_game).
Instance 2 = hkgym.paths.HK2_DIR, a copy of the game folder (hard links where possible -> ~no extra disk),
             started directly (hollow_knight.exe + steam_appid.txt), windowed 640x360, mod on port 52526 + no_save.

  prepare_hk2()      create the copy if missing (idempotent; never touches the Steam folder)
  install2()/uninstall2()   HkGym into / out of hk2's Mods folder (+ HkGym.cfg: port, no_save)
  launch2()          start instance 2 and wait for its port (refuses inside an SSH session: launch only via the
                     interactive desktop session, like every other game launch)
  stop2()            kill ONLY the hk2 process (by exe path) and verify it is gone
  prefs_snapshot()/prefs_export()/prefs_restore()   guard for the game's registry prefs (resolution etc.), shared by
                     both instances: snapshot before, compare after, re-import the export if anything changed.
Everything is a no-op / refuses on non-Windows except the pure helpers used by the fake tests."""
import os, shutil, socket, subprocess, sys, time
from hkgym.paths import GAME_DIR, HK2_DIR, MOD_MASTER, WORK_DIR

G1 = GAME_DIR   # = modctl.G (the normal install, never written)
HK2 = HK2_DIR
EXE = "hollow_knight.exe"
APPID = "367520"
PORTS = (52525, 52526)                     # env i -> port PORTS[i]
MOD_OFF = MOD_MASTER   # master copy written by build_mod.py (= modctl.OFF)
PREFS_KEY = r"HKCU\Software\Team Cherry\Hollow Knight"
LOG2 = os.path.join(WORK_DIR, "hk2_player.log")
MARK = ".hkrl_vec2"                        # marker file: this folder was made by vecctl (safe to delete)


def mods_dir(game_dir):
    return os.path.join(game_dir, "hollow_knight_Data", "Managed", "Mods")


def port_of(i):
    return PORTS[i] if i < len(PORTS) else PORTS[0] + i


def in_ssh():
    """True inside an SSH session. Launching the game from SSH logs Steam off  -> refuse."""
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_CLIENT") or os.environ.get("SSH_TTY"))


def port_up(port, host="127.0.0.1"):
    try:
        socket.create_connection((host, port), timeout=1).close(); return True
    except OSError:
        return False


# ---------------- the copy ----------------
def prepare_hk2(src=G1, dst=HK2, link=True, log=print):
    """Mirror src -> dst. Files are hard-linked (same NTFS volume C:, no extra disk) and copied if linking fails.
    Skipped: Mods\\HkGym (installed separately with its own HkGym.cfg). Writes steam_appid.txt (so the exe runs
    directly, without Steam relaunching it) and the marker. Existing dst with the marker -> only missing files are
    added. Returns a dict with counts. Never writes into src."""
    if os.path.isdir(dst) and not os.path.exists(os.path.join(dst, MARK)) and os.listdir(dst):
        raise RuntimeError(f"{dst} exists but was not made by vecctl (no {MARK}) - not touching it")
    if not os.path.isfile(os.path.join(src, EXE)):
        raise FileNotFoundError(os.path.join(src, EXE))
    skip = os.path.normcase(os.path.join(mods_dir(src), "HkGym"))
    n_link = n_copy = n_have = 0; need = 0
    os.makedirs(dst, exist_ok=True)
    for root, dirs, files in os.walk(src):
        if os.path.normcase(root).startswith(skip):
            dirs[:] = []; continue
        rel = os.path.relpath(root, src); out = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out, exist_ok=True)
        for f in files:
            s, d = os.path.join(root, f), os.path.join(out, f)
            if os.path.exists(d):
                n_have += 1; continue
            try:
                if not link: raise OSError("copy requested")
                os.link(s, d); n_link += 1
            except OSError:
                need += os.path.getsize(s)
                free = shutil.disk_usage(out).free
                if free - os.path.getsize(s) < 10e9:   # disk guard (hard floor 10 GB free)
                    raise RuntimeError(f"not enough disk to copy {s} ({free / 1e9:.1f} GB free)")
                shutil.copy2(s, d); n_copy += 1
    with open(os.path.join(dst, "steam_appid.txt"), "w") as fh:
        fh.write(APPID)
    with open(os.path.join(dst, MARK), "w") as fh:
        fh.write(f"made by vecctl.prepare_hk2 from {src} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    r = {"dst": dst, "linked": n_link, "copied": n_copy, "copied_gb": round(need / 1e9, 2), "already": n_have}
    log(f"[vecctl] hk2 ready: {r}")
    return r


def remove_hk2(dst=HK2):
    """Delete the copy (only if it carries the marker). Hard links -> deleting them never touches the Steam files."""
    if not os.path.isdir(dst):
        return "no hk2"
    if not os.path.exists(os.path.join(dst, MARK)):
        raise RuntimeError(f"{dst} has no {MARK} - not deleting")
    shutil.rmtree(dst); return "removed " + dst


def write_cfg(mod_dir, port, no_save):
    with open(os.path.join(mod_dir, "HkGym.cfg"), "w") as fh:
        fh.write(f"# vecctl (vec2): instance-2 settings for HkGym\nport={int(port)}\nno_save={1 if no_save else 0}\n")


def install2(port=PORTS[1], no_save=True, master=MOD_OFF, dst=HK2):
    if not os.path.isdir(dst):
        raise FileNotFoundError(dst + " (run prepare_hk2 first)")
    live = os.path.join(mods_dir(dst), "HkGym")
    if os.path.isdir(live):
        shutil.rmtree(live)
    shutil.copytree(master, live)
    write_cfg(live, port, no_save)   # only hk2 ever gets a HkGym.cfg (instance 1's mod = no cfg = port 52525, saves as before)
    return f"installed {live} (port {port}, no_save {no_save})"


def uninstall2(dst=HK2):
    live = os.path.join(mods_dir(dst), "HkGym")
    if not os.path.isdir(live):
        return "hk2 mod not installed"
    for _ in range(20):
        try:
            shutil.rmtree(live); return "hk2 mod uninstalled"
        except PermissionError:
            time.sleep(0.5)
    raise RuntimeError("could not remove " + live)


# ---------------- processes ----------------
def _ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60).stdout


def hk2_pids(dst=HK2):
    if sys.platform != "win32":
        return []
    out = _ps(f"Get-Process hollow_knight -ErrorAction SilentlyContinue | Where-Object {{ $_.Path -like '{dst}\\*' }} | "
              "ForEach-Object { $_.Id }")
    return [int(x) for x in out.split() if x.strip().isdigit()]


def launch2(port=PORTS[1], width=640, height=360, dst=HK2, timeout=180, log=print):
    """Start instance 2 directly (exe in hk2, windowed) and wait until its mod listens on `port`."""
    if port_up(port):
        return "already up"
    if in_ssh():
        raise RuntimeError("refusing to launch the game from an SSH session (logs Steam off) - run the launcher "
                           "from the desktop session")
    exe = os.path.join(dst, EXE)
    if not os.path.isfile(exe):
        raise FileNotFoundError(exe + " (run prepare_hk2 first)")
    args = [exe, "-screen-fullscreen", "0", "-screen-width", str(width), "-screen-height", str(height),
            "-logFile", LOG2, "--hkgym-port", str(port)]
    env = dict(os.environ, HKGYM_PORT=str(port))
    subprocess.Popen(args, cwd=dst, env=env)
    log(f"[vecctl] started {' '.join(args)}")
    t0 = time.time()
    while time.time() - t0 < timeout:
        if port_up(port):
            return f"up after {time.time() - t0:.0f} s"
        time.sleep(2)
    raise TimeoutError(f"instance 2 did not open port {port} in {timeout} s (see {LOG2})")


def stop2(dst=HK2, timeout=20):
    """Kill only instance 2 (by exe path) and verify. Instance 1 keeps running."""
    pids = hk2_pids(dst)
    if not pids:
        return "hk2 not running"
    for p in pids:
        subprocess.run(f"taskkill /PID {p} /F /T", shell=True, capture_output=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not hk2_pids(dst):
            return f"hk2 stopped ({pids})"
        time.sleep(0.5)
    raise RuntimeError(f"hk2 still running after taskkill: {pids}")


def relaunch_fn(i):
    """crash hook for env i (train.py): bring the instance back up and reconnect."""
    from hkgym.client import HkClient, launch_game
    port = port_of(i)
    def relaunch():
        if i == 0:
            launch_game(port=port)
        else:
            launch2(port=port)
        return HkClient(port=port).connect(retries=30, delay=2)
    return relaunch


# ---------------- registry prefs guard ----------------
def prefs_snapshot():
    """read-only: every value under the game's PlayerPrefs key (resolution, fullscreen, ...)."""
    if sys.platform != "win32":
        return ""
    r = subprocess.run(["reg", "query", PREFS_KEY], capture_output=True, text=True)
    return "\n".join(l.strip() for l in r.stdout.splitlines() if l.strip() and not l.startswith("HKEY"))


def prefs_export(path):
    if sys.platform != "win32":
        return False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return subprocess.run(["reg", "export", PREFS_KEY, path, "/y"], capture_output=True).returncode == 0


def prefs_restore(path):
    if sys.platform != "win32" or not os.path.exists(path):
        return False
    return subprocess.run(["reg", "import", path], capture_output=True).returncode == 0


def prefs_check_and_restore(before, export_path, log=print):
    """after: compare with `before`; on any difference re-import the export."""
    after = prefs_snapshot()
    if after == before:
        log("[vecctl] game prefs unchanged"); return True
    log("[vecctl] game prefs CHANGED -> restoring from " + export_path + "\nBEFORE:\n" + before + "\nAFTER:\n" + after)
    ok = prefs_restore(export_path)
    again = prefs_snapshot() == before
    log(f"[vecctl] restore {'ok' if ok else 'FAILED'}; prefs now {'same as before' if again else 'STILL DIFFERENT - fix in the video menu'}")
    return again
