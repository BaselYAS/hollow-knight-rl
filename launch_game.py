"""Back up saves, ensure dedicated slot 2 exists (copy of slot 3), launch Hollow Knight via Steam (run it from the desktop session, not over SSH)."""
import os, shutil, time, socket, sys
from hkgym.paths import GAME_DIR as G, SAVE_BACKUP as B
S=os.path.expandvars(r"%USERPROFILE%\AppData\LocalLow\Team Cherry\Hollow Knight")
if not os.path.exists(B): shutil.copytree(S,B); print("saves backed up to",B)
dst=os.path.join(S,"user2.dat")
if not os.path.exists(dst):
    src=next(os.path.join(S,f) for f in ["user3.dat","user4.dat","user1.dat"] if os.path.exists(os.path.join(S,f)))
    shutil.copy2(src,dst); print("created dedicated slot 2 from",src)
def up():
    try: socket.create_connection(("127.0.0.1",52525),1).close(); return True
    except OSError: return False
if not up():
    if os.path.isfile(os.path.join(G,"steam_appid.txt")):   # start the exe directly (works without the Steam client logged on)
        import subprocess; subprocess.Popen([os.path.join(G,"hollow_knight.exe")], cwd=G); print("launched directly")
    else:
        os.startfile("steam://rungameid/367520"); print("launched")
t0=time.time()
while not up() and time.time()-t0<180: time.sleep(1)
print("mod server up" if up() else "TIMEOUT: mod server not up", round(time.time()-t0,1),"s", flush=True)
