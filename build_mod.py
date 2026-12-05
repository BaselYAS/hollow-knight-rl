"""Build mod/HkGym with dotnet and copy it to the DISABLED master folder (not into the game)."""
import subprocess, os, shutil, sys
from hkgym.paths import GAME_DIR, MOD_MASTER
here=os.path.dirname(os.path.abspath(__file__)); proj=os.path.join(here,"mod","HkGym","HkGym.csproj")
r=subprocess.run(["dotnet","build",proj,"-p:GameDir="+GAME_DIR,"-c","Release","-nologo","-v","q","-clp:NoSummary"],capture_output=True,text=True)
out=(r.stdout+r.stderr)
errs=[l for l in out.splitlines() if "error" in l]
print("\n".join(errs[:40]) if errs else out[-1500:]); print("rc",r.returncode)
if r.returncode: sys.exit(1)
dll=os.path.join(here,"mod","HkGym","bin","Release","net472","HkGym.dll")
dst=MOD_MASTER; os.makedirs(dst,exist_ok=True)  # master copy; train.py installs/uninstalls
shutil.copy2(dll,dst); print("installed",dst,os.path.getsize(dll))
