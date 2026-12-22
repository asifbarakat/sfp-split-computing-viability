import os, sys, platform, subprocess, zipfile, shutil
from pathlib import Path
if sys.platform!="linux" or platform.machine()!="x86_64" or os.geteuid()==0:
    raise SystemExit("Run with python3 as the normal Ubuntu Live user on the laptop.")
src=Path(sys.argv[0]).resolve()
backup=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else src.parent
work=Path.home()/"BplusKit"
if work.exists():
    raise SystemExit("Existing directory preserved. Use cd ~/BplusKit and follow GUIDE.md.")
if shutil.disk_usage(work.parent).free<3_300_000_000:
    raise SystemExit("Free at least 3.3 GB in the Ubuntu live home first.")
print("Extracting to",work,"| results destination",backup,flush=True)
with zipfile.ZipFile(src) as z:
    z.extractall(work)
print("For subsequent steps run cd ~/BplusKit",flush=True)
sys.exit(subprocess.call(["bash","ubuntu.sh","setup",str(backup)],cwd=work))

