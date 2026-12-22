#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TORCH_HOME="$PWD/cache" YOLO_OFFLINE=true HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
mkdir -p pi5_results notes
mode=${1:-status}
py="$PWD/python/bin/python3.12"
stamp=$(date +%Y%m%d-%H%M%S)
exec > >(tee -a "notes/$mode-$stamp.txt") 2>&1
trap 'echo "STOP at line $LINENO. Keep this console. See GUIDE.md, then rerun the failed step."' ERR
dest(){
 [[ -f .backup ]] || { echo "Run bash ubuntu.sh setup /media/... first"; exit 1; }
 SFP_BACKUP=$(cat .backup)
 [[ -d "$SFP_BACKUP" && -w "$SFP_BACKUP" ]] || { echo "Reconnect backup volume"; exit 1; }
 export SFP_BACKUP
}
save(){
 dest
 tar czf "$SFP_BACKUP/ubuntu-$stamp.tgz.tmp" pi5_results notes
 gzip -t "$SFP_BACKUP/ubuntu-$stamp.tgz.tmp"
 mv "$SFP_BACKUP/ubuntu-$stamp.tgz.tmp" "$SFP_BACKUP/ubuntu-$stamp.tgz"
 sync
 echo "BACKED UP to $SFP_BACKUP/ubuntu-$stamp.tgz"
}
rapl(){
 local d=/sys/class/powercap/intel-rapl:0
 if [[ ! -e $d/energy_uj ]]; then sudo modprobe intel_rapl_msr; fi
 [[ -e $d/energy_uj ]] || { echo "Missing Intel package RAPL. See GUIDE.md"; exit 1; }
 sudo -v
 for p in "$d"/energy_uj "$d"/intel-rapl:0:*/energy_uj; do
  if [[ -e "$p" && ! -r "$p" ]]; then
   sudo chgrp "$(id -gn)" "$p"
   sudo chmod g+r "$p"
  fi
 done
 "$py" check.py hw
}
case "$mode" in
 setup)
  base=$(realpath "${2:?provide a writable persistent backup folder}")
  [[ -w $base && -d $base ]]
  src=$(findmnt -T "$base" -n -o FSTYPE)
  case "$src" in overlay|tmpfs|squashfs|ramfs) echo "Not persistent. Pick a writable external drive."; exit 1;; esac
  if [[ ! -f .backup ]]; then
   mkdir "$base/Bplus-$stamp"
   echo "$base/Bplus-$stamp" > .backup
  fi
  dest
  echo "Checking archive contents and free space"
  sha256sum --quiet -c SHA256SUMS
  df -h . "$SFP_BACKUP"
  [[ $(df -Pk . | awk 'END{print $4}') -gt 2300000 || -e $py ]] || { echo "Need 2.3 GB free"; exit 1; }
  command -v openssl
  if [[ ! -e .installed ]]; then
   tar xzf python312.tar.gz
   wheel=(wheels/pip-*.whl)
   PYTHONPATH="$PWD/${wheel[0]}" "$py" -m pip install --disable-pip-version-check --no-index --no-cache-dir --find-links wheels --no-compile pip setuptools torch torchvision effdet ultralytics scipy zstandard psutil omegaconf==2.3.0 polars==1.34.0
   "$py" -m pip check
   touch .installed
  fi
  "$py" -m pip list --disable-pip-version-check > notes/packages.txt
  rapl
  echo "Functional warmup only. Ignore timing labels until single."
  "$py" -u check.py models
  "$py" -u check.py pool
  touch .ready
  save
  echo "SETUP PASS. Check AC, close background apps, then bash ubuntu.sh single"
  ;;
 rebind)
  base=$(realpath "${2:?provide a writable persistent backup folder}")
  case $(findmnt -T "$base" -n -o FSTYPE) in overlay|tmpfs|squashfs|ramfs) exit 1;; esac
  mkdir "$base/Bplus-$stamp"
  echo "$base/Bplus-$stamp" > .backup
  save ;;
 single|fine)
  dest
  [[ -f .ready ]] || { echo "Complete setup first"; exit 1; }
  rapl
  if [[ $mode == single ]]; then
   "$py" -u b5_server_ubuntu_suite.py --mode single
  else
   "$py" check.py ref
   "$py" -u b5_server_ubuntu_suite.py --mode multicam-fine --duration 30
  fi
  save
  "$py" check.py "$mode"
  echo "$mode finished. See GUIDE.md for next step."
  ;;
 listen)
  hostname -I
  echo "Allow at least 35s for listener pre-soak"
  "$py" -u b5_server_ubuntu_suite.py --mode hil-dual
  ;;
 save) save ;;
 status)
  "$py" check.py single || echo "Single incomplete or flagged"
  "$py" check.py fine || echo "Fine incomplete or flagged"
  if [[ -d pi5_results_from_pi ]]; then "$py" check.py pi; fi
  ;;
 collect)
  dest
  [[ -f pi-results.tgz ]]
  gzip -t pi-results.tgz
  python3 -c "import tarfile; t=tarfile.open('pi-results.tgz'); names=[m for m in t if m.isfile() and m.name.startswith('pi5_results_from_pi/b4_pi5_') and m.name.endswith('.json') and m.name.count('/')==1]; assert len(names)==4, 'Expected four Pi JSONs'; t.extractall(members=names,filter='data')"
  cp pi-results.tgz "$SFP_BACKUP/pi-$stamp.tgz"
  cmp pi-results.tgz "$SFP_BACKUP/pi-$stamp.tgz"
  save
  "$py" check.py pi
  "$py" check.py single
  "$py" check.py fine
  echo "ALL SIX OUTPUTS CHECKED AND BACKED UP"
  ;;
 *) echo "setup | single | fine | listen | status | save | collect"; exit 1;;
esac

