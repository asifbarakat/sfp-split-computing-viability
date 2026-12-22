#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p notes pi5_results_from_pi
mode=${1:-status}
ipaddr=${2:-}
export YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
py=${PI_PY:-python3}
exec > >(tee -a "notes/pi-$mode-$(date +%Y%m%d-%H%M%S).txt") 2>&1
trap 'echo "STOP at line $LINENO. Keep logs. See GUIDE.md."' ERR
cpu=/sys/devices/system/cpu
freq=$cpu/cpu0/cpufreq/scaling_max_freq
online(){ echo "$1" | sudo tee "$cpu/cpu2/online" "$cpu/cpu3/online" >/dev/null; }
clocks(){ echo "$1" | sudo tee "$freq" >/dev/null; }
stock(){
 [[ $(cat "$cpu/online") == 0-3 && $(cat "$freq") == 2400000 ]] || { echo "Expected stock 0-3, 2400000. Inspect CPU settings before continuing."; exit 1; }
}
route(){
 [[ -n $ipaddr ]]
 iface=$(ip -4 route get "$ipaddr" | awk 'NR==1{for(i=1;i<=NF;i++)if($i=="dev"){print $(i+1);exit}}')
 echo "Testing interface $iface"
 [[ -n $iface && $iface != lo ]]
 tc qdisc show dev "$iface"
 if tc qdisc show dev "$iface" | grep -Eq 'netem|htb|tbf'; then echo "Shaped route, stop and restore clean link"; exit 1; fi
}
pack(){
 tar czf pi-results.tmp pi5_results_from_pi notes
 gzip -t pi-results.tmp
 mv pi-results.tmp pi-results.tgz
 sync
 echo "Pi archive saved in $PWD/pi-results.tgz"
}
restore(){
 online 1 && clocks 2400000 && stock || echo "CHECK RESTORE. Run bash pi.sh restore"
}
case "$mode" in
 setup)
  sha256sum --quiet -c PI-SHA256SUMS
  stock
  command -v vcgencmd
  command -v tc
  vcgencmd get_throttled
  "$py" -u check.py pi-hw
  if [[ -n $ipaddr ]]; then route; fi
  echo "PI SETUP PASS"
  ;;
 tls)
  stock
  route
  "$py" -u b4_pi5_suite.py --mode tls-compare --server "$ipaddr" --sessions 4 --reps 30
  pack
  "$py" check.py tls
  ;;
 blackout)
  stock
  route
  [[ -d /sys/class/net/$iface/wireless ]] || { echo "Use Wi-Fi to reach Ubuntu"; exit 1; }
  sudo -v
  sudo modprobe sch_netem || echo "Module may be built-in. Actual drops must still verify."
  sudo -n true
  "$py" -u b4_pi5_suite.py --mode blackout --server "$ipaddr" --tag netem_blackout --iface "$iface" --blackout-s 3.0
  tc qdisc show dev "$iface"
  pack
  "$py" check.py blackout
  ;;
 stock|throttled)
  stock
  vcgencmd get_throttled
  count=100
  if [[ $mode == throttled ]]; then
   sudo -v
   trap restore EXIT
   trap 'exit 130' INT TERM HUP
   clocks 1500000
   online 0
   [[ $(cat "$cpu/online") == 0-1 && $(cat "$freq") == 1500000 ]]
   count=60
  fi
  cat "$cpu/online" "$freq"
  "$py" -u b4_pi5_suite.py --mode energy-patch --profile "$mode" --frames "$count"
  if [[ $mode == throttled ]]; then restore; stock; trap - EXIT INT TERM HUP; fi
  vcgencmd get_throttled
  pack
  "$py" check.py "$mode"
  ;;
 restore) sudo -v; restore; stock ;;
 status) pack; "$py" check.py pi ;;
 *) echo "setup | tls | blackout | stock | throttled | status | restore"; exit 1 ;;
esac

