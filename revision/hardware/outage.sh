#!/usr/bin/env bash
set -euo pipefail
dev=$1
[[ $dev =~ ^[a-zA-Z0-9_.-]+$ && $2 == 3.0 && $EUID == 0 ]]
tc qdisc show dev "$dev" | grep -Eq '^qdisc (mq|fq_codel|pfifo_fast|noqueue) 0: root '
cleanup(){
 if tc qdisc show dev "$dev" | grep -q 'netem 7b1:'; then tc qdisc del dev "$dev" root; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
tc qdisc replace dev "$dev" root handle 7b1: netem loss 100%
start=$(cut -d' ' -f1 /proc/uptime)
sleep 3
stats=$(tc -s qdisc show dev "$dev")
cleanup
end=$(cut -d' ' -f1 /proc/uptime)
if tc qdisc show dev "$dev" | grep -q 'netem 7b1:'; then exit 1; fi
drops=$(printf '%s\n' "$stats" | awk '/netem 7b1:/{n=1} n && /dropped /{sub(/.*dropped /,""); sub(/,.*/,""); print;exit}')
[[ $drops =~ ^[0-9]+$ && $drops -gt 0 ]] || { echo "No kernel drop evidence" >&2; exit 1; }
awk -v s="$start" -v e="$end" -v n="$drops" 'BEGIN{print e-s,n}'

