# $CA/common/cg_ok.sh: start/wait always decided by actual CPU usage in cgroup, no longer load1. Usage: after sourcing this file
#   cg_used [seconds=10]          -> print average CPU cores used by this container's cgroup over this period (integer; usage_usec difference from /sys/fs/cgroup/cpu.stat, same definition as ctl3)
#   cg_ok LIM [seconds=10]        -> return 0 if average CPU cores < LIM
#   cg_wait LIM NAME [seconds=10] -> wait until cg_ok; every 15 minutes of continuous waiting, append to $CG_WAITLOG (default $A/log/WAITING.txt) a line "time host NAME waiting for cgroup<LIM, waited N min (now X cores)"
#   if cpu.stat cannot be read, cg_used prints 0 (= pass), so it never hangs forever.
CG_WAITLOG=${CG_WAITLOG:-${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/log/WAITING.txt}
# fix: the old form awk ... 2>&- exited with code 2 when stderr was closed, was cleared by || -> always returned 0. Now stderr is not closed and exit code is ignored; only whether a number was obtained matters.
cg_used() { local s=${1:-10} a b; a=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>&-); [ -z "$a" ] && { echo 0; return; }
  sleep $s; b=$(awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>&-); [ -z "$b" ] && { echo 0; return; }; echo $(( (b - a) / (s * 1000000) )); }
cg_ok() { local u; u=$(cg_used ${2:-10}); CG_LAST=$u; [ "$u" -lt "$1" ]; }
cg_wait() { local lim=$1 name=$2 s=${3:-10} t0=$(date +%s) nrep=0 m h
  h=${PV_HOST_TAG:-local}
  until cg_ok $lim $s; do m=$(( ($(date +%s) - t0) / 60 ))
    if [ $m -ge $(( (nrep + 1) * 15 )) ]; then nrep=$((nrep + 1)); echo "$(date '+%m-%d %H:%M') $h $name waiting for cgroup<$lim, waited ${m} min (now ${CG_LAST} cores)" >> $CG_WAITLOG; fi
    sleep $(( 5 + RANDOM % 10 )); done; }
# pv_cores / pv_cap N: cores available here (PV_CORES, else cgroup quota, else nproc) and a cap N tuned for a
# reference core budget (the divisor 112 below) scaled to them (at least 1); used for the DDCG_LIMIT default of the tail gates.
pv_cores() { local c=${PV_CORES:-}; [ -n "$c" ] || c=$(awk '$1!="max"{print int($1/$2)}' /sys/fs/cgroup/cpu.max 2>&-)
  case "$c" in ""|*[!0-9]*|0) c=$(nproc);; esac; echo $c; }
pv_cap() { local v=$(( $1 * $(pv_cores) / 112 )); [ $v -ge 1 ] || v=1; echo $v; }
