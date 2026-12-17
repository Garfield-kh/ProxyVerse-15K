# a6_env.sh (add605, AD): shared variables, sourced by every script. Contains no keys.
PP=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/physai_pilot
G4=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22/g4/full
A=$PP/r_v37/add605_v41; CA=$PP/code/r_v37/add605_v41; OA=$G4/physai_add605_v41/out; F4=$G4/physai_fix555_v41
HS=${PV_HOST_TAG:-local}   # host tag used in log / state file names
export NUMPY_MADVISE_HUGEPAGE=0 PP G4 A CA OA HS
a6now() { date +%m-%d_%H:%M:%S; }
# config: $A/conf/<name> if present, else the default given by the caller. GPUs: $PV_GPUS or $A/conf/gpus (e.g. 0,1,2,3); none = no runs.
a6conf() { cat $A/conf/$1 2>&- || echo "$2"; }
a6gpus() { echo "${PV_GPUS:-$(cat $A/conf/gpus 2>&-)}"; }
