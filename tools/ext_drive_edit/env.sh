# Settings of the ext_drive_edit tool. Every script under pipeline/ sources this file.
# Set the variables in your shell (or edit the defaults here) before running; nothing in the tool depends on a particular machine.
TOOL=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${PROXYVERSE_ROOT:=$(cd "$TOOL/../.." && pwd)}"      # root of the code repository (holds v2p/ p2v/ tools/)
: "${PY_V2P:=python}"                                  # python of the v2p environment (v2p/requirements.txt); also runs prep / edits / checks
: "${PY_RENDER:=python}"                               # python with torch + CUDA for the scene renderer
: "${PY_P2V:=$PY_RENDER}"                              # python of the p2v environment (p2v/requirements.txt)
: "${FFMPEG:=ffmpeg}"                                  # ffmpeg with libx264
: "${FFPROBE:=${FFMPEG%ffmpeg}ffprobe}"
# weights (unpack the weight archives first, see docs/WEIGHTS.md)
: "${V2P_CKPT_DIR:=}"                                  # .../v2p_mixed_jmix27_r65f_step012000 (head_ traj_ ghead_ joint_step012000.pt)
: "${V2P_STEP:=012000}"
: "${PI3_ROOT:=}"                                      # .../Pi3_code
: "${PI3X_CKPT:=}"                                     # .../Pi3X/model.safetensors
: "${P2V_CKPT:=}"                                      # .../p2v_multidomain_m4_step020000/step020000.pt
: "${P2V_BASE:=}"                                      # .../Wan2.2-TI2V-5B-Diffusers
export PROXYVERSE_ROOT PY_V2P PY_RENDER PY_P2V FFMPEG FFPROBE V2P_CKPT_DIR V2P_STEP PI3_ROOT PI3X_CKPT P2V_CKPT P2V_BASE
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8 NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# "taskset -c <cores> nice -n 10" when a core list is given, else "nice -n 10"
pin() { if [ -n "${1:-}" ]; then echo "taskset -c $1 nice -n 10"; else echo "nice -n 10"; fi; }
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "set $v (see tools/ext_drive_edit/env.sh)" >&2; exit 2; }; done; }
