P=${V2B_PROJ}; C=$P/code/blockout_gold/indoor_v30; D=$P/data/indoor_v30/route_tpl/gold_help; G=$P/data/indoor_v30/gold; T=$P/data/indoor_v30/dsh_in; DI=$C/dsh_in; X=$DI/ds3; R3=$T/ds3; PY=${V2B_CONDA}/envs/main/bin/python
export PYTHONNOUSERSITE=1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4
seqdir(){ dirname $(grep -lE "^$1 " $D/_full/*/target.txt | head -1); }
