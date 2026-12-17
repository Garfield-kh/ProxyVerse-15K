#!/bin/bash
# one_key.sh RUN KEY SCENE OUTDIR : physai preshow QA, raw detector outputs -> OUTDIR/<tool>.{json,log}
# Source: copied from g4/g23/autochk/one_key.sh (DS pre-showcase self-check); only output paths changed + registry detector list extended + new tools. No detector code changed.
L=$1; K=$2; S=$3; O=$4
D=${V2B_PROJ}/blockout/lowcost_v21/ds_loop_v22; H=$D/harness_gold_v3; W=$D/g4/g23/autochk
GPY=${PV_PY_GEOMCHK:-python}; OPY=${PV_PY_MAIN:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= RE3_THREADS=2
Q=$(cd $(dirname $0) && pwd); LK=$O/_link/$K/final; mkdir -p $O $LK
ln -sfn "$S" $LK/scene.json; P=$LK/scene.json      # grandparent dir = KEY (check_all / f16 key rule)
fresh() { [ -s "$1" ] && [ "$1" -nt "$S" ]; }
T=${ACT:-1200}
ONLY=${PQ_ONLY:-all}; want() { [ "$ONLY" = all ] || [[ ",$ONLY," == *",$1,"* ]]; }
want veh   && { fresh $O/veh.json   || timeout $T nice -n 5 $GPY $H/ds/veh/veh_chk2.py $L $K $P > $O/veh.json 2> $O/veh.log 0<&-; }
want reg   && { fresh $O/reg.json   || timeout $T nice -n 5 $OPY $H/gate/registry_eval3/probe.py --scene $P --out $O/reg.json --key $K --ref none --nosky \
     --det road_intrusion,block_ahead,tilt_slab,slab_float,w2_float_slab,w7_thin,bld_float,float_parts,w6_patch,thin_bld,comb_fins,stripes,stair_far,wall_as_bld,win_protrude,tree_bld,lampconn,lamp_float,light_assembly,veg_blob,old_vehicle,ground_holes,ground_gap,ground_cc,gfrag,ground_broken,plate_stack,w3_vlt,lamp_mast,edge_poke,curb_gap,traj_support > $O/reg.log 2>&1 0<&-; }
want sky   && { fresh $O/sky.json   || timeout $T nice -n 5 $OPY $H/gate/registry_eval3/probe.py --scene $P --out $O/sky.json --key $K --ref none --det sky_below_horizon > $O/sky.log 2>&1 0<&-; }
want ca    && { fresh $O/ca/$L/$K.json || CHECK_F16=0 timeout $T nice -n 5 $GPY ${V2B_PROJ}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks/check_all.py \
     $P --out $O/ca --tag $L --jobs 1 --no_v3d > $O/ca.log 2>&1 0<&-; }
want crown && { fresh $O/crown.json || timeout $T nice -n 5 $GPY $D/g4/treecrown/ev_crown.py $L $K $P > $O/crown.json 2> $O/crown.log 0<&-; }
want d12b  && { fresh $O/d12b.json  || timeout $T nice -n 5 $GPY $D/g4/treecrown/d12b.py $L $K $P > $O/d12b.json 2> $O/d12b.log 0<&-; }
want sign  && { fresh $O/sign.json  || timeout $T nice -n 5 $GPY $H/ds/signsup/m_sign_support_ds.py --in $P --key $K > $O/sign.json 2> $O/sign.log 0<&-; }
want rb    && { fresh $O/rb.json    || timeout $T nice -n 5 $GPY $D/g4/bldrb/det_rb.py $P $P > $O/rb.json 2> $O/rb.log 0<&-; }
want regsv && { fresh $O/regsv.json || timeout $T nice -n 5 $OPY $H/gate/registry_eval3/probe.py --scene $P --out $O/regsv.json --key $K --ref none --nosky --det sv_bld_gtveh,sv_vehgeom > $O/regsv.log 2>&1 0<&-; }
want w3x   && { fresh $O/w3x.json   || timeout $T nice -n 5 $GPY $Q/w3x.py $K $P > $O/w3x.json 2> $O/w3x.log 0<&-; }
want lamp  && { fresh $O/lamp.json  || timeout $T nice -n 5 $OPY $Q/lamp_x.py $K $P > $O/lamp.json 2> $O/lamp.log 0<&-; }
want fc    && { fresh $O/fc.json    || timeout $T nice -n 5 $GPY $D/g4/full/qa_fr/float_count_v1.py $K $P > $O/fc.json 2> $O/fc.log 0<&-; }
want quick && { fresh $O/quick.json || (cd $H/gate/C7 && timeout $T nice -n 5 $GPY $Q/quick_x.py $K $P $P > $O/quick.json 2> $O/quick.log 0<&-); }
echo "$L $K done $(date +%H:%M:%S)" >> $O/_done.txt
