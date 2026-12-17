#!/bin/bash
# GR5_ad_filter_noad.sh K IN O (ad_chk_ds disabled after a GPU/CPU cost evaluation) = the "not computed" version of harness_gold_v3/ds/lanes/GR5_ad_filter.sh.
# The original runs ad_chk_ds.py (fc_eval.ad_check, CPU only) on IN and every candidate; results are only recorded (RECORD ONLY, variants.txt unchanged, pick unaffected).
# This version does not run ad_chk_ds; it writes placeholder records with the same name and fields (n_fail=null, passf={}, rest null); ad_record.txt / variants_preAD.txt are written as before, same format.
K=$1; IN=$2; O=$3
mkdir -p $O/chk; cp -a $O/variants.txt $O/logs/variants_preAD.txt
SHELL_REC='{"n_fail": null, "passf": {}, "road_iou": null, "sidewalk_iou": null, "cw_cov": null, "line_cov": null, "gnd_p50": null, "gnd_p90": null, "vol_bad": null}'
echo "$SHELL_REC" > $O/chk/base.ad.json; : > $O/logs/base.ad.err
for v in $(cat $O/variants.txt); do echo "$SHELL_REC" > $O/chk/$v.ad.json; : > $O/logs/$v.ad.err; done
for v in $(cat $O/logs/variants_preAD.txt); do echo "$v ad_fail base=None variant=None" >> $O/logs/ad_record.txt; done
