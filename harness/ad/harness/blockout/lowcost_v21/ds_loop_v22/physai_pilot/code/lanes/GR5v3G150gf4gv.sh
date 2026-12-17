#!/bin/bash
# [physai pilot copy (dataset dispatch for the new dataset): physai_* keys take the Waymo GR5v3 route; polygon = GR2 no-map fallback in ground_inputs/gr2]
# GR5v3G150gf4gv.sh (GROUNDVEH) = GR5v3G150gf4.sh exec GR5v3gf4gv.sh
# USERFIX gf4: -> GR5v3gf4.sh
# GR5v3G150.sh KEY IN OUT (GROUND-2): gold GR5v3 chain (old-surface far fallback ON, = G) with region buffer GR_ROI_BUF=150 (whole scene rebuilt:
# no rebuilt/old seam -> no seam EDGE_POKE), for keys where H floats high (sparse LiDAR) and G pokes at the ROI80 seam
export GR_ROI_BUF=${GR_ROI_BUF:-150}
unset GS_NOOLD
exec bash $(dirname $0)/GR5v3gf4gv.sh "$@"
