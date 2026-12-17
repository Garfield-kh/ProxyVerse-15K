"""astra_lib - reusable functions distilled from the expert's gold-standard driving-scene blockout scripts (v2b ds_loop r5).

Put the astra_lib/ folder in the scene work dir (or on sys.path) and `import astra_lib as AL`.
Modules: common (scene I/O, cameras, object builders), poly2d (polygons / rasters, no shapely), ground (outlines,
robust height fields, shared-vertex triangulation, curbs, Surface), paint (markings, zebras, re-seat), building
(facades, heights, audit), farbld (photo-ray facades beyond LiDAR), tree (trunk + crown, palms, shrubs), pole (poles,
signs, lamp arms), signals (traffic-light heads, mast arms), misc (fences, shelters, re-grounding, fragments, validate).
Dependencies: numpy, scipy, cv2 (shapely optional, unused by default).  See LIB_API.md for the call sequence.
"""
from . import common, poly2d, ground, paint, building, farbld, tree, pole, signals, misc  # noqa: F401
from .common import Scene  # noqa: F401

__version__ = "0.1-r5"
