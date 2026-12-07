"""Rendering wrapper: GT mesh and blockout both use the same rasterizer (code/common/scripts/gpu_render.py, via blk_v02/v02_render.py),
ensuring consistent depth / instance ID / gray-model shading conventions. GT mesh is fed directly into Raster as triangle slab."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os, sys
import numpy as np

P = (V2B_PROJ)
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02")
sys.path.insert(0, f"{P}/code/common/scripts")
import torch  # noqa: E402
import gpu_render as GR  # noqa: E402
import v02_render as VR  # noqa: E402
import v02_lib as L  # noqa: E402


def cams_of(clip):
    return dict(width=clip["width"], height=clip["height"], frames=[dict(K=f["K"], c2w=f["c2w"]) for f in clip["frames"]],
                outdoor=False)


def _stub(cams, n_obj):
    return dict(width=cams["width"], height=cams["height"], frames=cams["frames"], outdoor=False,
                objects=[dict(id=i, category="x", kind="static") for i in range(n_obj)])


class GTRenderer:
    """GT mesh (one triangle set per instance) -> per-frame depth / idx (1 + instance index) / gray-model rgb."""

    def __init__(self, meshes, colors=None, device=None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.raster = GR.Raster(dev); self.n = len(meshes)
        slabs = [(np.asarray(V, float), np.asarray(F, np.int64), i, (colors[i] if colors else (0.8, 0.8, 0.8)))
                 for i, (V, F) in enumerate(meshes)]
        self.tri, self.oid, self.col = self.raster.scene_tris({}, slabs)

    def frame(self, cams, f, scale=1.0, shade=False):
        return GR._render_frame(self.raster, _stub(cams, self.n), f, self.tri, self.oid, self.col, scale, shade)


class BlockoutRenderer:
    def __init__(self, sc, device=None):
        self.R = VR.Renderer(device); self.sc = sc; self.comp = L.Compiled(sc)

    def frames(self, cams, frames, scale=1.0, shade=False):
        return self.R.passes(self.sc, cams, frames, scale, shade=shade, comp=self.comp)


def edges_from_idx_depth(idx, depth, rel=0.04):
    """Silhouette edges: instance ID changes or depth jumps (relative 4%)."""
    e = np.zeros(idx.shape, bool)
    for a in (0, 1):
        di = np.diff(idx, axis=a) != 0
        dd = np.abs(np.diff(depth, axis=a)) > rel * np.maximum(np.minimum(depth[:-1] if a == 0 else depth[:, :-1],
                                                                          depth[1:] if a == 0 else depth[:, 1:]), 1e-3)
        m = di | dd
        if a == 0:
            e[:-1] |= m; e[1:] |= m
        else:
            e[:, :-1] |= m; e[:, 1:] |= m
    return e
