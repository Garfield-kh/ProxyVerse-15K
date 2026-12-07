"""Per-pixel depth + object id of a gt_blockout scene, rendered with render_scene.py's own geometry.

The scene is built by importing render_scene.py (unchanged) and calling its builders exactly like its
main() does (same templates, poses.json merge, indoor min_size cut, camera keyframes); every Blender
object created for scene object i gets pass_index i+1 (template parts, window bands and posed-mannequin
bones included). Cycles renders 1 sample with Position + IndexOB passes; per frame we write
<out>/####.npz with  depth (float32, camera z in m, 0 = nothing hit)  and  idx (int32, 0 = nothing,
else 1 + index into scene["objects"]).

--mode L0 renders every non-surface object as its plain GT box (template_of -> "box", no poses).

Usage (env blender, LD_LIBRARY_PATH=$E/lib):
  python render_passes.py --scene .../scene.json --out DIR --scale 0.25 --frames 0,5,10 [--mode L1|L0] [--gpu]
"""
import argparse, json, os, sys
import numpy as np
import bpy
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_scene as RS  # noqa: E402


def read_exr(path, nch):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1, :, :nch]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--frames", required=True, help="comma separated frame indices")
    ap.add_argument("--mode", default="L1", choices=["L1", "L0"])
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min_size", type=float, default=0.12)
    a = ap.parse_args(argv)
    sc = json.load(open(a.scene))
    if a.mode == "L1":
        pj = os.path.join(os.path.dirname(os.path.abspath(a.scene)), "poses.json")
        if os.path.exists(pj):
            P = json.load(open(pj))["objects"]
            for o in sc["objects"]:
                if str(o["id"]) in P and P[str(o["id"])]:
                    o["poses"] = P[str(o["id"])]
    else:
        RS.template_of = lambda o, outdoor: "box"
        RS.USE_PARTS = False
    s = RS.setup(sc, a.scale, a.threads, 1, 0 if a.gpu else None)
    s.cycles.use_denoising = False
    s.cycles.max_bounces = 0
    s.cycles.filter_width = 0.01
    s.cycles.use_adaptive_sampling = False
    n = len(sc["frames"])
    for i, o in enumerate(sc["objects"]):
        before = set(bpy.data.objects)
        if "poly" in o:
            RS.add_surface(o)
        elif not sc.get("outdoor") and o["kind"] != "stuff" and max(o["boxes"][0]["size"]) < a.min_size:
            continue
        else:
            RS.add_object(o, n, bool(sc.get("outdoor")))
        for ob in set(bpy.data.objects) - before:
            ob.pass_index = i + 1
    RS.add_camera(s, sc)
    for fc in s.camera.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "CONSTANT"
    vl = s.view_layers[0]
    vl.use_pass_position = True
    vl.use_pass_object_index = True
    s.use_nodes = True
    nt = s.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    rl = nt.nodes.new("CompositorNodeRLayers")
    tmp = os.path.join(a.out, f"_tmp_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = tmp
    fo.format.file_format = "OPEN_EXR"; fo.format.color_depth = "32"; fo.format.exr_codec = "ZIP"
    fo.file_slots.clear()
    for name in ("Position", "IndexOB"):
        fo.file_slots.new(name)
        nt.links.new(rl.outputs[name], fo.inputs[name])
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    s.render.filepath = os.path.join(tmp, "img")
    for f in [int(x) for x in a.frames.split(",") if x != ""]:
        s.frame_set(f)
        bpy.ops.render.render(write_still=False)
        pos = read_exr(os.path.join(tmp, f"Position{f:04d}.exr"), 3)
        idx = read_exr(os.path.join(tmp, f"IndexOB{f:04d}.exr"), 1)[..., 0]
        idx = np.rint(idx).astype(np.int32)
        w2c = np.linalg.inv(np.array(sc["frames"][f]["c2w"]))
        z = pos @ w2c[2, :3] + w2c[2, 3]
        z = np.where(idx > 0, z, 0).astype(np.float32)
        np.savez_compressed(os.path.join(a.out, f"{f:04d}.npz"), depth=z, idx=idx)
        for nm in ("Position", "IndexOB"):
            os.remove(os.path.join(tmp, f"{nm}{f:04d}.exr"))
    os.rmdir(tmp) if not os.listdir(tmp) else None
    print("passes done", a.frames)


if __name__ == "__main__":
    main()
