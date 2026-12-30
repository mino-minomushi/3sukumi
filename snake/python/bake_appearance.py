"""Bake rest-pose Cycles vertex albedo and roughness into snake/data/appearance.npz.

Runs in two phases so SciPy stays out of Blender's bundled Python:
1. Build rest/check poses with model.py, transfer inner iris pigment onto the outer
   spectacle dome, and filter zero-area polar-cap triangles using symplect3d's exact
   collinearity threshold.
2. Invoke headless Blender Cycles (CPU, 1 sample DIFFUSE color + ROUGHNESS vertex bake)
   when invoked with --blender-worker.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_OUT = HERE.parent / "data" / "appearance.npz"


def _blender_worker(rest_npz: Path, baked_npz: Path) -> None:
    import bpy
    sys.path.insert(0, str(HERE))
    import shading as sh

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"

    d = np.load(str(rest_npz))
    f, v = d["f"], d["v"]
    count = len(v)

    me = bpy.data.meshes.new("snake")
    me.vertices.add(count)
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.polygons.add(len(f))
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i4"))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))

    mats, slots = sh.materials()
    for mat in mats:
        me.materials.append(mat)
    part_arr = d["part"]
    part = part_arr[f[:, 0]].astype(int)
    indices = np.array([slots.get(i, -1) for i in range(part.max() + 1)], "i4")[part]
    me.polygons.foreach_set("material_index", indices)
    me.update(calc_edges=True)

    for key in d.files:
        if key in ("v", "f"):
            continue
        a = d[key]
        name = {"uv": "uvf", "aux": "auxf"}.get(key, key)
        if a.ndim == 1:
            att = me.attributes.new(name, "FLOAT", "POINT")
            att.data.foreach_set("value", a.ravel())
        else:
            if a.shape[1] == 2:
                a = np.column_stack((a, np.zeros(count, "f4")))
            att = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
            att.data.foreach_set("vector", a.ravel())

    obj = bpy.data.objects.new("snake", me)
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    scene.render.bake.target = "VERTEX_COLORS"
    scene.cycles.samples = 1

    col_attr = me.color_attributes.new(name="baked_albedo", type="FLOAT_COLOR", domain="POINT")
    me.color_attributes.active_color = col_attr
    scene.cycles.bake_type = "DIFFUSE"
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE")
    cbuf = np.zeros(count * 4, dtype="f4")
    col_attr.data.foreach_get("color", cbuf)
    albedo = np.clip(cbuf.reshape(count, 4)[:, :3], 0.0, 1.0)

    r_attr = me.color_attributes.new(name="baked_rough", type="FLOAT_COLOR", domain="POINT")
    me.color_attributes.active_color = r_attr
    scene.cycles.bake_type = "ROUGHNESS"
    bpy.ops.object.bake(type="ROUGHNESS")
    rbuf = np.zeros(count * 4, dtype="f4")
    r_attr.data.foreach_get("color", rbuf)
    roughness = np.clip(rbuf.reshape(count, 4)[:, 0], 0.02, 1.0)

    np.savez(str(baked_npz), albedo=albedo, roughness=roughness)


def _valid_triangles_mask(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Match symplect3d::mesh::face_normal collinearity guard with a safety margin."""
    a = v[f[:, 0]].astype(np.float64)
    b = v[f[:, 1]].astype(np.float64)
    c = v[f[:, 2]].astype(np.float64)
    ab = b - a
    ac = c - a
    bc = c - b
    cross = np.cross(ab, ac)
    area2 = np.einsum("ij,ij->i", cross, cross)
    sides = np.sort(
        np.stack(
            [
                np.einsum("ij,ij->i", ab, ab),
                np.einsum("ij,ij->i", ac, ac),
                np.einsum("ij,ij->i", bc, bc),
            ],
            axis=1,
        ),
        axis=1,
    )
    return (sides[:, 0] > 0.0) & (area2 > 1e-11 * sides[:, 0] * sides[:, 1])


def main() -> None:
    if "--blender-worker" in sys.argv:
        wi = sys.argv.index("--blender-worker")
        _blender_worker(Path(sys.argv[wi + 1]), Path(sys.argv[wi + 2]))
        return

    from scipy.spatial import cKDTree
    sys.path.insert(0, str(HERE))
    import model as sm

    pose0 = sm.build(0.0, coil=0.0, rise=0.0)
    blender_bin = os.environ.get("BLENDER_BIN")
    if not blender_bin:
        win_blender = Path("/mnt/c/tools/blender/blender.exe")
        blender_bin = str(win_blender) if win_blender.exists() else (shutil.which("blender") or "blender")

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        td_path = Path(td)
        rest_npz = td_path / "rest.npz"
        baked_npz = td_path / "baked.npz"
        data = dict(
            v=pose0["v"],
            f=pose0["f"],
            uv=pose0["uv"],
            part=pose0["part"],
            elem=pose0["elem"],
            tone=pose0["tone"],
            rp=pose0["rest"],
            **pose0["shading"],
        )
        np.savez(
            rest_npz,
            **{k: np.asarray(val, dtype="i4" if k == "f" else "f4") for k, val in data.items()},
        )

        def to_host_path(p: Path) -> str:
            if blender_bin.endswith(".exe"):
                return subprocess.check_output(["wslpath", "-w", str(p.resolve())], text=True).strip()
            return str(p.resolve())

        subprocess.run(
            [
                blender_bin,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                to_host_path(Path(__file__)),
                "--",
                "--blender-worker",
                to_host_path(rest_npz),
                to_host_path(baked_npz),
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        baked = np.load(baked_npz)
        albedo = baked["albedo"].copy()
        roughness = baked["roughness"].copy()

    part = pose0["part"].astype(np.uint8)
    spec = pose0["shading"]["spectacle"]
    rp = pose0["rest"]

    # Transfer inner eyeball (spectacle == 0) brass iris + pupil onto the smooth outer
    # spectacle cornea dome (spectacle == 1) and drop the hidden inner eyeball triangles.
    inner_eye = (part == sm.EYE) & (spec < 0.5)
    outer_eye = (part == sm.EYE) & (spec >= 0.5)
    tree = cKDTree(rp[inner_eye])
    _, idx = tree.query(rp[outer_eye], k=1)
    inner_indices = np.flatnonzero(inner_eye)
    albedo[outer_eye] = albedo[inner_indices[idx]]
    roughness[outer_eye] = 0.075

    f_all = pose0["f"]
    keep_tri = ~(inner_eye[f_all[:, 0]] | inner_eye[f_all[:, 1]] | inner_eye[f_all[:, 2]])

    # Verify non-degeneracy across representative poses (straight, crawl, coiled, tongue retracted/extended)
    check_poses = [
        pose0,
        sm.build(0.0, coil=0.0, rise=0.0, tongue=(0.0, 0.0)),
        sm.build(0.35, coil=0.0, rise=0.03, look=(-20.0, -5.0), tongue=(1.0, 0.5)),
        sm.build(0.70, coil=0.45, rise=0.05, look=(18.0, 4.0)),
    ]
    for cp in check_poses:
        keep_tri &= _valid_triangles_mask(cp["v"], f_all)

    f_kept = f_all[keep_tri]
    used_verts = np.unique(f_kept)
    remap = np.full(len(pose0["v"]), -1, dtype=np.int32)
    remap[used_verts] = np.arange(len(used_verts), dtype=np.int32)
    f_clean = remap[f_kept].astype(np.uint32)

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DATA_OUT,
        vertex_map=used_verts.astype(np.uint32),
        triangles=f_clean,
        albedo=albedo[used_verts].astype(np.float16),
        roughness=roughness[used_verts].astype(np.float16),
        part=part[used_verts],
    )
    eye_alb = albedo[used_verts][part[used_verts] == sm.EYE]
    print(
        f"Saved {DATA_OUT} ({DATA_OUT.stat().st_size / 1024:.1f} KiB): "
        f"verts {len(pose0['v'])} -> {len(used_verts)}, tris {len(f_all)} -> {len(f_clean)} | "
        f"eye albedo min={eye_alb.min(0).round(4)} max={eye_alb.max(0).round(4)}"
    )


if __name__ == "__main__":
    main()
