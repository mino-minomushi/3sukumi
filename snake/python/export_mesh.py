"""Export the 360-frame Japanese rat snake triangle mesh sequence (`3sukumi-mesh-v1`).

Requires only Python 3 + NumPy + SciPy (no Blender needed; reads pre-baked Cycles
vertex albedo & roughness from `snake/data/appearance.npz`).

Binary specification (`3sukumi-mesh-v1`, little-endian, right-handed Y-up, SI metres):
- `topology.bin`:
    magic          : 8 bytes  = b"3SKMTOP1"
    vertex_count   : u32
    triangle_count : u32
    flags          : u32      (bit 0 = includes `part_id: [u8; V]` padded to 4 bytes)
    triangles      : [[u32; 3]; T]
    albedo_rgb     : [[f32; 3]; V]  (linear sRGB, 0..1, unlit albedo)
    roughness      : [f32; V]       (0..1)
    part_id        : [u8; V] + 0..3 zero pad bytes (present when flags & 1 != 0)
- `frames/{0000..0359}.bin`:
    magic          : 8 bytes  = b"3SKMFRM1"
    frame_index    : u32
    vertex_count   : u32
    flags          : u32      (bit 0 = includes `normals: [[f32; 3]; V]`)
    positions_m    : [[f32; 3]; V]  (right-handed Y-up, metres, ground y = 0)
    normals        : [[f32; 3]; V]  (unit shading normals in right-handed Y-up)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shot

APPEARANCE_PATH = HERE.parent / "data" / "appearance.npz"
DEFAULT_OUT = HERE.parent / "mesh"

_WORKER_VMAP: np.ndarray | None = None
_WORKER_OUT: Path | None = None


def _init_worker(vmap: np.ndarray, out_dir: Path) -> None:
    global _WORKER_VMAP, _WORKER_OUT
    _WORKER_VMAP = vmap
    _WORKER_OUT = out_dir


def _export_one_frame(frame: int) -> int:
    assert _WORKER_VMAP is not None and _WORKER_OUT is not None
    pos_m, nrm = shot.frame_pose_m(frame, _WORKER_VMAP)
    v_count = len(pos_m)
    header = struct.pack("<8sIII", b"3SKMFRM1", frame, v_count, 1)
    dst = _WORKER_OUT / "frames" / f"{frame:04d}.bin"
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as fp:
        fp.write(header)
        fp.write(np.ascontiguousarray(pos_m, dtype="<f4").tobytes())
        fp.write(np.ascontiguousarray(nrm, dtype="<f4").tobytes())
    tmp.replace(dst)
    return frame


def parse_frames(spec: str) -> list[int]:
    frames: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if ".." in part:
            a, b = part.split("..", 1)
            frames.update(range(int(a), int(b)))
        else:
            frames.add(int(part))
    ordered = sorted(frames)
    if not ordered or ordered[0] < 0 or ordered[-1] >= shot.FRAMES:
        raise ValueError(f"frames must lie in 0..{shot.FRAMES}")
    return ordered


def write_ply(ply_path: Path, pos_m: np.ndarray, nrm: np.ndarray, tris: np.ndarray, albedo: np.ndarray, rough: np.ndarray) -> None:
    """Optional standard binary PLY export for DCC inspection (Blender / MeshLab)."""
    srgb = np.where(
        albedo <= 0.0031308,
        albedo * 12.92,
        1.055 * np.power(np.clip(albedo, 0.0, 1.0), 1.0 / 2.4) - 0.055,
    )
    rgb_u8 = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    v_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("roughness", "<f4"),
    ])
    v_arr = np.empty(len(pos_m), dtype=v_dtype)
    v_arr["x"], v_arr["y"], v_arr["z"] = pos_m[:, 0], pos_m[:, 1], pos_m[:, 2]
    v_arr["nx"], v_arr["ny"], v_arr["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]
    v_arr["red"], v_arr["green"], v_arr["blue"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    v_arr["roughness"] = rough

    f_dtype = np.dtype([("count", "u1"), ("i0", "<u4"), ("i1", "<u4"), ("i2", "<u4")])
    f_arr = np.empty(len(tris), dtype=f_dtype)
    f_arr["count"] = 3
    f_arr["i0"], f_arr["i1"], f_arr["i2"] = tris[:, 0], tris[:, 1], tris[:, 2]

    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pos_m)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float roughness\n"
        f"element face {len(tris)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with open(ply_path, "wb") as fp:
        fp.write(hdr)
        fp.write(v_arr.tobytes())
        fp.write(f_arr.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", default=f"0..{shot.FRAMES}", help="e.g. 0,180,359 or 0..360")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output mesh directory")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--resume", action="store_true", help="skip frames already on disk")
    ap.add_argument("--ply-frames", default="", help="optional frames to also dump as .ply")
    args = ap.parse_args()

    t0 = time.perf_counter()
    app = np.load(APPEARANCE_PATH)
    vmap = app["vertex_map"].astype(np.uint32)
    tris = np.ascontiguousarray(app["triangles"], dtype="<u4")
    albedo = np.ascontiguousarray(app["albedo"].astype(np.float32), dtype="<f4")
    rough = np.ascontiguousarray(app["roughness"].astype(np.float32), dtype="<f4")
    part = np.ascontiguousarray(app["part"], dtype=np.uint8)

    v_count = len(vmap)
    t_count = len(tris)
    out_dir: Path = args.out
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)

    # Write topology.bin
    top_path = out_dir / "topology.bin"
    pad = (-len(part)) % 4
    with open(top_path, "wb") as fp:
        fp.write(struct.pack("<8sIII", b"3SKMTOP1", v_count, t_count, 1))
        fp.write(tris.tobytes())
        fp.write(albedo.tobytes())
        fp.write(rough.tobytes())
        fp.write(part.tobytes())
        if pad:
            fp.write(b"\x00" * pad)

    manifest = {
        "format": "3sukumi-mesh-v1",
        "subject": "snake",
        "species": "Elaphe climacophora (Japanese rat snake)",
        "author": "akiweb8528",
        "units": "m",
        "coordinates": {
            "handedness": "right-handed",
            "up": "+Y",
            "forward_of_slug": "+X",
            "towards_camera": "mostly +Z",
            "ground_plane_y": 0.0,
        },
        "fps": shot.FPS,
        "frames": shot.FRAMES,
        "constant_topology": True,
        "vertex_count": int(v_count),
        "triangle_count": int(t_count),
        "color_space": "linear_srgb",
        "attributes": ["albedo_linear_rgb_f32x3", "roughness_f32", "part_id_u8", "normals_f32x3"],
        "files": {
            "topology": "topology.bin",
            "frame_pattern": "frames/{frame:04d}.bin",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    frames = parse_frames(args.frames)
    if args.resume:
        frames = [f for f in frames if not (out_dir / "frames" / f"{f:04d}.bin").exists()]

    if frames:
        if len(frames) == 1 or args.workers <= 1:
            _init_worker(vmap, out_dir)
            for f in frames:
                _export_one_frame(f)
        else:
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(frames)),
                initializer=_init_worker,
                initargs=(vmap, out_dir),
            ) as pool:
                list(pool.map(_export_one_frame, frames))

    if args.ply_frames:
        for pf in parse_frames(args.ply_frames):
            pos_m, nrm = shot.frame_pose_m(pf, vmap)
            write_ply(out_dir / f"frame_{pf:04d}.ply", pos_m, nrm, tris, albedo, rough)

    dt = time.perf_counter() - t0
    print(f"Exported topology + {len(frames)} frame(s) to {out_dir} in {dt:.2f} s ({v_count} verts, {t_count} tris)")


if __name__ == "__main__":
    main()
