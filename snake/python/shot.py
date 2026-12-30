"""15.0 s (360 frames at 24 fps) non-skating macro choreography for 3sukumi.

World coordinates follow 3sukumi's canonical frame:
- Right-handed, +Y up, ground plane y = 0, +X right, mostly +Z towards camera.
- Native units of `frame_pose_m()` are SI metres (matching symplect3d);
  `track_landmarks_mm()` converts to millimetres for `snake/metadata.json`.
"""

from __future__ import annotations

import math
import numpy as np
import model as sm

FPS = 24
FRAMES = 360
SECONDS = 15.0

WAY_START = 0.040
WAY_END = 0.210
T_STOP = 10.2
SPIRAL_LEN_M = sm.TRAVEL / 1000.0


def _smooth01(a: float, b: float, x: np.ndarray | float) -> np.ndarray | float:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _compute_transform() -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    p_end, _, _, _, _, _, _ = sm.pose(0.0, WAY_END / SPIRAL_LEN_M, 0.005, (15.0, -5.0), 0.0)
    d_m = p_end[0, :2] - p_end[39, :2]
    ang_m = math.atan2(float(d_m[1]), float(d_m[0]))
    want_ang = math.radians(-92.0)
    rot = want_ang - ang_m
    c, s = math.cos(rot), math.sin(rot)
    r2 = np.array([[c, -s], [s, c]], dtype=np.float64)
    head_rot_m = (r2 @ p_end[0, :2]) * 0.001
    tx_m = 0.014 - float(head_rot_m[0])
    ty_m = 0.013 - float(head_rot_m[1])

    ts = np.linspace(0.0, SECONDS, 3001)
    speed = (0.45 + 0.55 * _smooth01(0.0, 1.4, ts)) * (1.0 - _smooth01(5.6, T_STOP, ts))
    raw = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(ts))])
    ways = WAY_START + (WAY_END - WAY_START) * (raw / raw[-1])
    return r2, tx_m, ty_m, ts, ways


_R2, _TX_M, _TY_M, _TS_GRID, _WAYS_GRID = _compute_transform()


def _tongue_reflex(t: float) -> tuple[float, float]:
    """Deliberate chemosensory air-tasting flicks during approach and standoff."""
    flick_windows = [
        (2.0, 1.05, 0.85),
        (6.3, 1.10, 0.92),
        (10.6, 1.25, 1.00),
        (13.2, 1.20, 0.96),
    ]
    for start, dur, amp in flick_windows:
        if start <= t <= start + dur:
            u = (t - start) / dur
            ext = amp * float(_smooth01(0.0, 0.22, u) * _smooth01(1.0, 0.74, u))
            osc = float(_smooth01(0.10, 0.18, u) * _smooth01(0.90, 0.80, u)) * math.sin(
                2.5 * math.tau * (u - 0.10) / 0.80
            )
            return (ext, osc)
    return (0.0, 0.0)


def controls_at(frame: int) -> dict:
    if not (0 <= frame < FRAMES):
        raise ValueError(f"frame {frame} outside 0..{FRAMES}")
    t = frame / FPS
    w = float(np.interp(t, _TS_GRID, _WAYS_GRID))
    settled = float(_smooth01(6.5, T_STOP, t))
    glance = float(_smooth01(11.3, 12.5, t) - 0.55 * _smooth01(13.4, 14.6, t))
    look = (15.0 * settled - 14.0 * glance, -5.0 * settled)
    rise = 0.005 * settled
    breath = (t / 3.2) % 1.0
    ph = (t / 3.0) % 1.0
    coil = w / SPIRAL_LEN_M
    tongue = _tongue_reflex(t)
    return dict(ph=ph, coil=coil, rise=rise, look=look, tongue=tongue, breath=breath)


def model_to_world_yup_m(pts_bl_m: np.ndarray) -> np.ndarray:
    """Transform model Blender-Z-up metres into 3sukumi right-handed Y-up metres (det = +1)."""
    xy = pts_bl_m[:, :2] @ _R2.T
    xw = xy[:, 0] + _TX_M
    yw = pts_bl_m[:, 2]
    zw = -(xy[:, 1] + _TY_M)
    return np.stack([xw, yw, zw], axis=1)


def dir_to_world_yup(vec_bl: np.ndarray) -> np.ndarray:
    xy = vec_bl[:, :2] @ _R2.T
    return np.stack([xy[:, 0], vec_bl[:, 2], -xy[:, 1]], axis=1)


def frame_pose_m(frame: int, vertex_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = controls_at(frame)
    pose = sm.build(
        c["ph"],
        coil=c["coil"],
        rise=c["rise"],
        look=c["look"],
        tongue=c["tongue"],
        breath=c["breath"],
    )
    pos_m = model_to_world_yup_m(pose["v"][vertex_map]).astype(np.float32)
    nrm = dir_to_world_yup(pose["n"][vertex_map]).astype(np.float32)
    return pos_m, nrm


def track_landmarks_mm(frame: int) -> tuple[np.ndarray, np.ndarray]:
    c = controls_at(frame)
    path_mm, _, _, _, _, _, _ = sm.pose(c["ph"], c["coil"], c["rise"], c["look"], c["breath"])
    pts_m = model_to_world_yup_m(path_mm * 0.001)
    return pts_m[0] * 1000.0, pts_m[120] * 1000.0
