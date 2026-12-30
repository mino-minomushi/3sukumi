"""Adult male Elaphe climacophora. Bake in a straight pose, then follow a track.

Construction and the moving frame use mm. Stock coordinates, distances passed
to materials and the two world-space motion constants are in metres.

In shading, stripe0 through stripe3 are negative inside each of the left/right dorsal and
left/right lateral bands, edge measures the local distance to a scute margin,
keel is the ridge weight, and station runs from the snout to the tail tip.
Angle is in radians from the dorsum toward +X. Seed is constant per element.
Spectacle selects the eye cover above the iris and pupil for a clear material.
"""

import itertools
from functools import lru_cache

import numpy as np
from mesh import TAU, Mesh, grid, pair, smooth, unit, xyz
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.interpolate import PchipInterpolator as Curve
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay

def surface(v, f, part, elem, uv, tone, rest, n=None, **extra):
    """Compute smooth area-weighted vertex normals and return pose arrays in metres."""
    if n is None:
        p, q, r = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        fn = np.cross(q - p, r - p)
        n = np.stack([sum(np.bincount(i, c, len(v)) for i in f.T) for c in fn.T], axis=1)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    empty = length[:, 0] < 1e-15
    if empty.any():
        a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
        ok = empty[a] & ~empty[b]
        n[a[ok]] = n[b[ok]]
        length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
    return dict(
        v=v,
        f=f.astype("i4", copy=False),
        n=n,
        part=part.astype("i4", copy=False),
        elem=elem.astype("i4", copy=False),
        uv=uv,
        tone=tone,
        rest=rest,
        bounds=np.stack((v.min(0), v.max(0))),
        **extra,
    )


DORSAL, FLANK, VENTRAL, ANAL, SUBCAUDAL, SHIELD, UPPER_LIP, LOWER_LIP, THROAT, EYE, TONGUE, SKIN, SPINE = (
    range(1, 14)
)
OLIVE, UMBER, CREAM, LIME, BRASS, INK, WINE, ASH = range(8)
PORTRAIT = {
    "phase": 0.329,
    "params": {"coil": 1.0, "rise": 0.948, "look": (-18, 2)},
    "view": (-0.865, 1.0, 0.54),
    "roll": 0,
}
SHEET = {
    "centre": (0, 0.048, 0.021),
    "span": 1.39,
    "aspect": 0.37,
    "tones": (0x7C8552, 0x443928, 0xF6E7BB, 0xCAD588, 0xB39149, 0x18181D, 0x94354B, 0x898E77),
    "views": (((0, 0, 1), 90), ((1, 0.44, 0.58), -10), ((1, 0.01, 0.055), 0)),
}


def _profile(knots):
    samples = np.asarray(knots)
    return Curve(samples[:, 0], samples[:, 1:])


# Half breadth and depth. The adductor widens the skull behind the orbit.
# The neck narrows gradually behind the jaw.
# fmt: off
SIZE = _profile([
    (0, 0.1, 6.9), (0.3, 2.38, 6.9), (1, 4.04, 6.9),
    (2.5, 5.34, 6.9), (5, 6.35, 6.9), (8, 6.83, 6.9),
    (12, 7.81, 6.9), (17, 8.74, 6.9), (23, 9.9, 6.9),
    (28, 10.36, 6.96), (32, 10.18, 6.84), (37, 9.1, 6.62),
    (45, 7.6, 6.56), (57, 6.93, 6.49), (75, 6.94, 6.5),
    (110, 7.28, 6.73), (195, 8.25, 7.82), (320, 9.62, 9.17),
    (470, 11.32, 10.75), (660, 12.78, 12.23), (815, 13.3, 12.91),
    (943, 13.06, 12.68), (1040, 12.32, 11.75), (1110, 11.32, 10.78),
    (1160, 10.23, 9.75), (1196, 9.22, 8.77), (1232, 8.05, 7.64),
    (1275, 6.6, 6.27), (1460, 1.45, 1.397), (1494, 0.568, 0.564),
    (1497, 0.49, 0.49), (1500, 0.05, 0.05),
])
# fmt: on
ST = np.arange(1501.0)
WIDTH, HEIGHT = SIZE(ST).T
PERIOD = 1200.0


def _road():
    """Integrate two unequal waves. Remove net heading before taking the periodic spline."""
    p = np.linspace(0, PERIOD, 2401)
    t = TAU * p / PERIOD - 0.250804
    a = 2 * t + 0.22 * np.sin(t + 0.24)
    yaw = np.deg2rad(60.2) * (1 - 0.089 * np.cos(t - 0.30)) * np.sin(a)
    yaw -= np.angle(np.exp(1j * yaw[:-1]).mean())
    x, y = cumulative_trapezoid([np.sin(yaw), np.cos(yaw)], p, initial=0)
    stride = y[-1]
    x -= x[:-1].mean()
    y += 552 - p * stride / PERIOD
    data = np.array((x, y, yaw, 2.32 * np.cos(a) ** 2)).T
    data[-1] = data[0]
    return CubicSpline(p, data, bc_type="periodic"), stride / 1000


ROAD, CRAWL_STRIDE = _road()


def _ramp(start, end, q):
    """Keep the ramp's curvature continuous where the head crosses it.

    Only ease the terminal six percent. The middle still follows the same
    bearing surface calculated for the underlying turn.
    """
    t = np.clip((q - start) / (end - start), 0, 1)
    d = np.minimum(t, 1 - t)
    y = d * d * (3 - 2 * d - 3 * np.maximum(0, 1 - d / 0.06) ** 3)
    return np.where(t < 0.5, y, 1 - y)


def _spiral():
    """Arc length table for the floor spiral, the two ramps and the upper loop."""
    q = np.linspace(0, 3.155, 6311)
    r0, pitch = 102.5, 27.3
    ovality = 3.27 * np.cos(2 * TAU * q) - 1.19 * np.cos(3 * TAU * q)
    a0 = ROAD(0)[2] - np.arctan(pitch / (TAU * (r0 + ovality[0])))
    a = a0 + TAU * q
    # Turn the separation from radial to vertical. The second ramp then
    # follows the back of the first, one revolution later. The smaller neck
    # bears on a narrower section than the middle of the trunk.
    climb = 0.5 * np.pi * _ramp(1.51, 2.14, q)
    upper = 0.5 * np.pi * _ramp(2.51, 3.14, q)
    r = r0 + ovality - pitch * (q - 2 + np.cos(climb) + np.cos(upper))
    # Clear the square abdominal corner before moving out over the other back.
    first = np.sin(climb + 0.40 * np.sin(2 * climb))
    second = np.sin(upper + 0.40 * np.sin(2 * upper))
    z = 25.03 * first + (24.69 - 3.84 * smooth(2.71, 3.15, q)) * second
    z += 0.63 * smooth(2.28, 2.5, q) * smooth(2.86, 2.63, q)
    cx, cy = ROAD(0)[:2] + [r[0] * np.cos(a0), -r[0] * np.sin(a0)]
    x, y = cx - r * np.cos(a), cy + r * np.sin(a)
    p = cumulative_trapezoid(
        np.sqrt((r * TAU) ** 2 + np.gradient(r, q) ** 2 + np.gradient(z, q) ** 2), q, initial=0
    )
    heading = a - np.arctan(np.gradient(r, q) / (TAU * r))
    heading[0] = ROAD(0)[2]
    return CubicSpline(p, np.stack((x, y, heading, z), 1)), p[-1], (float(cx / 1000), float(cy / 1000))


_SPIRAL, TRAVEL, COIL_CENTRE = _spiral()


def _track(ph, coil):
    p = (TRAVEL * coil if coil else PERIOD * ph) - ST
    x, y, yaw, lift = ROAD(p).T
    y += CRAWL_STRIDE * 1000 * (p / PERIOD - (0 if coil else ph))
    if coil:
        lift *= 1 - smooth(0, 55, TRAVEL * coil) * smooth(-52, 0, p)
        in_turn = p > 0
        x[in_turn], y[in_turn], yaw[in_turn], lift[in_turn] = _SPIRAL(p[in_turn]).T
    return x, y, yaw, lift


def _integral(d):
    """Distance from a station back to the undeformed rear anchor."""
    return cumulative_trapezoid(d[::-1], axis=0, initial=0)[::-1]


def _basis(yaw, pitch):
    sx, cx, sz, cz = np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch)
    return xyz(sx * cz, cx * cz, sz), xyz(cx, -sx, 0), xyz(-sx * sz, -cx * sz, cz)


def pose(ph, coil, rise, look, breath):
    """Transport the cross sections. Only integrate changes to the known track.

    This keeps every trailing station on the very same curve, including across
    the phase seam. The S is bent in a vertical plane with a *signed* horizontal
    tangent, so passing vertical neither flips the belly nor requires an IK switch.
    """
    x, y, heading, lift = _track(ph, coil)
    p = TRAVEL * coil
    turn = smooth(0, 185, p)
    pan, tilt = np.deg2rad(look)
    pan += 0.022 * np.sin(TAU * ph) * turn
    tilt += 0.012 * np.sin(TAU * ph * 2) * turn

    # The floor load spreads the lower ribs. Keep the ventral fold on the floor.
    length = 99 + 129 * rise**3 + coil * (14 + 51 * rise**3)
    u = (ST - 39) / length
    free = smooth(1, 0.60, u) * smooth(0, 0.42, rise)
    loaded = (1 - free) * smooth(49, 155, ST) * smooth(2.6, 0, lift)
    packed = smooth(0.06, 0.62, coil) * smooth(0, 55, p - ST) * (1 - free)
    height = HEIGHT * (1 - 0.026 * loaded - 0.019 * packed)
    width = WIDTH * (1 + 0.013 * loaded - 0.012 * packed)
    expansion = 0.017 * (1 - np.cos(TAU * breath)) * smooth(62, 150, ST) * smooth(550, 320, ST)
    width *= 1 + expansion
    z = height + 0.064 + lift
    incline = np.arcsin(np.clip(-np.gradient(z), -0.8, 0.8))

    # Keep the skull level and give it less lateral sway than the sliding neck.
    aim = (1 - turn) * 0.28 * heading[0] + turn * heading[33]
    yaw = heading + (aim - heading) * smooth(180 - 110 * turn, 39, ST)
    gaze = smooth(103, 39, ST)
    horizon = np.sqrt(np.sin(tilt) ** 2 + 0.0001)
    clearance = 17.4 + turn * (lift[0] - 0.12)
    # Lead the first ramp high enough for the extended tongue to pass over
    # the outer turn as well, then settle onto the next coil.
    clearance += 19.5 * smooth(295, 424, p) * smooth(1010, 855, p)
    clearance += 10.0 * smooth(855, 1010, p) * smooth(TRAVEL, TRAVEL - 140, p)
    clearance -= 10.70 * smooth(TRAVEL - 140, TRAVEL, p)
    clearance += 0.13 * (1 - np.cos(TAU * ph)) * turn
    # Supply clearance at a downward gaze without hinging at the lower jaw.
    reach = _integral(gaze)
    clearance += 6 * smooth(350, 545, p) * smooth(0, -0.57, pan)
    head = clearance + 0.5 * ((reach[0] + 30) * horizon + (reach[0] - 30) * np.sin(tilt))
    head -= np.sin(tilt) * (reach[0] - reach)
    z_neck = z + (head - z) * smooth(178 - 32 * smooth(1240, 1435, p), 39, ST)
    # The shoulder clears the two dorsal cords when the resting chin turns.
    z_neck += 0.68 * smooth(1280, 1435, p) * smooth(39, 73, ST) * smooth(141, 93, ST)
    pitch = np.arcsin(np.clip(-np.gradient(z_neck), -0.92, 0.92))

    # Lengthen the lifted portion as the two bends close up into a vertical S.
    # The cubic feed avoids the sudden loss of height of a fixed-length arch.
    target = np.interp(39 + length, ST, heading) * turn - 1.59 * coil**4
    yaw += smooth(1, 0.44, u) * smooth(0, 0.77, rise) * (target - yaw)
    yaw += gaze * pan
    # Carry the lower turn farther up the chest. A wider pitch ramp keeps
    # the belly in a continuous arc where the animal turns toward the camera.
    bend = (2.78 + 0.054 * rise) * rise * smooth(0, 0.40, u) * smooth(1, 0.485, u)
    pitch += free * (tilt * gaze - pitch) + bend
    f, right, up = _basis(yaw, pitch)
    original = _basis(heading, incline)[0]
    path = xyz(x, y, z) + _integral(f - original)
    # A single affine frame throughout the head, including the tongue slot.
    path[:39] = path[39] + (39 - ST[:39, None]) * f[0]
    return path, right, up, width, height, np.gradient(yaw) * np.cos(pitch), np.gradient(pitch)


# Stations in rows rather than mm. Shorter plates articulate the whip end.
_BELLY = 36 + 1156 * (np.arange(231) / 230 - 0.009 * np.sin(TAU * np.arange(231) / 230))
_TAIL = 1200 + 297 * (1.56 * np.arange(107) / 106 - 0.56 * (np.arange(107) / 106) ** 2)
_EDGES = np.r_[_BELLY, _TAIL]
_ROW = Curve(_EDGES, np.arange(len(_EDGES)))
# One dorsal row to every ventral. The rows shorten gradually past the vent, where the plates do so at once.
_STEPS = gaussian_filter1d(np.diff(_EDGES), 5)
_COURSES = np.r_[36, 36 + np.cumsum(_STEPS)]

# Bread-loaf section. q measures transverse arc, with the hinge of the ventral
# at 1 and the midline of the belly at B. Two epaxial cords part over the spine.
B = 1.46
# fmt: off
_SECTION = _profile([
    (0, 0, 0.966), (0.046, 0.113, 0.98), (0.085, 0.207, 0.987),
    (0.15, 0.361, 0.96), (0.23, 0.536, 0.897), (0.32, 0.707, 0.793),
    (0.405, 0.838, 0.647), (0.5, 0.939, 0.448), (0.6, 0.987, 0.215),
    (0.7, 1, -0.027), (0.8, 0.99, -0.267), (0.9, 0.964, -0.502),
    (0.965, 0.939, -0.658), (1, 0.924, -0.742), (1.042, 0.912, -0.839),
    (1.066, 0.902, -0.9), (1.081, 0.888, -0.944), (1.1, 0.842, -0.967),
    (1.14, 0.755, -0.985), (1.23, 0.55, -0.997), (1.35, 0.265, -1),
    (1.46, 0, -1),
])
# fmt: on


def _body(s, q, height=0.0):
    """Longitudinal rib shadows and the sharp paired ventrolateral folds."""
    w, h = np.moveaxis(SIZE(np.minimum(s, 1499.99)), -1, 0)
    a = np.abs(q)
    x, z = np.moveaxis(_SECTION(a), -1, 0)
    rib = np.cos(TAU * (0.51 * _ROW(s) - 0.42 * a) + 0.21 * np.sin(0.044 * s))
    side = smooth(0.25, 0.69, a) * smooth(1.06, 0.83, a)
    wave = 0.007 * np.sin(0.046 * s + 0.35) + 0.003 * np.sin(0.073 * s - 0.8)
    x = x * w * (1 + wave + 0.0090 * side * rib)
    z = z * h * (1 + 0.45 * wave * smooth(0.95, 0.36, a))
    # The sole at its lowest point is exactly -h. The return over the lateral
    # ridge and the buried interscale skin are both inside that support plane.
    sole = smooth(1.055, 1.17, a)
    x += height * np.sin(0.5 * np.pi * np.minimum(a / 0.635, 1)) * (1 - sole)
    z += height * (np.cos(2.12 * a) * (1 - sole) - sole)
    z += 0.19 * np.minimum(1, h / 5) * sole
    return xyz(np.sign(q) * x, -s, z)


def _bands(s, angle):
    """Four continuous signed transverse distances, negative within a band."""
    w, h = np.moveaxis(SIZE(np.clip(s, 0, 1500)), -1, 0)
    r = 0.5 * (w + h)
    stripes = []
    for index, centre in enumerate((-0.66, 0.66, -1.654, 1.654)):
        t = 0.019 * s + index * 1.7
        drift = 0.032 * np.sin(t) + 0.02 * np.sin(2.28 * t + 0.53) + 0.013 * np.sin(5.5 * t)
        width = 0.206 + 0.036 * np.sin(0.83 * t) + 0.020 * np.sin(4.38 * t)
        width *= 1 - 0.87 * smooth(0.51, 0.99, np.sin(1.72 * t) * np.cos(0.563 * t + 0.3))
        width *= smooth(22, 63, s) * smooth(1502, 1472, s)
        stripes.append((np.arccos(np.cos(angle - centre - drift)) - width) * r)
    return np.stack(stripes, -1)


def _margin(points, faces=None):
    """Distance in the straight pose to the closest segment of the actual rim.

    A shared triangulation lets us visit each boundary segment once across
    thousands of scales. UV distance alone would misplace the bevel on the
    ventral fold and on the long, narrow terminal scutes.
    """
    shape = points.shape[:-1]
    if faces is None:
        faces = grid(*shape, False)
        points = points.reshape(-1, 3)
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    nearest = np.full(points.shape[:-1], np.inf)
    for i, k in edges[count == 1]:
        a = points[..., i : i + 1, :]
        line = points[..., k : k + 1, :] - a
        d = points - a
        u = np.sum(d * line, axis=-1) / np.sum(line * line, axis=-1)
        d -= np.clip(u, 0, 1)[..., None] * line
        nearest = np.minimum(nearest, np.sum(d * d, axis=-1))
    return np.sqrt(nearest).reshape(shape)


def _add_tiles(m, points, faces, part, tone, uv, keel, hinge):
    """Batch identical triangulations, retaining a distinct ID and hinge for every tile."""
    count, n = points.shape[:2]
    elem = m.next_id + np.arange(count)
    m.next_id += count
    indices = (faces[None] + n * np.arange(count)[:, None, None]).reshape(-1, 3)
    m.add(points, indices, part, tone, uv, xyz(_margin(points, faces), keel, hinge), elem[:, None])


def _rows():
    """Feather the loss of a longitudinal file across its two neighbours.

    Surviving rows borrow the vacated width. The two that meet were level with
    each other, so all files beyond the lost one slide half a step along the
    body, partly before they touch. Neighbours stay staggered throughout, and
    no column of valleys opens where a bend stretches the skin.
    """
    i, j = np.mgrid[:337, -11:12]
    weight = 1 + 0.28 * (j / 11) ** 4
    phase = 0.5 * ((j + 11) % 2)
    present = np.ones(i.shape, bool)
    for last, file, way in [
        (177, 6, 1),
        (200, 8, -1),
        (218, 3, 1),
        (237, 9, -1),
        (252, 5, -1),
        (270, 2, 1),
        (286, 10, -1),
        (300, 4, -1),
        (316, 7, 1),
        (328, 0, 1),
    ]:
        drop = np.abs(j) == file
        fade = np.where(i > last, 1, smooth(last - 5, last + 3, i))
        present &= ~drop | (i <= last)
        weight[drop] *= ((1 - fade) * present)[drop]
        side = np.sign(j) * 0.5 if file == 0 else np.sign(np.abs(j) - file) * 0.5 + 0.5
        phase += 0.5 * way * side * smooth(last - 7, last + 6, i)
    width = 2 * weight / weight.sum(1, keepdims=True)
    centre = np.cumsum(width, 1) - 1 - width * 0.5
    return [data[present, None] for data in (i, centre, width, phase)]


def _shingle(flank):
    """Spend the limited samples at the rounded free edge and the rolled lip."""
    broad = [-1, -0.704, -0.325, 0, 0.325, 0.704, 1]
    middle = [-1, -0.52, 0, 0.52, 1]
    rings = [[-0.803, 0, 0.803], middle if flank else [-1, 0, 1], middle, broad, broad]
    base = np.repeat([0, 0.35, 0.682, 0.957, 1], list(map(len, rings)))
    transverse = np.concatenate(rings)
    triangles = []
    first = 0
    for a, b in itertools.pairwise(rings):
        i = k = 0
        while i + 1 < len(a) or k + 1 < len(b):
            left, right = first + i, first + len(a) + k
            if k + 1 == len(b) or (i + 1 < len(a) and a[i + 1] < b[k + 1]):
                triangles.append((left, right, left + 1))
                i += 1
            else:
                triangles.append((left, right, right + 1))
                k += 1
        first += len(a)
    return base[None], transverse[None], np.array(triangles)


def _scales(m, rng):
    i, q, step, phase = _rows()
    # Short, staggered courses run under the last cranial shields.
    first = (i == 0).ravel()
    for row, extent in ((-1, 1), (-2, 0.828), (-3, 0.447)):
        use = first & (abs(q[:, 0]) < extent)
        i, q, step, phase = [np.concatenate((values[use], values)) for values in (i, q, step, phase)]
        i[: use.sum()] = row
        first = i[:, 0] == 0
    for flank in (False, True):
        selected = (abs(q[:, 0]) >= 0.53) == flank
        for neck in (True, False):
            region = selected & ((i[:, 0] <= 0) == neck)
            _course(m, rng, flank, neck, *(values[region] for values in (i, q, step, phase)))


def _course(m, rng, flank, neck, i, q, step, phase):
    width, length, skew, camber, lag = rng.uniform(-1, 1, (5, len(i), 1))
    row = i + 0.21 + phase + 0.029 * lag
    pitch = np.where(i < 0, 4.08, np.interp(row, np.arange(len(_STEPS)) + 0.5, _STEPS))
    s0 = np.where(i < 0, 36 + 4.08 * row, np.interp(row, np.arange(len(_COURSES)), _COURSES))
    if neck:
        u, v = np.meshgrid([0, 0.25, 0.48, 0.68, 0.844, 0.957, 1], np.linspace(-1, 1, 7), indexing="ij")
        # At the skull the row changes section rapidly. Triangulate in
        # the shield's metric chart, avoiding slivers across the rolled lip.
        u, v = u.reshape(1, -1), v.reshape(1, -1)
        axial = (1.395 - 1.035 * abs(v) ** 1.94) * (u - 0.5) + 0.05 * (1 - v * v)
        faces = Delaunay(pair(axial[0], v[0] * 0.365)).simplices
    else:
        u, v, faces = _shingle(flank)
    a = abs(v)
    half = step * (0.704 + 0.029 * width + 0.090 * smooth(1200, 1460, s0))
    span = (1.395 - 1.035 * a**1.94) * (1 + 0.045 * length)
    sweep = (0.053 * skew - 0.064 * q + 0.033 * np.sin(0.025 * s0)) * v
    # The root runs on under the file ahead, so that a bend cannot draw the two apart.
    tuck = 0 if neck else 0.2 * (u == 0)
    s = s0 + pitch * (span * (u - 0.5) + sweep + 0.05 * (1 - a * a) - tuck)
    s = np.where(s > 1496, 1496 + 1.85 * np.tanh((s - 1496) / 1.85), s)
    arc = q + half * v + step * 0.044 * skew * (s - s0) / pitch
    arc += 0.009 * np.sin(0.041 * s + 0.55 * q) * (1 - abs(q)) * smooth(0.026, 0.07, step)
    girth = SIZE(s0)[..., 1]
    factor = np.minimum(1, girth / 6) * (0.62 + 0.38 * smooth(0.030, 0.073, step))
    strength = smooth(0.80, 0.20, abs(q)) * (1 + 0.048 * camber)
    ridge = strength * np.exp(-6.8 * a * a) * np.sin(np.pi * u) ** 0.65
    height = -0.125 + 0.418 * u + 0.088 * np.sin(np.pi * u) - 0.108 * smooth(0.956, 1, u)
    height = (height * (1 - 0.46 * a * a) - 0.076 * a * a + 0.101 * ridge) * factor * (1 + 0.05 * camber)
    # Hold the lowest file above the entire return of the ventral. At the
    # taper, limit its angular reach, so it never cuts through the rail.
    bottom = (abs(q) + 0.5 * step > 0.999) & (arc * q > q * q)
    limit = np.minimum(half, 1.024 - abs(q))
    arc = np.where(bottom, q + limit * v, arc)
    height += factor * (0.205 * smooth(0.881, 0.986, abs(arc)) + 0.038 * smooth(1230, 1360, s))
    points = _body(s, arc, height)
    frontal = s < 39
    if np.any(frontal):
        d = s[frontal]
        a0 = arc[frontal]
        border = np.interp(
            abs(a0),
            [0, 0.105, 0.305, 0.369, 0.443, 0.552, 0.652, 0.82, 0.89, 0.94, 0.986, 1.04],
            [27.05, 28.83, 25.98, 29.27, 27.84, 30.41, 31.9, 32.83, 34.12, 35.24, 35.72, 37.25],
        )
        h = height[frontal]
        # The roots stay deeper than the rim of the parietals, temporals
        # and gulars. Ease them out behind the common boundary.
        emerge = smooth(-0.19, 1.41, d - border)
        h = h * (0.43 + 0.57 * emerge) - 0.226 * (1 - emerge)
        points[frontal] = _face(d, a0, h)
    # Use the centre for enamel/lead partitions. The film material receives
    # the same field evaluated at every vertex, including buried edges.
    mid = 24 if neck else (10 if flank else 8)
    angle = np.arctan2(points[:, mid, 0], points[:, mid, 2])
    tone = np.where(_bands(s0[:, 0], angle).min(1) < 0, UMBER, OLIVE)[:, None]
    part = FLANK if flank else DORSAL
    _add_tiles(m, points, faces, part, tone, pair(u, 0.5 + 0.5 * v), ridge, s0 - 0.39 * pitch)


def _sole(m, part, ends, side=0):
    # Ventral bends become a pair of angular rails. Use more vertices around
    # the fold than on the broad, nearly flat walking surface.
    p = np.diff(ends)[:, None]
    root = ends[:-1, None]
    v = np.array([0, 0.254, 0.49, 0.655, 0.748, 0.811, 0.904, 1])
    if not side:
        v = np.r_[-v[:0:-1], v]
    elif side < 0:
        v = -v[::-1]
    u, v = np.meshgrid([0, 0.38, 0.709, 0.937, 1], v, indexing="ij")
    n = u.shape[1]
    u, v = u.reshape(1, -1), v.reshape(1, -1)
    a = abs(v)
    q = np.where(v >= 0, 1, -1) * (B - 0.486 * a - 0.061 * smooth(0.84, 1, a) - (0.0001 if side else 0))
    arch = -(0.291 + 0.043 * np.sin(0.029 * root)) * a**2 + 0.035 * np.sin(0.044 * root) * v
    if side:
        arch -= (-0.028 if part == ANAL else 0.13) * a
    overlap = (0.25 if part == VENTRAL else 0.139) + 0.176 * smooth(0.72, 0.927, a)
    s = root + p * (0.016 + (u - 0.12) * 1.26 - overlap * (1 - u) + arch + 0.024 * (1 - 2 * u) * a**3)
    s += 0.056 * np.sin(0.148 * root + 2.1 * v)
    if part == ANAL:
        s += 1.16 * a**2 * u
    tip = np.minimum(SIZE(s)[..., 1] / 5, 1)
    # Two pads, pressed flat at their bearing line. The free posterior lip
    # stands about 0.16 mm above the next buried attachment.
    relief = -0.128 + 0.318 * smooth(0.08, 0.81, u) - 0.049 * smooth(0.931, 1, u)
    relief -= 0.112 * np.exp(-((a / 0.20) ** 2)) + 0.094 * smooth(0.404, 0.779, a)
    relief -= 0.209 * smooth(0.798, 0.985, a)
    relief = relief * tip
    relief -= 0.51 * smooth(40.2, 36.5, s)
    points = _body(s, q, relief)
    # The two halves meet in a narrow seam at the cloacal opening.
    if side:
        points[..., 0] += side * 0.028 * tip * (1 - a) ** 4
    fleck = np.sin(0.154 * root + 4.2 * v + 0.51 * u) + 0.51 * np.sin(0.331 * root - v)
    fleck += 0.168 * np.sin(0.195 * s + 11 * v)
    ash = (fleck > 1.26 - 0.62 * smooth(760, 1410, root)) & (a > 0.55) & (root > 655)
    tone = np.where(ash, ASH, LIME)
    uv = pair(u, (v + 1) / 2 if not side else (v + (side < 0)))
    _add_tiles(m, points, grid(5, n, False)[:, ::-1], part, tone, uv, 0, root)


def _trunk(m):
    # The interstitial tissue is continuous beneath the shingles and folds.
    s, a = np.meshgrid(np.r_[np.arange(37, 1496, 5.5), 1497], np.arange(-12, 12) * B / 12, indexing="ij")
    p = _body(s, a, -(0.2 + 0.101 * smooth(0.866, 0.987, abs(a))) * np.minimum(1, SIZE(s)[..., 1] / 6))
    # As files disappear each distal scale spans a broader arc. Keep the
    # interstitial tissue under the chord between its two lateral margins.
    inset = 1 - 0.103 * smooth(1250, 1496, s) ** 1.6
    p[..., 0] *= inset
    p[..., 2] *= inset
    m.patch(p, SKIN, INK, pair(s / 1500, 0.5 + a / (2 * B)), wrap=True)
    s, a = np.meshgrid(np.linspace(1496.4, 1500, 13), TAU * np.arange(16) / 16, indexing="ij")
    r = 0.54 * (1 - 0.965 * ((s - 1496.4) / 3.6) ** 1.4)
    tip = xyz(r * np.sin(a), -s, r * np.cos(a))
    m.patch(tip, SPINE, UMBER, pair((s - 1496.4) / 3.6, a / TAU), wrap=True)
    m.next_id = 3
    _scales(m, np.random.default_rng(8528))
    _sole(m, VENTRAL, _BELLY)
    for side in (-1, 1):
        _sole(m, ANAL, np.array([1192, 1200]), side)
        _sole(m, SUBCAUDAL, _TAIL, side)


# Skull sections. Heights of the crown, lip closure and floor of the mandible.
# fmt: off
_JAW = _profile([
    (0, -2.23, -2.38, -2.54), (0.23, 0.03, -2.39, -3.12),
    (0.81, 2.45, -2.42, -4.21), (1.82, 3.49, -2.45, -4.95),
    (3.8, 4.27, -2.49, -5.39), (6.7, 5.31, -2.55, -5.82),
    (9.6, 6.02, -2.6, -6.17), (12, 6.43, -2.66, -6.44),
    (16, 6.71, -2.74, -6.74), (22, 6.84, -2.62, -6.94),
    (28, 6.62, -1.85, -6.88), (32.4, 6.54, -0.32, -6.73),
    (36, 6.4, -1.6, -6.6), (39, 6.4, -2.1, -6.59),
])
# fmt: on
# fmt: off
_FACE = _profile([
    (0, 0, 1), (0.13, 0.304, 0.995), (0.23, 0.526, 0.974),
    (0.326, 0.722, 0.935), (0.395, 0.825, 0.872), (0.458, 0.88, 0.781),
    (0.525, 0.921, 0.658), (0.61, 0.96, 0.49), (0.694, 0.99, 0.294),
    (0.755, 1, 0.152), (0.796, 0.993, 0.052), (0.82, 0.973, 0),
    (0.855, 0.966, -0.111), (0.906, 0.961, -0.353), (0.977, 0.926, -0.642),
    (1.052, 0.819, -0.82), (1.124, 0.679, -0.901), (1.235, 0.462, -0.965),
    (1.335, 0.263, -0.998), (1.46, 0, -1),
])
# fmt: on
_FACE_SLOPE = _FACE.derivative()


def _face(s, q, offset):
    """One chart around the skull. Continue across the ventral midline for the mental."""
    q = np.where(abs(q) > B, q - np.sign(q) * (2 * B), q)
    a = abs(q)
    w = SIZE(s)[..., 0]
    crown, lip, chin = np.moveaxis(_JAW(s), -1, 0)
    x, t = np.moveaxis(_FACE(a), -1, 0)
    dx, dt = np.moveaxis(_FACE_SLOPE(a), -1, 0)
    depth = np.where(t > 0, crown - lip, lip - chin)
    x, z = w * x, lip + t * depth
    d = np.hypot(s - 12, z - 1.68)
    # Recess under the canthus, a projecting supraocular and a flat temple.
    x += 0.29 * np.exp(-(((d - 2.86) / 0.53) ** 2)) - 0.87 * smooth(2.86, 2.18, d)
    x += 0.58 * np.exp(-(((s - 12.4) / 3.63) ** 4) - ((a - 0.466) / 0.071) ** 2)
    x -= 0.235 * np.exp(-(((s - 3.49) / 0.68) ** 2) - ((a - 0.49) / 0.052) ** 2)
    x -= 0.33 * np.exp(-(((s - 7.1) / 1.88) ** 2) - ((a - 0.53) / 0.105) ** 2)
    x -= 0.19 * np.exp(-(((s - 17) / 2.67) ** 2) - ((a - 0.58) / 0.124) ** 2)
    x += 0.22 * np.exp(-(((s - 26.2) / 4.58) ** 2) - ((a - 0.86) / 0.175) ** 2)
    # Fit the adjacent shields to the superior and posterior orbit.
    orbital = np.hypot(s - 12, z - 1.77)
    normal = 7.74 + 0.203 * (s - 12) - 0.216 * (z - 1.77)
    top = smooth(1.88, 4.28, z)
    x += smooth(3.07, 2.58, orbital) * (normal - 0.207 + 0.32 * top - x)
    # The line of closure follows a cleft in the jaw profile.
    x -= 0.092 * np.exp(-(((a - 0.82) / 0.013) ** 2)) * smooth(33, 31, s)
    z += 0.26 * np.exp(-(((a - B) / 0.031) ** 2)) * smooth(2, 5, s) * smooth(22, 14, s)
    nx, nz = -dt * depth, dx * w
    length = np.hypot(nx, nz)
    x += offset * nx / length
    z += offset * nz / length
    # The upper lip arches over a half-oval tongue slot. Its floor stays
    # level with the median lower lip, even with the tongue fully retracted.
    slot = np.sqrt(np.clip(1 - (x / 0.77) ** 2, 0, 1)) * smooth(0.64, 0.09, s)
    z += slot * (0.45 * smooth(-0.28, -2.28, z) * (a < 0.82) - 0.115 * (a >= 0.82))
    p = xyz(np.sign(q) * x, -s, z)
    blend = smooth(30.8, 36.8, s)[..., None]
    return p + blend * (_body(s, q, offset) - p)


def _plate(m, polygon, part=SHIELD, tone=OLIVE, side=1, relief=0.162):
    """Convex shield with a rolled margin. Neighbours share the same landmarks."""
    p = np.array(polygon, float) * [1, 19]
    p[:, 1] *= side
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) < 0:
        p = p[::-1]
    delta = np.roll(p, -1, axis=0) - p
    bevel = np.minimum(0.103, 0.31 / np.linalg.norm(delta, axis=-1))[:, None] * delta
    first, last = p - np.roll(bevel, 1, axis=0), p + bevel
    rim = np.stack(
        [
            0.25 * (first + 2 * p + last),
            last,
            0.5 * (last + np.roll(first, -1, axis=0)),
            np.roll(first, -1, axis=0),
        ],
        axis=1,
    ).reshape(-1, 2)
    center = p.mean(0)
    rho = np.array([0.21, 0.46, 0.69, 0.86, 0.956, 1])[:, None]
    rays = rim - center
    length = np.linalg.norm(rays, axis=1)
    # Relax the centre rings toward an ellipse. The boundary keeps its
    # anatomical corners but their spokes no longer imprint the whole plate.
    scale = 0.5 * np.ptp(p, axis=0)
    norm = np.linalg.norm(rays / scale, axis=-1)
    rounding = 0.6 * smooth(0.91, 0.20, rho)
    samples = (
        center
        + rho[..., None]
        * rays
        * (1 - 0.032 / length[:, None])
        * (1 + rounding * (0.81 / norm - 1))[:, :, None]
    )
    flat = np.vstack((center, samples.reshape(-1, 2)))
    s, q = flat.T
    uv = (flat - flat.min(0)) / np.ptp(flat, axis=0)
    q = q / 19
    # Break up straight transverse lines without separating the paired edges.
    q += 0.005 * np.sin(0.68 * s + 3 * q) * np.sin(q * np.pi / 0.82) * smooth(B, 1.12, abs(q))
    s += 0.134 * np.sin(12 * q + 0.4 * s) * smooth(0.1, 5, s)
    radius = np.r_[0, np.broadcast_to(rho, samples.shape[:2]).ravel()]
    dome = np.sum(((flat - center) / scale) ** 2, axis=1)
    height = 0.018 + relief * (1 - 0.21 * dome - 0.68 * radius**19)
    points = _face(s, q, height)
    j = np.arange(len(rim))
    cap = np.stack((np.zeros_like(j), 1 + j, 1 + (j + 1) % len(rim)), 1)
    f = np.vstack((cap, 1 + grid(len(rho), len(rim), True)))
    m.add(points, f, part, tone, uv, xyz(_margin(points, f), 0, 0), elem=m.next_id)
    m.next_id += 1


def _nose(m, lower):
    """Wrap the rounded muzzle on dense transverse rings.

    The upper and lower margins meet separate poles at the tongue slot.
    """
    u, v = np.meshgrid(np.linspace(0, 1, 19)[1:], np.linspace(-1, 1, 47), indexing="ij")
    if lower:
        q = B + (B - 0.835) * v
        edge = np.interp(abs(q - B), [0, B - 1.182, B - 0.835], [2.82, 2.26, 1.08])
    else:
        q = 0.810 * v
        edge = np.interp(abs(q), [0, 0.389, 0.625, 0.810], [2.16, 1.016, 1.28, 1.10])
    s = 0.001 + (edge - 0.024) * u**1.72
    p = _face(s, q, 0.014 + 0.101 * (1 - u**6) * (1 - v**8) * smooth(0, 0.31, u))
    p[..., 1] += 0.084 * (1 - u**2)
    # Round the front corners independently of the crown seam.
    p[..., 1] -= 0.131 * (p[..., 0] / 4.5) ** 4 * (1 - u)
    # Meet at a single point on the margin. An open first ring would
    # project its own dark slit through the centre of the tongue slot.
    end = -2.538 if lower else -1.915
    points = np.vstack(([0, 0.085, end], p.reshape(-1, 3)))
    t = np.arange(1, p.shape[1])
    cap = np.stack((np.zeros_like(t), t, t + 1), axis=1)
    faces = np.vstack((cap, 1 + grid(*s.shape, False)))
    uv = np.vstack(([0, 0.5], pair(u, 0.5 + 0.5 * v).reshape(-1, 2)))
    m.add(
        points,
        faces,
        THROAT if lower else SHIELD,
        CREAM if lower else OLIVE,
        uv,
        xyz(_margin(points, faces), 0, 0),
        elem=m.next_id,
    )
    m.next_id += 1


def _labials(m, side, margin, cleft, lower):
    """Bent lip plates. The exposed border follows the mouth all the way aft."""
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 15), indexing="ij")
    for i, (start, stop) in enumerate(itertools.pairwise(cleft)):
        a, b = margin[i : i + 2]
        # Flare the plate into the chin or upper cheek, curving the corner.
        t = 1 - v if lower else v
        corner = 0.052 + 0.036 * (2 * t - 1) ** 8
        w = u + corner * (0.5 - u) / (stop - start)
        q = (1 - t) * ((1 - w) * a[1] + w * b[1]) + t * (0.834 if lower else 0.810)
        s = (1 - t) * ((1 - w) * a[0] + w * b[0]) + t * ((1 - w) * start + w * stop)
        q *= side
        q += 0.005 * np.sin(0.68 * s + 3 * q) * np.sin(q * np.pi / 0.82)
        s += 0.134 * np.sin(12 * q + 0.4 * s) * smooth(0.1, 5, s)
        s += 0.10 * np.sin(np.pi * t) * (-1 if lower else 1)
        distance = np.minimum(np.minimum(u, 1 - u) * (stop - start), np.minimum(v, 1 - v) * 4.1)
        relief = 0.017 + 0.144 * (1 - 0.27 * (2 * t - 1) ** 2) * smooth(-0.05, 0.33, distance)
        p = _face(s, q, relief)
        m.patch(
            p,
            LOWER_LIP if lower else UPPER_LIP,
            CREAM,
            pair(u, v if side > 0 else 1 - v),
            xyz(_margin(p), 0, 0),
            flip=side < 0,
            elem=m.next_id,
        )
        m.next_id += 1


def _head(m):
    s, q = np.meshgrid(
        np.r_[0, 0.07, 0.16, 0.31, 0.54, 0.85, np.linspace(1.18, 37, 59)],
        np.arange(-24, 24) * B / 24,
        indexing="ij",
    )
    tissue = _face(s, q, -0.045 - 0.122 * smooth(1.2, 4, s) - 0.213 * smooth(21, 27, s))
    tissue[..., 1] -= 0.116 * smooth(0.82, 0, s)
    # Close the lining behind the semicircular tongue slot.
    n = q.shape[1]
    start = np.arange(n)
    cap = np.stack((np.zeros(n, int), 1 + start, 1 + (start + 1) % n), 1)
    faces = np.vstack((cap, 1 + grid(*s.shape, True)))
    coords = np.vstack(([0, -0.135, -2.315], tissue.reshape(-1, 3)))
    uv = np.vstack(([0, 0.5], pair(s / 1500, 0.5 + q / (2 * B)).reshape(-1, 2)))
    m.add(coords, faces, SKIN, INK, uv, elem=1)

    # Rostral folds around the squared nose. The unpaired frontal tapers
    # between the two largest plates, the parietals.
    _nose(m, False)
    _plate(
        m,
        [
            (8.54, 0),
            (9.72, 0.242),
            (14.17, 0.222),
            (17.96, 0.167),
            (19.83, 0),
            (17.96, -0.167),
            (14.17, -0.222),
            (9.72, -0.242),
        ],
    )
    _nose(m, True)
    # Lateral landmarks are shared with the superior border of the labials.
    upper = [
        (1.28, 0.625),
        (3.98, 0.653),
        (6.32, 0.641),
        (9.48, 0.69),
        (12.16, 0.71),
        (14.59, 0.683),
        (18.6, 0.65),
        (23.8, 0.622),
        (31.9, 0.652),
    ]
    mouth = [1.10, 3.45, 5.97, 8.78, 11.90, 15.20, 19.52, 25.1, 32.83]
    lower = [
        (2.26, 1.182),
        (4.56, 1.207),
        (6.83, 1.184),
        (9.27, 1.163),
        (11.3, 1.126),
        (14.06, 1.102),
        (16.9, 1.082),
        (19.74, 1.059),
        (22.91, 1.045),
        (26.25, 1.037),
        (29.50, 1.012),
        (33.04, 0.986),
    ]
    jaw = [1.08, 3.34, 5.51, 7.68, 9.92, 12.42, 15.11, 18.18, 21.5, 25.05, 28.72, 32.83]
    for side in (-1, 1):

        def shield(*corners, tone=OLIVE, side=side):
            _plate(m, corners, SHIELD, tone, side)

        shield((2.16, 0), (5.46, 0), (5.23, 0.344), (1.016, 0.389))  # internasal
        shield((5.46, 0), (8.54, 0), (9.72, 0.242), (8.68, 0.412), (5.23, 0.344))
        shield(
            (9.72, 0.242),
            (14.17, 0.222),
            (17.96, 0.167),
            (16.61, 0.409),
            (14.44, 0.515),
            (11.89, 0.513),
            (9.82, 0.513),
            (8.68, 0.412),
        )
        shield(
            (19.83, 0),
            (27.05, 0),
            (28.83, 0.105),
            (25.98, 0.305),
            (21.32, 0.389),
            (16.61, 0.409),
            (17.96, 0.167),
        )
        shield((1.016, 0.389), (3.21, 0.373), (3.52, 0.49), upper[1], upper[0])
        shield((3.21, 0.373), (5.23, 0.344), upper[2], upper[1], (3.52, 0.49))
        shield((5.23, 0.344), (8.68, 0.412), (8.05, 0.613), upper[2])  # loreal
        shield((8.68, 0.412), (9.82, 0.513), (10.32, 0.609), (8.05, 0.613))
        shield((8.05, 0.613), (10.32, 0.609), upper[3], upper[2])
        shield((14.44, 0.515), (16.61, 0.409), (16.25, 0.544), (13.94, 0.608))
        shield((13.94, 0.608), (16.25, 0.544), upper[6], upper[5], tone=UMBER)
        # Two anterior and three posterior temporals.
        shield((16.61, 0.409), (21.32, 0.389), (22.25, 0.492), (16.25, 0.544))
        shield((16.25, 0.544), (22.25, 0.492), upper[7], upper[6], tone=UMBER)
        shield((21.32, 0.389), (25.98, 0.305), (29.27, 0.369), (27.84, 0.443), (22.25, 0.492))
        shield((22.25, 0.492), (27.84, 0.443), (30.41, 0.552), upper[7])
        shield(upper[7], (30.41, 0.552), upper[8], tone=UMBER)

        _labials(m, side, upper, mouth, False)
        _labials(m, side, lower, jaw, True)

        # Paired chin shields, their medial sulcus, then progressively smaller gulars.
        _plate(m, [*lower[:5], (10.78, 1.445), (2.82, 1.445)], THROAT, CREAM, side)
        _plate(m, [*lower[4:8], (18.61, 1.365), (10.78, 1.445)], THROAT, CREAM, side)
        for k in range(4):
            a, b = lower[7 + k], lower[8 + k]
            j, l = (18.61 + 3.66 * k, 1.365 - 0.041 * k), (18.61 + 3.66 * (k + 1), 1.365 - 0.041 * (k + 1))
            _plate(m, [a, b, l, j], THROAT, CREAM, side, 0.112)
            _plate(m, [j, l, (l[0] + 0.5, B - 0.003), (j[0] + 0.5, B - 0.003)], THROAT, CREAM, side, 0.115)
        _plate(
            m,
            [(10.78, 1.445), (18.61, 1.365), (19.11, B - 0.003), (11.2, B - 0.003)],
            THROAT,
            CREAM,
            side,
            0.089,
        )
        # The paired parietals are the last large crown plates. The first
        # nuchal scales tuck directly beneath them and the temporal row.
        chin = [(32.83, 0.82), lower[-1], (33.25, 1.201), (33.75, B)]
        for i, (a, b) in enumerate(itertools.pairwise(chin)):
            if i == 0:
                margin = [(35.72, 0.986), (35.24, 0.94), (34.12, 0.89)]
            elif i == 1:
                margin = [(38.07, b[1]), (38.17, 1.095), (35.72, 0.986)]
            else:
                margin = [(38.07, b[1]), (39.4, 0.5 * (a[1] + b[1])), (38.07, a[1])]
            _plate(m, [a, b, *margin], THROAT, CREAM, side, 0.147)
        _eye(m, side)


def _eye(m, side):
    """Recessed iris and circular pupil under a single transparent spectacle.

    The spectacle repeats the iris/pupil partition for opaque stock previews.
    The material can distinguish it via the spectacle channel.
    """
    axis = unit(np.array([side, 0.203, 0.216]))
    a = unit(np.cross([0, 0, 1], axis))
    b = np.cross(axis, a)
    center = np.array([7.74 * side, -12.0, 1.77])
    # The two caps share exact positions at each enamel partition. Sample
    # both sides of its rim closely to preserve the curvature of the glint,
    # while keeping every triangle entirely inside one craft element.
    zones = (
        (INK, [0.146, 0.32, 0.68, 0.99, 1.19, 1.27, 1.29, 1.30]),
        (BRASS, [1.30, 1.31, 1.34, 1.46, 1.68, 1.94, 2.15, 2.27, 2.28]),
        (INK, [2.28, 2.29, 2.39, 2.49, 2.555]),
    )
    for sheet in (0, 1):
        radius = 2.96 if sheet else 3.44
        base = np.sqrt(radius**2 - 2.555**2) - 0.049 * sheet
        for zone, (tone, radii) in enumerate(zones):
            r, t = np.meshgrid(radii, TAU * np.arange(48) / 48, indexing="ij")
            h = np.sqrt(radius**2 - r**2) - base - (1 - sheet) * 0.176 * smooth(1.305, 1.134, r)
            p = center + (r * np.cos(t))[..., None] * a + (r * np.sin(t))[..., None] * b + h[..., None] * axis
            points = p.reshape(-1, 3)
            faces = grid(*r.shape, True)
            uv = pair(r / 2.60, t / TAU).reshape(-1, 2)
            margin = np.minimum(abs(r - 1.30), abs(r - 2.28)).ravel()
            if zone == 0:
                ids = np.arange(r.shape[1])
                cap = np.stack((np.zeros_like(ids), ids + 1, 1 + (ids + 1) % len(ids)), axis=1)
                faces = np.vstack((cap, 1 + faces))
                pole = center + axis * (radius - base - 0.176 * (1 - sheet))
                points = np.vstack((pole, points))
                uv = np.vstack(([0, 0], uv))
                margin = np.r_[1.30, margin]
            m.add(points, faces, EYE, tone, uv, xyz(margin, sheet, 0), elem=m.next_id + zone)
    # A rim in the socket, thicker under the supraocular, runs under the
    # spectacle around the entire aperture. There is no moving lid.
    t, a0 = np.meshgrid(np.linspace(0, 1, 8), np.arange(52) * TAU / 52, indexing="ij")
    brow = smooth(0.15, 0.97, np.sin(a0)) * (1 + 0.31 * side * np.cos(a0))
    r = 2.435 - 0.192 * brow + (0.531 + 0.099 * brow) * t
    h = 0.191 + 0.081 * np.sin(np.pi * t) + 0.338 * brow - 0.541 * t**2 + 0.061 * np.cos(a0) * side
    p = center + (r * np.cos(a0))[..., None] * a + (r * np.sin(a0))[..., None] * b + h[..., None] * axis
    m.patch(
        p,
        EYE,
        np.where(t < 0.22, INK, OLIVE),
        pair(t, a0 / TAU),
        xyz(0.58 * np.minimum(t, 1 - t), 0, 1),
        wrap=True,
        elem=m.next_id + 2,
    )
    m.next_id += 3
    # The naris sits across the seam of the two nasals.
    center = _face(np.array(3.49), np.array(0.49 * side), 0.421)
    axis = unit(np.array([side, 0.49, 0.64]))
    a = unit(np.cross([0, 0, 1], axis))
    b = np.cross(axis, a)
    r, t = np.meshgrid(np.linspace(0.012, 1.58, 14), TAU * np.arange(30) / 30, indexing="ij")
    h = (
        0.112 * np.exp(-(((r - 1.16) / 0.23) ** 2))
        - 0.043 * smooth(0.91, 0.33, r)
        - 0.23 * smooth(1.21, 1.58, r)
    )
    p = (
        center
        + (0.64 * r * np.cos(t))[..., None] * a
        + (0.368 * r * np.sin(t))[..., None] * b
        + h[..., None] * axis
    )
    m.patch(p, SKIN, np.where(r < 1, INK, OLIVE), pair(r / 1.58, t / TAU), wrap=True, elem=m.next_id)
    m.next_id += 1


def _tongue(m):
    """One continuous fork. Two loops share a single saddle vertex."""
    m.tongue = slice(m.n, None)
    s, t = np.meshgrid(
        np.r_[np.linspace(0, 20, 20), 21, 21.8, 22.23, 22.6], np.arange(16) / 16, indexing="ij"
    )
    a = TAU * t
    side = np.sign(np.cos(a))
    pinch = smooth(19.9, 22.6, s)
    w = 0.649 - 0.178 * s / 22.6
    x = w * ((1 - pinch) * np.cos(a) + pinch * 0.5 * side * (1 + np.cos(2 * a)))
    z = w * ((1 - pinch) * 0.635 * np.sin(a) + pinch * 0.405 * side * np.sin(2 * a))
    # Merge the two central samples in the last ring. Each daughter
    # inherits a closed half of it, with no step at the fork.
    count = s.size
    keep = np.arange(count) != count - 4
    remap = np.arange(count)
    remap[-4] = count - 12
    remap[-3:] -= 1
    points = [xyz(x, s - 5, z - 2.375).reshape(-1, 3)[keep]]
    driver = [xyz(s, 0, t).reshape(-1, 3)[keep]]
    faces = [remap[grid(len(s), 16, True)]]
    for sign, start in ((1, 12), (-1, 4)):
        d, v = np.meshgrid(np.linspace(0, 1, 26)[1:], np.arange(8) / 8, indexing="ij")
        radius = 0.2355 * (1 - 0.925 * d**1.38)
        x = sign * (0.2355 - radius * np.cos(TAU * v))
        z = -sign * radius * 0.81 * np.sin(TAU * v)
        points.append(xyz(x, 17.6 + 12.4 * d, z - 2.375).reshape(-1, 3))
        driver.append(xyz(22.6 + 12.4 * d, sign, v).reshape(-1, 3))
        base = remap[-16:][(start + np.arange(8)) % 16]
        ids = np.r_[base, np.arange(d.size) + count - 1]
        faces.append(ids[grid(len(d) + 1, 8, True)])
        count += d.size
    values = np.concatenate(driver)
    m.add(
        np.concatenate(points),
        np.concatenate(faces),
        TONGUE,
        WINE,
        pair(values[:, 0] / 35, values[:, 2]),
        values,
        elem=m.next_id,
    )
    m.next_id += 1


def _flick(m, ph, tongue, limit=1.0):
    if tongue is None:
        t = (ph - 0.18) % 1
        extent = smooth(0, 0.10, t) * smooth(0.405, 0.305, t)
        pitch = smooth(0.04, 0.065, t) * smooth(0.365, 0.34, t) * np.sin(3 * TAU * (t - 0.04) / 0.325)
    else:
        extent, pitch = tongue
    x, y, z = m.local[m.tongue].T
    d, fork, _ = m.driver[m.tongue].T
    distance = y - 31.5 * (1 - extent)
    free = np.logaddexp(0, distance * 0.9) / 0.9
    spread = fork * 3.32 * smooth(0, 11, free) * np.maximum(0, (d - 22.6) / 12.4) ** 1.48
    return xyz(x + spread, distance, z + 0.264 * pitch * limit * free**2 / 30 - 0.63 * np.sin(free / 9))


@lru_cache(1)
def rig():
    m = Mesh()
    _trunk(m)
    _head(m)
    _tongue(m)
    m.finish()
    m.local = m.rest.copy()
    m.rest[m.tongue] = _flick(m, 0, (1, 0))
    m.rest *= 0.001
    s = np.clip(-m.local[:, 1], 0, 1500)
    angle = np.arctan2(m.local[:, 0], m.local[:, 2])
    tile = m.part <= SUBCAUDAL
    eye = m.part == EYE
    rng = np.random.default_rng(2106)
    # Ocular coordinates are continuous across the angular UV seam.
    r = 0.00260 * m.uv[:, 0] * eye
    a = TAU * m.uv[:, 1]
    x, _, z = m.local.T
    orbital = np.hypot(s - 12, z - 1.77)
    jawline = _JAW(np.minimum(s, 39))[..., 1]
    m.shading = {
        **{f"stripe{i}": band * 0.001 for i, band in enumerate(_bands(s, angle).T)},
        "iris": xyz(r * np.cos(a), r * np.sin(a), np.where(eye, m.driver[:, 2], 0)),
        "orbit": orbital * 0.001,
        "lip": (z - jawline) * 0.001,
        "naris": np.where((m.part == SKIN) & (m.elem != 1), m.uv[:, 0], -1.0),
        "fibre": xyz(x * 0.001, -s * 0.000081, z * 0.001),
        "edge": np.where(m.part == TONGUE, 0, m.driver[:, 0]) * 0.001,
        "keel": np.where(m.part <= FLANK, m.driver[:, 1], 0),
        "station": s * 0.001,
        "angle": angle,
        "latitude": abs(angle),
        "seed": rng.random(m.next_id)[m.elem],
        "spectacle": np.where(eye, m.driver[:, 1], 0),
    }
    # Cache each shingle's neutral axis and material distance from the root.
    unique, index = np.unique(m.elem, return_index=True)
    m.root = np.zeros(m.next_id, int)
    m.root[unique] = np.clip(np.rint(m.driver[index, 2]), 0, 1499)
    n = np.bincount(m.elem).clip(min=1)
    m.arm = np.array([np.bincount(m.elem, c) / n for c in m.local[:, [0, 2]].T])
    m.station = s
    m.lever = np.where(tile, s - m.root[m.elem], 0) * np.where(m.part <= FLANK, 0.91, 0.73)
    size = SIZE(s)
    m.x = m.local[:, 0] / size[:, 0]
    m.z = m.local[:, 2] / size[:, 1]
    return m


def build(ph, coil=0.0, rise=0.0, look=(0.0, 0.0), tongue=None, breath=None):
    """Cycle in place. coil, rise and extension 0..1, look in degrees (±40, ±25).

    For a crawl translate +Y by CRAWL_STRIDE per cycle. Enter the fixed
    spiral from phase zero. tongue=(extension, flick ±1) overrides the reflex.
    """
    m = rig()
    ph %= 1
    path, right, up, width, height, ky, kz = pose(ph, coil, rise, look, ph if breath is None else breath % 1)
    # The skin stretches, the overlapping plates slide. Compensate the local
    # metric of the bent section at each attachment, not at the free edge.
    strain = m.arm[0] * ky[m.root] + m.arm[1] * kz[m.root]
    s = np.clip(m.station - m.lever * (strain / (1 + strain))[m.elem], 0, 1500)
    i = np.minimum(s.astype(np.int32), 1499)
    t = s - i

    def at(a, u=t):
        return a[i] + u * (a[i + 1] - a[i])

    x, z = m.x * at(width), m.z * at(height)
    rigid = m.station <= 39
    x[rigid], z[rigid] = m.local[rigid, 0], m.local[rigid, 2]
    v = at(path, t[:, None]) + x[:, None] * at(right, t[:, None]) + z[:, None] * at(up, t[:, None])
    # A flick above the supporting coil has a shallower vertical sweep.
    limit = 1 - 0.6 * smooth(0.89, 1, coil) * smooth(0.16, 0, rise)
    v[m.tongue] = path[0] + _flick(m, ph, tongue, limit) @ np.stack(
        (right[0], np.cross(up[0], right[0]), up[0])
    )
    return surface(v * 0.001, m.f, m.part, m.elem, m.uv, m.tone, m.rest, shading=m.shading)
