"""Parametric patches shared by fish and insect. Coordinates in metres."""

from functools import lru_cache
import numpy as np

TAU = 2 * np.pi


def smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-20)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def pair(u, v):
    return np.stack(np.broadcast_arrays(u, v), -1)


def polar(axis):
    """Two tangent axes such that cross(a,b) = axis."""
    axis = unit(np.asarray(axis, dtype=float))
    a = np.cross((0.0, 0.0, 1.0) if abs(axis[2]) < 0.92 else (0.0, 1.0, 0.0), axis)
    return unit(a), np.cross(axis, unit(a))


@lru_cache(None)
def grid(n, m, wrap):
    i = np.arange(n - 1)[:, None] * m
    j = np.arange(m if wrap else m - 1)[None, :]
    a = i + j
    b = i + (j + 1) % m
    return np.stack((a, a + m, b + m, a, b + m, b), -1).reshape(-1, 3)


class Mesh:
    """Build in rest space once. Never remesh or resort elements during a stroke."""

    def __init__(self):
        self.chunks = []
        self.faces = []
        self.n = 0

    def add(self, points, faces, part, tone=0, uv=(0.0, 0.0), driver=(0.0, 0.0, 0.0), elem=None):
        shape = points.shape[:-1]
        if elem is None:
            elem = len(self.chunks) + 1
        columns = [points.reshape(-1, 3)]
        for value, width in ((part, 1), (elem, 1), (tone, 1), (uv, 2), (driver, 3)):
            data = np.broadcast_to(value, shape + (() if width == 1 else (width,)))
            columns.append(data.reshape(-1, width))
        self.chunks.append(np.concatenate(columns, axis=1))
        self.faces.append(faces + self.n)
        self.n += points.size // 3
        return elem

    def patch(self, p, part, tone, uv, driver=(0.0, 0.0, 0.0), wrap=False, flip=False, elem=None):
        f = grid(*p.shape[:2], wrap)
        return self.add(p, f[:, ::-1] if flip else f, part, tone, uv, driver, elem)

    def bulb(
        self, centre, radii, part, tone, axis=(0, 0, 1), nu=12, nv=18, driver=(0.0, 0.0, 0.0), elem=None
    ):
        """Ellipsoid, polar u=0 points out of a socket."""
        axis = unit(np.asarray(axis, float))
        a, b = polar(axis)
        u, v = np.meshgrid(np.linspace(0.001, 0.999, nu), np.arange(nv) / nv, indexing="ij")
        r = np.sin(u * np.pi)
        p = xyz(r * np.cos(TAU * v), r * np.sin(TAU * v), np.cos(u * np.pi)) * radii
        return self.patch(
            centre + p @ np.stack([a, b, axis]), part, tone, pair(u, v), driver, True, elem=elem
        )

    def tube(self, path, radius, part, tone, n=6, driver=(0.0, 0.0, 0.0), elem=None, guide=None):
        """Transport one normal along the path to keep tapered spines from twisting."""
        path = np.array(path, float)
        t = unit(np.gradient(path, axis=0))
        a = np.empty_like(t)
        a[0] = polar(t[0])[0] if guide is None else unit(np.cross(t[0], guide))
        for i in range(1, len(t)):
            a[i] = unit(a[i - 1] - t[i] * np.dot(a[i - 1], t[i]))
        b = np.cross(t, a)
        u, v = np.meshgrid(np.linspace(0, 1, len(path)), np.arange(n) / n, indexing="ij")
        r = np.broadcast_to(radius, (len(path),))[:, None, None]
        p = path[:, None] + r * (
            a[:, None] * np.cos(TAU * v)[..., None] + b[:, None] * np.sin(TAU * v)[..., None]
        )
        return self.patch(p, part, tone, pair(u, v), driver, True, True, elem=elem)

    def finish(self):
        data = np.concatenate(self.chunks)
        self.rest = data[:, :3].copy()
        self.f = np.concatenate(self.faces).astype("i4")
        self.part, self.elem, self.tone = data[:, 3:6].astype("i4").T.copy()
        self.uv = data[:, 6:8].copy()
        self.driver = data[:, 8:11].copy()
        del self.chunks, self.faces
        return self
