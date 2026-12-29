//! Small math helpers and a texture with mip levels. Lengths are in mm.

pub use rayon::prelude::*;
pub use std::f32::consts::{PI, TAU};
pub use symplect3d::glam::{vec2, vec3, Vec2, Vec3, Vec4};
pub use symplect3d::math::{fbm3, hash_u32, value_noise2, value_noise3, Aabb, Ray};

pub fn sat(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

pub fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = sat((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}

pub fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

/// A fixed pseudo-random number in [0, 1) for an index.
pub fn rand(i: u32) -> f32 {
    (hash_u32(i.wrapping_mul(0x9E37_79B1) ^ 0x51ab) >> 8) as f32 / 16_777_216.0
}

pub fn lum(c: Vec3) -> f32 {
    c.dot(vec3(0.2126, 0.7152, 0.0722))
}

pub fn n2(x: f32, y: f32) -> f32 {
    value_noise2(vec2(x, y))
}

/// Smooth curve through points with increasing `x`.
pub fn table(p: &[(f32, f32)], x: f32) -> f32 {
    let i = p.partition_point(|a| a.0 <= x).clamp(1, p.len() - 1);
    let (a, b) = (p[i - 1], p[i]);
    let d = b.0 - a.0;
    let t = sat((x - a.0) / d);
    let slope = |k: usize| {
        let (l, r) = (p[k.saturating_sub(1)], p[(k + 1).min(p.len() - 1)]);
        (r.1 - l.1) / (r.0 - l.0)
    };
    let (m, n) = (slope(i - 1) * d, slope(i) * d);
    let (t2, t3) = (t * t, t * t * t);
    a.1 * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m * (t3 - 2.0 * t2 + t)
        + b.1 * (3.0 * t2 - 2.0 * t3)
        + n * (t3 - t2)
}

/// Texture of four channels with box-filtered mip levels. `x` can wrap.
pub struct Tex {
    levels: Vec<(usize, usize, Vec<Vec4>)>,
    wrap: bool,
}

impl Tex {
    pub fn new(w: usize, h: usize, wrap: bool, f: impl Fn(usize, usize) -> Vec4 + Sync) -> Self {
        let base: Vec<Vec4> = (0..w * h)
            .into_par_iter()
            .map(|i| f(i % w, i / w))
            .collect();
        let mut levels = vec![(w, h, base)];
        loop {
            let (w, h, v) = &levels[levels.len() - 1];
            let (w, h) = (*w, *h);
            if w < 8 || h < 8 {
                break;
            }
            let (a, b) = (w / 2, h / 2);
            let next = (0..a * b)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % a * 2, i / a * 2);
                    (v[y * w + x] + v[y * w + x + 1] + v[(y + 1) * w + x] + v[(y + 1) * w + x + 1])
                        * 0.25
                })
                .collect();
            levels.push((a, b, next));
        }
        Self { levels, wrap }
    }

    fn bilinear(&self, l: usize, u: f32, v: f32) -> Vec4 {
        let (w, h, d) = &self.levels[l];
        let (w, h) = (*w, *h);
        let x = u * w as f32 - 0.5;
        let y = (v * h as f32 - 0.5).clamp(0.0, h as f32 - 1.0);
        let (fx, fy) = (x - x.floor(), y.fract());
        let ix = |i: i32| {
            if self.wrap {
                i.rem_euclid(w as i32) as usize
            } else {
                i.clamp(0, w as i32 - 1) as usize
            }
        };
        let (a, b) = (ix(x.floor() as i32), ix(x.floor() as i32 + 1));
        let (r, s) = (y as usize, (y as usize + 1).min(h - 1));
        d[r * w + a]
            .lerp(d[r * w + b], fx)
            .lerp(d[s * w + a].lerp(d[s * w + b], fx), fy)
    }

    /// `lod` 0 is the base level.
    pub fn get(&self, u: f32, v: f32, lod: f32) -> Vec4 {
        let l = lod.clamp(0.0, self.levels.len() as f32 - 1.001);
        let i = l as usize;
        let a = self.bilinear(i, u, v);
        if l.fract() < 0.01 {
            return a;
        }
        a.lerp(self.bilinear(i + 1, u, v), l.fract())
    }
}
