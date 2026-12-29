//! Shared `3sukumi` lighting environment matching `slug/src/light.rs` 1:1.

use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use symplect3d::{
    glam::{vec2, vec3, Vec3, Vec4},
    math::{fbm3, hash_u32},
};

#[derive(Clone, Copy)]
pub struct Lamp {
    pub dir: Vec3,
    pub color: Vec3,
    pub width: f32,
}

pub fn key() -> Lamp {
    Lamp {
        dir: vec3(-0.50, 0.74, 0.30).normalize(),
        color: vec3(19.0, 18.0, 16.4),
        width: 0.18,
    }
}

pub fn rim() -> Lamp {
    Lamp {
        dir: vec3(0.38, 0.52, -0.76).normalize(),
        color: vec3(9.0, 9.8, 11.0),
        width: 0.20,
    }
}

fn sat(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = sat((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

pub fn rand_u32(i: u32) -> f32 {
    (hash_u32(i.wrapping_mul(0x9E37_79B1) ^ 0x51ab) >> 8) as f32 / 16_777_216.0
}

pub fn lum(c: Vec3) -> f32 {
    c.dot(vec3(0.2126, 0.7152, 0.0722))
}

const EW: usize = 1024;
const EH: usize = 512;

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
            let (cw, ch, v) = &levels[levels.len() - 1];
            let (cw, ch) = (*cw, *ch);
            if cw < 8 || ch < 8 {
                break;
            }
            let (a, b) = (cw / 2, ch / 2);
            let next = (0..a * b)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % a * 2, i / a * 2);
                    (v[y * cw + x]
                        + v[y * cw + x + 1]
                        + v[(y + 1) * cw + x]
                        + v[(y + 1) * cw + x + 1])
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

pub struct Env {
    map: Tex,
    soft: Tex,
}

impl Env {
    pub fn new() -> Self {
        let spots: Vec<(f32, f32, f32, f32)> = (0..90u32)
            .map(|i| {
                let r = |k| rand_u32(4000 + i * 11 + k);
                (
                    (r(0) * 2.0 - 1.0) * PI,
                    0.05 + 0.85 * r(1).powf(1.4),
                    0.012 + 0.022 * r(2),
                    0.15 + 1.5 * r(3).powi(3),
                )
            })
            .collect();
        let dir = |x: usize, y: usize, w: usize, h: usize| {
            let lon = ((x as f32 + 0.5) / w as f32 - 0.5) * TAU;
            let lat = (0.5 - (y as f32 + 0.5) / h as f32) * PI;
            (lon, lat)
        };
        let map = Tex::new(EW, EH, true, |x, y| {
            let (lon, lat) = dir(x, y, EW, EH);
            Self::sky(lon, lat, &spots, 1.0).extend(0.0)
        });
        let soft = Tex::new(128, 64, true, |x, y| {
            let (lon, lat) = dir(x, y, 128, 64);
            Self::sky(lon, lat, &[], 0.0).extend(0.0)
        });
        Self { map, soft }
    }

    fn sky(lon: f32, lat: f32, spots: &[(f32, f32, f32, f32)], lamps: f32) -> Vec3 {
        let d = vec3(lon.sin() * lat.cos(), lat.sin(), -lon.cos() * lat.cos());
        let cloud = fbm3(d * 2.4 + vec3(3.1, 0.2, 7.7), 4);
        let around = vec3(0.150, 0.160, 0.150) * (0.55 + 0.9 * cloud);
        let above = vec3(0.72, 0.78, 0.88) * (0.65 + 0.7 * cloud);
        let mut c = around.lerp(above, smooth(0.10, 0.85, d.y));
        for lamp in [key(), rim()] {
            c += lamp.color * lamps * bell(d.angle_between(lamp.dir) / lamp.width);
        }
        c += vec3(1.0, 0.97, 0.92) * 0.7 * bell(d.angle_between(key().dir) / 0.60);
        for &(a, b, r, s) in spots {
            let dl = (lon - a + PI).rem_euclid(TAU) - PI;
            let q = vec2(dl * lat.cos(), lat - b).length() / r;
            if q < 1.3 {
                c += vec3(0.95, 1.0, 0.97) * s * smooth(1.2, 0.8, q);
            }
        }
        c.lerp(vec3(0.060, 0.048, 0.036), smooth(0.02, -0.12, lat))
    }

    pub fn soft(&self, d: Vec3) -> Vec3 {
        let u = d.x.atan2(-d.z) / TAU + 0.5;
        let v = 0.5 - d.y.clamp(-1.0, 1.0).asin() / PI;
        self.soft.get(u, v, 1.5).truncate()
    }

    pub fn get(&self, d: Vec3, blur: f32) -> Vec3 {
        let lon = d.x.atan2(-d.z);
        let lat = d.y.clamp(-1.0, 1.0).asin();
        let lod = (blur * EW as f32 / TAU).max(1.0).log2();
        self.map
            .get(lon / TAU + 0.5, 0.5 - lat / PI, lod)
            .truncate()
    }
}
