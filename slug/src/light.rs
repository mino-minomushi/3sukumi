//! The light around the slug. It lights the body and shows in the wet skin, but it is
//! never drawn behind the body: pixels that miss the slug stay transparent.

use crate::util::*;

/// A soft light far away: direction towards it, radiance and angular radius in radians.
#[derive(Clone, Copy)]
pub struct Lamp {
    pub dir: Vec3,
    pub color: Vec3,
    pub width: f32,
}

/// Main light: up, to the left and a little in front of the slug.
pub fn key() -> Lamp {
    Lamp {
        dir: vec3(-0.50, 0.74, 0.30).normalize(),
        color: vec3(19.0, 18.0, 16.4),
        width: 0.18,
    }
}

/// Rim light from behind on the right. It draws the outline and shines through thin parts.
pub fn rim() -> Lamp {
    Lamp {
        dir: vec3(0.38, 0.52, -0.76).normalize(),
        color: vec3(9.0, 9.8, 11.0),
        width: 0.20,
    }
}

const EW: usize = 1024;
const EH: usize = 512;

pub struct Env {
    map: Tex,
    soft: Tex,
}

impl Env {
    pub fn new() -> Self {
        // Small bright gaps in the surroundings, which the mucus mirrors as glints:
        // longitude, latitude, radius, strength.
        let spots: Vec<(f32, f32, f32, f32)> = (0..90u32)
            .map(|i| {
                let r = |k| rand(4000 + i * 11 + k);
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
        // A pale overcast sky over a dim, neutral surrounding.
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
        // Below the horizon: a dim, warm ground.
        c.lerp(vec3(0.060, 0.048, 0.036), smooth(0.02, -0.12, lat))
    }

    /// Broad light without the two lamps, for the baked irradiance.
    pub fn soft(&self, d: Vec3) -> Vec3 {
        let u = d.x.atan2(-d.z) / TAU + 0.5;
        let v = 0.5 - d.y.clamp(-1.0, 1.0).asin() / PI;
        self.soft.get(u, v, 1.5).truncate()
    }

    /// Radiance from direction `d` averaged over a lobe of about `blur` radians.
    pub fn get(&self, d: Vec3, blur: f32) -> Vec3 {
        let lon = d.x.atan2(-d.z);
        let lat = d.y.clamp(-1.0, 1.0).asin();
        let lod = (blur * EW as f32 / TAU).max(1.0).log2();
        self.map
            .get(lon / TAU + 0.5, 0.5 - lat / PI, lod)
            .truncate()
    }
}
