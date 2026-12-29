//! Traces one frame into RGBA with straight (not premultiplied) alpha. Alpha is the share
//! of the samples of a pixel that hit the slug. The color is the mean of those samples
//! only, so no background color can mix into the outline.

use crate::{
    beads::{Bead, Beads},
    body::{Body, Mesh},
    light::Env,
    motion::*,
    skin::Skin,
    util::*,
};
use symplect3d::{
    camera::Camera,
    color::{linear_to_srgb, tonemap_agx, triangular_dither},
    refraction::ClearMedium,
};

/// The camera stands still for the whole shot, so that others can match it.
pub const CAMERA_TARGET: Vec3 = Vec3::new(7.5, 10.0, -3.3);
pub const CAMERA_AZIMUTH_DEG: f32 = 24.0;
pub const CAMERA_ELEVATION_DEG: f32 = 14.0;
pub const CAMERA_DISTANCE: f32 = 170.0;
pub const VERTICAL_FOV_DEG: f32 = 21.0;
const EXPOSURE: f32 = 1.18;
/// Transparent pixels this close to the slug take its color, so that video codecs and
/// scalers that filter color across the outline find no black there.
const BLEED: usize = 12;

pub fn camera_position() -> Vec3 {
    let (a, e) = (
        CAMERA_AZIMUTH_DEG.to_radians(),
        CAMERA_ELEVATION_DEG.to_radians(),
    );
    CAMERA_TARGET + vec3(a.sin() * e.cos(), e.sin(), a.cos() * e.cos()) * CAMERA_DISTANCE
}

pub fn camera() -> Camera {
    Camera::look_at(camera_position(), CAMERA_TARGET, Vec3::Y, VERTICAL_FOV_DEG)
}

/// Pixel coordinates of a point in front of the camera.
pub fn project(cam: &Camera, p: Vec3, width: u32, height: u32) -> Vec2 {
    let d = p - cam.position;
    let z = d.dot(cam.forward);
    let scale = height as f32 / (2.0 * cam.tan_half_fov);
    vec2(
        width as f32 * 0.5 + d.dot(cam.right) / z * scale,
        height as f32 * 0.5 - d.dot(cam.up) / z * scale,
    )
}

/// What does not change between frames.
pub struct World {
    pub motion: Motion,
    skin: Skin,
    env: Env,
}

impl World {
    pub fn new() -> Result<Self, &'static str> {
        Ok(Self {
            motion: Motion::new()?,
            skin: Skin::new()?,
            env: Env::new(),
        })
    }
}

struct Shot<'a> {
    world: &'a World,
    slug: Mesh,
    beads: Beads,
    /// Angle of one pixel.
    pixel: f32,
}

impl Shot<'_> {
    fn skin(&self, r: &Ray, t: f32, tri: u32) -> Vec3 {
        self.slug
            .shade(r, tri, self.pixel * t, &self.world.skin, &self.world.env)
    }

    /// What a ray sees that leaves a bead: the slug or the surroundings.
    fn beyond(&self, o: Vec3, d: Vec3, travelled: f32) -> Vec3 {
        let r = Ray {
            origin: o + d * 0.004,
            dir: d,
        };
        match self.slug.hit(&r, 200.0) {
            Some((_, tri)) => self.skin(&r, travelled, tri),
            None => self.world.env.get(d, 0.05),
        }
    }

    /// A bead: mirror outside, up to two reflections inside.
    fn bead(&self, r: &Ray, t: f32, bead: Bead) -> Vec3 {
        let env = &self.world.env;
        let water = ClearMedium::WATER;
        let p = r.origin + r.dir * t;
        let mut n = bead.normal(p);
        if n.dot(r.dir) > 0.0 {
            n = -n;
        }
        let split = water.split(r.dir, n);
        let mirror = env.get(split.reflected, 0.012);
        let mut color = mirror * split.reflectance;
        let mut power = 1.0 - split.reflectance;
        let Some(mut d) = split.refracted else {
            return color;
        };
        let mut o = p;
        for bounce in 0..3 {
            let q = Ray {
                origin: o + d * 0.002,
                dir: d,
            };
            let out = bead.exit(&q);
            // The skin that the bead sits on, seen through the water.
            if let Some((_, tri)) = self.slug.hit(&q, out.unwrap_or(6.0)) {
                return color + self.skin(&q, t, tri) * power * 1.08;
            }
            let Some(t2) = out else {
                return color + self.beyond(o, d, t) * power;
            };
            let at = q.origin + d * t2;
            let mut m = bead.normal(at);
            if m.dot(d) < 0.0 {
                m = -m;
            }
            let e = water.split(d, m);
            if let Some(leave) = e.refracted {
                let k = if bounce == 2 {
                    1.0
                } else {
                    1.0 - e.reflectance
                };
                color += self.beyond(at, leave, t) * power * k;
                power *= 1.0 - k;
                if power < 0.05 {
                    break;
                }
            }
            o = at;
            d = e.reflected;
        }
        color + env.get(vec3(d.x, d.y.abs(), d.z), 0.2) * power * 0.6
    }

    /// Radiance of the slug along a camera ray, or `None` if the ray misses it.
    fn sample(&self, r: &Ray) -> Option<Vec3> {
        let (t, tri) = self.slug.hit(r, 10_000.0)?;
        let c = match self.beads.hit(r, t) {
            Some((at, bead)) => self.bead(r, at, bead),
            None => self.skin(r, t, tri),
        };
        // Single very bright paths would sparkle from frame to frame.
        Some(c.min(Vec3::splat(12.0)).max(Vec3::ZERO))
    }
}

/// Places of the samples in a pixel: a lattice with `n` different columns and rows, so
/// that edges near the horizontal and near the vertical both get `n` steps of alpha.
fn pattern(n: u32) -> Vec<(f32, f32)> {
    let coprime = |s: u32| {
        let (mut a, mut b) = (s, n);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a == 1
    };
    let step = (1..n.max(2))
        .filter(|&s| coprime(s))
        .min_by_key(|&s| (s as i32 - (n as f32 * 0.36).round() as i32).abs())
        .unwrap_or(1);
    (0..n)
        .map(|i| {
            (
                (i as f32 + 0.5) / n as f32,
                ((i * step % n) as f32 + 0.5) / n as f32,
            )
        })
        .collect()
}

/// Renders a frame as rows of RGBA bytes.
pub fn frame(
    world: &World,
    frame: u32,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<Vec<u8>, &'static str> {
    let body = Body::new(&world.motion, frame as f32 / FPS as f32);
    let cam = camera();
    let shot = Shot {
        world,
        slug: Mesh::new(&body, &world.skin, &world.env)?,
        beads: Beads::new(&body)?,
        pixel: 2.0 * cam.tan_half_fov / height as f32,
    };
    // Only pixels around the slug can hit it.
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for &p in shot.slug.positions() {
        let q = project(&cam, p, width, height);
        lo = lo.min(q);
        hi = hi.max(q);
    }
    let offsets = pattern(samples);
    let (w, h) = (width as usize, height as usize);
    let mut rgba = vec![0u8; w * h * 4];
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            if (y as f32) < lo.y - 2.0 || y as f32 > hi.y + 2.0 {
                return;
            }
            let first = (lo.x - 2.0).max(0.0) as usize;
            let end = ((hi.x + 3.0).max(0.0) as usize).min(w);
            for x in first..end {
                let (mut sum, mut hits) = (Vec3::ZERO, 0u32);
                for &jitter in &offsets {
                    let ray = cam.ray(x as u32, y as u32, width, height, jitter);
                    if let Some(c) = shot.sample(&ray) {
                        sum += c;
                        hits += 1;
                    }
                }
                if hits == 0 {
                    continue;
                }
                let mut c = sum / hits as f32 * EXPOSURE;
                let l = lum(c);
                c = Vec3::splat(l).lerp(c, 1.10);
                let s = linear_to_srgb(tonemap_agx(c.max(Vec3::ZERO)));
                let grain = triangular_dither(x as u32, y as u32, frame) * 0.8 / 255.0;
                let out = &mut row[x * 4..x * 4 + 4];
                for (o, v) in out.iter_mut().zip(s.to_array()) {
                    *o = ((v + grain).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                out[3] = ((hits * 255 + samples / 2) / samples) as u8;
            }
        });
    bleed(&mut rgba, w, h);
    Ok(rgba)
}

/// Grows the color of the slug into the transparent pixels around it. Their alpha stays 0.
fn bleed(rgba: &mut [u8], w: usize, h: usize) {
    let mut known: Vec<bool> = rgba.chunks_exact(4).map(|p| p[3] > 0).collect();
    let mut front: Vec<usize> = (0..w * h).filter(|&i| known[i]).collect();
    for _ in 0..BLEED {
        let around = |i: usize| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            (-1..=1)
                .flat_map(move |b| (-1..=1).map(move |a| (x + a, y + b)))
                .filter(move |&(a, b)| a >= 0 && b >= 0 && a < w as isize && b < h as isize)
                .map(move |(a, b)| b as usize * w + a as usize)
        };
        let mut next: Vec<usize> = front
            .iter()
            .flat_map(|&i| around(i))
            .filter(|&i| !known[i])
            .collect();
        next.sort_unstable();
        next.dedup();
        for &i in &next {
            let (mut sum, mut count) = ([0u32; 3], 0u32);
            for j in around(i).filter(|&j| known[j]) {
                for (s, v) in sum.iter_mut().zip(&rgba[j * 4..j * 4 + 3]) {
                    *s += u32::from(*v);
                }
                count += 1;
            }
            for (c, s) in sum.iter().enumerate() {
                rgba[i * 4 + c] = ((s + count / 2) / count.max(1)) as u8;
            }
        }
        for &i in &next {
            known[i] = true;
        }
        front = next;
    }
}
