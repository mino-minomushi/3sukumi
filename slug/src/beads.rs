//! Beads of water on the back. They only show where the slug lies behind them, so they
//! never change the outline in the alpha channel.

use crate::{body::Body, motion::half_width, util::*};
use symplect3d::bvh::Bvh;

/// A flattened ball of water: radius `b` around `axis`, half thickness `a` along it.
#[derive(Clone, Copy)]
pub struct Bead {
    c: Vec3,
    axis: Vec3,
    a: f32,
    b: f32,
}

impl Bead {
    /// Distances where the ray enters and leaves.
    fn hit(&self, r: &Ray) -> Option<(f32, f32)> {
        let k = self.b / self.a - 1.0;
        let stretch = |p: Vec3| p + self.axis * (p.dot(self.axis) * k);
        let (o, d) = (stretch(r.origin - self.c), stretch(r.dir));
        let (a, b, c) = (
            d.length_squared(),
            o.dot(d),
            o.length_squared() - self.b * self.b,
        );
        let disc = b * b - a * c;
        (disc > 0.0).then(|| ((-b - disc.sqrt()) / a, (-b + disc.sqrt()) / a))
    }

    /// Normal that points out of the water.
    pub fn normal(&self, p: Vec3) -> Vec3 {
        let q = p - self.c;
        let k = self.b / self.a;
        (q + self.axis * (q.dot(self.axis) * (k * k - 1.0))).normalize_or(Vec3::Y)
    }
}

pub struct Beads {
    list: Vec<Bead>,
    tree: Bvh,
}

impl Beads {
    pub fn new(body: &Body) -> Result<Self, &'static str> {
        let t = body.t;
        let mut list = Vec::new();
        for i in 0..110u32 {
            // Each bead lives, slides down when it is heavy, and comes back elsewhere.
            let q = |k: u32| rand(i * 41 + k + 5000);
            let period = 9.0 + 14.0 * q(0);
            let clock = t / period + q(1);
            let (cycle, x) = (clock.floor() as u32, clock.fract());
            let q = |k: u32| rand(i * 41 + k + 6000 + cycle * 7717);
            let u = 0.16 + 0.77 * q(2);
            let side = if q(3) < 0.55 { 1.0 } else { -1.0 };
            let size = 0.24 + 0.80 * q(4).powf(2.2);
            let heavy = smooth(0.5, 0.8, size);
            // Stick and slip.
            let go = smooth(0.35, 1.0, x) * heavy;
            let go = go - 0.035 * heavy * (go * 30.0).sin();
            let top = 0.97 - 0.42 * q(5);
            let at = mix(top, 0.44, go * 0.98);
            let grow = smooth(0.0, 0.10, x) * smooth(1.0, 0.955, x);
            let r = size * grow * mix(0.6, 1.0, sat(half_width(u) / 4.0));
            if r < 0.06 {
                continue;
            }
            let (p, n) = body.surface(u - 0.02 * go, side * (1.0 - at));
            let flat = mix(0.80, 0.60, size);
            list.push(Bead {
                c: p + n * (0.10 + r * flat * 0.30),
                axis: n,
                a: r * flat,
                b: r,
            });
        }
        let boxes: Vec<Aabb> = list
            .iter()
            .map(|b| {
                let e = Vec3::splat(b.a.max(b.b));
                Aabb {
                    min: b.c - e,
                    max: b.c + e,
                }
            })
            .collect();
        let tree = Bvh::new(&boxes).map_err(|_| "cannot build the bead tree")?;
        Ok(Self { list, tree })
    }

    /// The first bead that the ray enters before `far`.
    pub fn hit(&self, r: &Ray, far: f32) -> Option<(f32, Bead)> {
        self.tree
            .closest(r, far, |i, _| {
                self.list[i as usize].hit(r).and_then(|(a, b)| {
                    if a > 0.002 {
                        Some(a)
                    } else if b > 0.002 {
                        Some(b)
                    } else {
                        None
                    }
                })
            })
            .map(|(t, i)| (t, self.list[i as usize]))
    }
}

impl Bead {
    /// Distance to the way out for a ray inside the bead.
    pub fn exit(&self, r: &Ray) -> Option<f32> {
        self.hit(r).map(|h| h.1)
    }
}
