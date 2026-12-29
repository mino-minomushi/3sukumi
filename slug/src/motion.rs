//! How the slug crawls. The gait comes from the pedal-wave solver of symplect3d, which
//! works in SI units. The rest of this crate uses mm.

use crate::util::*;
use symplect3d::slug::{Slug, SlugParams};

/// Length of the body in mm.
pub const LEN: f32 = 62.0;
pub const FPS: u32 = 24;
pub const SECONDS: f32 = 15.0;
pub const FRAMES: u32 = 360;
/// The shot steps the solver at this share of its natural pace, so that the slug stays
/// in the picture for the whole shot.
const RATE: f32 = 0.42;
const HZ: usize = 96;
/// Steps before the first frame, so that a path longer than the body lies behind the head.
const PRE: usize = HZ * 36;
const SEGMENTS: usize = 240;

struct State {
    head: Vec2,
    distance: f32,
    shift: Vec<f32>,
}

pub struct Motion {
    data: Vec<State>,
}

impl Motion {
    pub fn new() -> Result<Self, &'static str> {
        let params = SlugParams {
            length: LEN * 0.001,
            width: 0.011,
            segments: SEGMENTS,
            contraction: 0.66,
            duty: 0.412,
            wavelength: 0.0155,
            wave_speed: 0.034,
            viscosity: 0.31,
            yield_stress: 620.0,
            ..SlugParams::GARDEN
        };
        let ground = |_: Vec2| 0.0;
        // A gently winding path.
        let heading = |s: f32| 0.17 * (58.0 * s + 0.5).sin() + 0.07 * (131.0 * s).sin();
        let mut slug = Slug::new(params, vec2(-0.02, 0.0), ground, heading)?;
        let mut data = Vec::new();
        for _ in 0..PRE + (SECONDS as usize + 2) * HZ {
            slug.step(RATE / HZ as f32, ground, heading)?;
            let head = slug.head();
            let shift = slug
                .segments()
                .enumerate()
                .map(|(i, s)| s as f32 * 1000.0 - (i as f32 + 0.5) * LEN / SEGMENTS as f32)
                .collect();
            data.push(State {
                head: vec2(head.x, head.z) * 1000.0,
                distance: slug.distance() as f32 * 1000.0,
                shift,
            });
        }
        // The origin lies on the ground, in the middle of the way that the body sweeps.
        let tail_start = data[PRE].head.x - LEN;
        let head_end = data[PRE + SECONDS as usize * HZ].head.x;
        let origin = vec2(
            0.5 * (tail_start + head_end),
            data[PRE + SECONDS as usize * HZ / 2].head.y,
        );
        for d in &mut data {
            d.head -= origin;
        }
        Ok(Self { data })
    }

    fn time(&self, t: f32) -> (usize, f32) {
        let u = (t * HZ as f32 + PRE as f32).clamp(0.0, (self.data.len() - 2) as f32);
        (u as usize, u.fract())
    }

    /// Position of the head on the ground: `x` and `z` in mm.
    pub fn head(&self, t: f32) -> Vec2 {
        let (i, f) = self.time(t);
        self.data[i].head.lerp(self.data[i + 1].head, f)
    }

    /// Distance that the head has covered.
    pub fn arc(&self, t: f32) -> f32 {
        let (i, f) = self.time(t);
        mix(self.data[i].distance, self.data[i + 1].distance, f)
    }

    /// Point of the path at an arc length, straight on beyond both ends.
    pub fn at(&self, s: f32) -> Vec2 {
        let i = self
            .data
            .partition_point(|n| n.distance < s)
            .clamp(1, self.data.len() - 1);
        let j = (0..i)
            .rev()
            .find(|&j| self.data[i].distance - self.data[j].distance > 0.05)
            .unwrap_or(0);
        let (a, b) = (&self.data[j], &self.data[i]);
        if b.distance - a.distance < 1e-4 {
            return b.head + vec2(s - b.distance, 0.0);
        }
        a.head + (b.head - a.head) * ((s - a.distance) / (b.distance - a.distance))
    }

    /// How far the pedal wave has pushed the body at `u`, from the tail at 0 to the
    /// snout at 1, away from its resting place.
    pub fn shift(&self, t: f32, u: f32) -> f32 {
        let (i, f) = self.time(t);
        let x = (u * SEGMENTS as f32 - 0.5).clamp(0.0, SEGMENTS as f32 - 1.001);
        let k = x as usize;
        let val = |d: &State| mix(d.shift[k], d.shift[k + 1], x.fract());
        mix(val(&self.data[i]), val(&self.data[i + 1]), f)
    }
}

/// Half width of the body at `u`.
pub fn half_width(u: f32) -> f32 {
    table(
        &[
            (0.0, 0.0),
            (0.012, 0.42),
            (0.05, 0.95),
            (0.13, 1.85),
            (0.25, 3.0),
            (0.38, 4.15),
            (0.5, 4.9),
            (0.62, 5.15),
            (0.74, 4.95),
            (0.84, 4.15),
            (0.905, 3.45),
            (0.95, 3.05),
            (0.975, 2.6),
            (0.991, 1.75),
            (1.0, 0.0),
        ],
        u,
    )
    .max(0.0)
}

/// Height of the body at `u`.
pub fn height(u: f32) -> f32 {
    table(
        &[
            (0.0, 0.35),
            (0.012, 0.75),
            (0.05, 1.3),
            (0.13, 2.4),
            (0.25, 4.1),
            (0.38, 5.9),
            (0.5, 7.2),
            (0.62, 7.9),
            (0.74, 7.8),
            (0.84, 6.7),
            (0.905, 5.5),
            (0.95, 4.75),
            (0.975, 4.1),
            (0.991, 3.2),
            (1.0, 1.7),
        ],
        u,
    )
}
