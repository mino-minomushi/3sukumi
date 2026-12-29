//! The skin: cross section of the body, tubercles, mantle ridges, colors and tissue.

use crate::{motion::*, util::*};
use symplect3d::subsurface::{Layer, Subsurface};

pub const TW: usize = 2304;
const TH: usize = 1024;

/// Half of a cross section: offset to the side and height at `q`, from below the ground
/// at 0 to the ridge at 1. The skirt rounds out over the ground and dips below it.
pub fn profile(u: f32, q: f32, wave: f32) -> Vec2 {
    let (w, h) = (half_width(u) * (1.0 + 0.035 * wave), height(u));
    let k = sat(w / 2.2) * (1.0 - 0.75 * smooth(0.955, 0.99, u));
    let f = 0.75 * k * (1.0 + 0.75 * wave);
    let pts = [
        (0.92 * w, -0.35),
        (w + 0.12 * f, -0.02),
        (w + 0.52 * f, 0.18 * k),
        (w + 0.60 * f, 0.48 * k),
        (w + 0.26 * f, 0.78 * k),
        (0.98 * w, 1.05 * k),
        (w + 0.04 * k, 1.50 * k + 0.05 * h),
        (1.01 * w, 0.36 * h + 0.6 * k),
        (0.93 * w, 0.58 * h + 0.3 * k),
        (0.755 * w, 0.775 * h + 0.1 * k),
        (0.50 * w, 0.92 * h),
        (0.225 * w, 0.985 * h),
        (0.0, h),
    ];
    let x = q.clamp(0.0, 1.0) * 12.0;
    let i = (x as usize).min(11);
    let t = x - i as f32;
    let at = |j: i32| {
        if j > 12 {
            let p = pts[(24 - j) as usize];
            vec2(-p.0, p.1)
        } else {
            let p = pts[j.max(0) as usize];
            vec2(p.0, p.1)
        }
    };
    let i = i as i32;
    let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
    0.5 * (2.0 * b
        + (c - a) * t
        + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
        + (3.0 * b - a - 3.0 * c + d) * t * t * t)
}

/// Distance to the rim of the mantle, 1 on the rim.
pub fn mantle(u: f32, q: f32) -> f32 {
    let (a, b) = (((u - 0.735) / 0.137).abs(), ((1.0 - q) / 0.56).abs());
    (a.powf(2.3) + b.powf(2.3)).powf(1.0 / 2.3)
}

pub fn mantle_lift(u: f32, q: f32) -> f32 {
    let e = mantle(u, q);
    0.42 * smooth(1.05, 0.90, e) - 0.10 * bell((e - 1.09) / 0.05)
}

/// Nearest and second nearest distance to jittered points, and the id of the nearest.
fn cells(p: Vec2) -> (f32, f32, u32) {
    let c = p.floor();
    let (mut a, mut b, mut id) = (9f32, 9f32, 0);
    for j in -1..=1 {
        for i in -1..=1 {
            let g = c + vec2(i as f32, j as f32);
            let h = hash_u32(
                (g.x as i32 as u32).wrapping_mul(7919) ^ (g.y as i32 as u32).wrapping_mul(104_729),
            );
            let o = vec2((h & 0xffff) as f32, (h >> 16) as f32) / 65536.0;
            let d = (g + Vec2::splat(0.12) + o * 0.76 - p).length();
            if d < a {
                b = a;
                a = d;
                id = h;
            } else if d < b {
                b = d;
            }
        }
    }
    (a, b, id)
}

/// Height of the fine relief at a texel, and what decides its color.
struct Shape {
    height: f32,
    dome: f32,
    ridge: f32,
    mantle: f32,
    fringe: f32,
    head: f32,
    pore: f32,
    id: u32,
}

pub struct Skin {
    pub relief: Tex,
    pub color: Tex,
    pub tissue: Subsurface,
}

impl Skin {
    pub fn new() -> Result<Self, &'static str> {
        // Lateral arc length of each row of the texture, so the pattern keeps its size.
        let arc: Vec<Vec<f32>> = (0..TW)
            .into_par_iter()
            .map(|i| {
                let u = (i as f32 + 0.5) / TW as f32;
                let mut l = vec![0.0; TH / 2 + 1];
                for j in (0..TH / 2).rev() {
                    let q = |j: usize| profile(u, j as f32 / (TH / 2) as f32, 0.0);
                    l[j] = l[j + 1] + (q(j) - q(j + 1)).length();
                }
                l
            })
            .collect();
        // Position along the body, height on the section, side and lateral arc length.
        let place = |x: usize, y: usize| {
            let u = (x as f32 + 0.5) / TW as f32;
            let v = (y as f32 + 0.5) / TH as f32 * 2.0 - 1.0;
            let q = 1.0 - v.abs();
            let j = q * (TH / 2) as f32;
            let k = (j as usize).min(TH / 2 - 1);
            let l = mix(arc[x][k], arc[x][k + 1], j - k as f32);
            (u, q, v.signum(), l * v.signum())
        };
        let shape = |x: usize, y: usize| {
            let (u, q, side, l) = place(x, y);
            let s = u * LEN;
            let man = smooth(1.02, 0.96, mantle(u, q));
            let fringe = smooth(0.43, 0.37, q) * smooth(0.992, 0.965, u);
            let head = smooth(0.865, 0.90, u) * (1.0 - man);
            // Long tubercles in rows on the back, finer ones on the head.
            let size = mix(1.0, 0.55, head) * (0.55 + 0.45 * sat(half_width(u) / 3.0));
            let warp = vec2(
                n2(s * 0.5, l * 0.7) - 0.5,
                n2(s * 0.5 + 40.0, l * 0.7) - 0.5,
            );
            let (a, b, id) =
                cells(vec2(s / (2.7 * size), l / (0.62 * size)) + warp * vec2(1.5, 1.7));
            let dome = smooth(-0.10, 0.62, b - a) * (1.0 - 0.30 * a * a);
            let tubercle =
                0.20 * size * (1.0 - 0.62 * head) * dome * (0.8 + 0.4 * (id & 255) as f32 / 255.0);
            // Fine ridges of the mantle run around one point like a fingerprint.
            let c = vec2(s - 43.6, l - 1.8);
            let d = c.length() + 1.1 * (n2(s * 0.35, l * 0.35) - 0.5) + 0.35 * n2(s * 1.4, l * 1.4);
            let ridge = 0.5 + 0.5 * (d * TAU / 0.47).sin();
            let man_height =
                0.017 * ridge + 0.10 * n2(s * 1.1, l * 1.3) + 0.03 * n2(s * 3.1, l * 3.1);
            // The foot fringe has narrow furrows across it.
            let furrow = 0.5 + 0.5 * (s * TAU / 0.8 + 7.0 * n2(s * 0.7, l)).sin();
            let fringe_height = 0.025 * furrow * smooth(0.10, 0.2, q);
            let mut h = mix(mix(tubercle, man_height, man), fringe_height, fringe);
            // Breathing pore on the right of the mantle.
            let pore = vec2((s - 40.6 - 9.0 * (q - 0.69)) / 0.62, (q - 0.69) / 0.013).length()
                + if side < 0.0 { 9.0 } else { 0.0 };
            h += 0.04 * bell((pore - 1.35) / 0.4) - 0.14 * smooth(1.05, 0.45, pore);
            Shape {
                height: h,
                dome,
                ridge,
                mantle: man,
                fringe,
                head,
                pore,
                id,
            }
        };
        let heights: Vec<f32> = (0..TW * TH)
            .into_par_iter()
            .map(|i| shape(i % TW, i / TW).height)
            .collect();
        // Height and slopes along and across the body.
        let relief = Tex::new(TW, TH, false, |x, y| {
            let at = |x: usize, y: usize| heights[y * TW + x];
            let (a, b) = (x.saturating_sub(1), (x + 1).min(TW - 1));
            let (c, d) = (y.saturating_sub(1), (y + 1).min(TH - 1));
            let dl = (place(x, d).3 - place(x, c).3).abs().max(0.004);
            let gs = (at(b, y) - at(a, y)) / ((b - a) as f32 * LEN / TW as f32);
            let gl = (at(x, d) - at(x, c)) / dl;
            Vec4::new(at(x, y), gs.clamp(-1.6, 1.6), gl.clamp(-1.6, 1.6), 0.0)
        });
        // Albedo, and the share of dark pigment in the fourth channel.
        let color = Tex::new(TW, TH, false, |x, y| {
            let p = shape(x, y);
            let (u, q, _, l) = place(x, y);
            let s = u * LEN;
            let tan = vec3(0.36, 0.275, 0.185);
            let grey = vec3(0.235, 0.185, 0.135);
            let mut c = tan.lerp(grey, sat(0.25 + 0.9 * (n2(s * 0.16 + 3.0, l * 0.24) - 0.3)));
            c *=
                0.84 + 0.32 * (p.id >> 8 & 255) as f32 / 255.0 * (1.0 - p.mantle) + 0.14 * p.mantle;
            // Broken dark bands along the back and blotches on the mantle.
            let w = vec2(
                n2(s * 0.30, l * 0.5) - 0.5,
                n2(s * 0.30 + 9.0, l * 0.5 + 5.0) - 0.5,
            );
            let row = |at: f32, wide: f32, gap: f32, seed: f32| {
                let on = smooth(
                    gap - 0.07,
                    gap + 0.07,
                    n2(s * 0.30 + seed, seed * 3.1 + l.signum()),
                );
                let center = at * (0.35 + 0.65 * sat(half_width(u) / 4.8));
                smooth(wide, wide * 0.55, (l.abs() - center + w.y * 1.5).abs()) * on
            };
            let bands = (row(1.55, 0.72, 0.36, 3.7)
                + row(4.5, 0.85, 0.42, 11.3)
                + row(7.3, 0.55, 0.50, 23.1))
            .min(1.0);
            let (a, b, _) = cells(vec2(s / 3.3, l / 2.7) + w * 1.3 + vec2(31.0, 17.0));
            let blot = smooth(
                0.50,
                0.36,
                a + 0.12 * (b - a) + 0.35 * (n2(s * 1.6, l * 1.6) - 0.5),
            );
            let speck = smooth(0.70, 0.78, n2(s * 2.6, l * 2.6)) * 0.55;
            let dark = mix(bands.max(speck), blot.max(speck * 0.5), p.mantle)
                * (1.0 - 0.75 * p.head)
                * (1.0 - p.fringe);
            c = c.lerp(vec3(0.026, 0.021, 0.018), dark * 0.95);
            c = c.lerp(vec3(0.20, 0.155, 0.12), p.head * 0.75);
            // Pale keel near the tail.
            c = c.lerp(
                vec3(0.52, 0.41, 0.27),
                0.75 * smooth(0.42, 0.25, u) * smooth(0.75, 0.30, l.abs()),
            );
            let edge = vec3(0.33, 0.275, 0.20) * (0.80 + 0.28 * n2(s * 5.0, q * 30.0));
            c = c.lerp(edge, p.fringe);
            c = c.lerp(vec3(0.17, 0.13, 0.10), 0.75 * bell((q - 0.425) / 0.018));
            c *= mix(
                mix(0.62 + 0.45 * p.dome, 0.93 + 0.09 * p.ridge, p.mantle),
                1.0,
                p.fringe,
            );
            c = c.lerp(vec3(0.55, 0.43, 0.29), 0.18 * bell((p.pore - 1.3) / 0.35));
            c = c.lerp(vec3(0.045, 0.033, 0.025), smooth(1.25, 0.5, p.pore));
            c.extend(dark)
        });
        let layer = |absorption: f64| {
            vec![vec![Layer {
                thickness: 0.03,
                absorption,
                scattering: 2500.0,
            }]]
        };
        let tissue = Subsurface::new([&layer(70.0), &layer(300.0), &layer(1100.0)])?;
        Ok(Self {
            relief,
            color,
            tissue,
        })
    }
}
