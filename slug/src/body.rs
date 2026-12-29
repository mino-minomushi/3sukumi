//! The body at the time of one frame: a fine mesh of the skin and the tentacles, the
//! light baked on it with the occlusion of the body itself, and its shading.

use crate::{light::*, motion::*, skin::*, util::*};
use symplect3d::{
    bvh::{ray_triangle, Bvh},
    refraction::ClearMedium,
};

/// Rings along the body and vertices across it.
const NU: usize = 460;
const NQ: usize = 58;
const NA: usize = NQ * 2 + 1;
/// The baked light is computed on every `STEP`th vertex.
const STEP: usize = 4;
/// Samples of the gait along the body.
const NW: usize = 481;

/// The pose of the slug.
pub struct Body<'a> {
    motion: &'a Motion,
    pub t: f32,
    arc: f32,
    wave: Vec<f32>,
    strain: Vec<f32>,
}

impl<'a> Body<'a> {
    pub fn new(motion: &'a Motion, t: f32) -> Self {
        let last = (NW - 1) as f32;
        let wave: Vec<f32> = (0..NW).map(|i| motion.shift(t, i as f32 / last)).collect();
        // Where the pedal wave squeezes the body it swells.
        let strain = (0..NW)
            .map(|i| {
                let (a, b) = (i.saturating_sub(4), (i + 4).min(NW - 1));
                let slope = (wave[b] - wave[a]) / ((b - a) as f32 / last * LEN);
                (slope * 2.2).clamp(-1.0, 1.0)
                    * smooth(0.0, 0.1, i as f32 / last)
                    * smooth(1.0, 0.93, i as f32 / last)
            })
            .collect();
        Self {
            motion,
            t,
            arc: motion.arc(t),
            wave,
            strain,
        }
    }

    fn lookup(v: &[f32], u: f32) -> f32 {
        let x = u.clamp(0.0, 1.0) * (NW as f32 - 1.001);
        mix(v[x as usize], v[x as usize + 1], x.fract())
    }

    /// Point of the middle line on the ground and the direction there.
    pub fn axis(&self, u: f32) -> (Vec2, Vec2) {
        let s = self.arc - LEN + u * LEN + 0.45 * Self::lookup(&self.wave, u);
        let p = self.motion.at(s);
        let d = (self.motion.at(s + 1.2) - self.motion.at(s - 1.2)).normalize_or(Vec2::X);
        let n = vec2(-d.y, d.x);
        // The head looks around.
        let search = 1.25 * (self.t * 1.05).sin() + 0.75 * (self.t * 2.3 + 1.0).sin();
        let k = sat((u - 0.80) / 0.2);
        (
            p + n * search * k * k,
            (d + n * search * 2.0 * k / (0.2 * LEN)).normalize(),
        )
    }

    /// Point of the smooth skin. `v` runs from -1 to 1 across.
    fn point(&self, u: f32, v: f32) -> Vec3 {
        let (p, d) = self.axis(u);
        let q = 1.0 - v.abs();
        let strain = Self::lookup(&self.strain, u);
        let c = profile(u, q, strain);
        let y = c.y + 0.24 * strain * smooth(0.4, 1.0, q) * smooth(0.0, 0.3, u);
        let n = vec2(-d.y, d.x) * c.x * v.signum();
        vec3(p.x + n.x, y, p.y + n.y)
    }

    /// Point, normal and the directions along and across the body.
    fn frame(&self, u: f32, v: f32) -> (Vec3, Vec3, Vec3, Vec3) {
        let (e, f) = (0.0012, 0.008);
        let (a, b) = ((u - e).max(0.0004), (u + e).min(0.9996));
        let along = (self.point(b, v) - self.point(a, v)).normalize_or(Vec3::X);
        let mut across = (self.point(u, (v + f).min(1.0)) - self.point(u, (v - f).max(-1.0)))
            .normalize_or(Vec3::Z);
        across = (across - along * along.dot(across)).normalize_or(Vec3::Z);
        (
            self.point(u, v),
            across.cross(along).normalize_or(Vec3::Y),
            along,
            across,
        )
    }

    /// Raised point of the skin and its normal.
    pub fn surface(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let (p, n, _, _) = self.frame(u, v);
        (p + n * mantle_lift(u, 1.0 - v.abs()), n)
    }
}

/// The triangles of one frame with what shading needs at each vertex.
#[derive(Default)]
struct Vertices {
    pos: Vec<Vec3>,
    nor: Vec<Vec3>,
    along: Vec<Vec3>,
    side: Vec<Vec3>,
    /// On the skin: position along and across the body. Tentacles have `x` above 2.
    uv: Vec<Vec2>,
}

pub struct Mesh {
    vert: Vertices,
    light: Vec<Vec3>,
    through: Vec<Vec3>,
    open: Vec<f32>,
    tris: Vec<[u32; 3]>,
    bvh: Bvh,
    body_tris: usize,
}

impl Vertices {
    fn push(&mut self, p: Vec3, n: Vec3, a: Vec3, s: Vec3, uv: Vec2) {
        self.pos.push(p);
        self.nor.push(n);
        self.along.push(a);
        self.side.push(s);
        self.uv.push(uv);
    }
}

/// Two triangles for every square of a grid of vertices.
fn grid(tris: &mut Vec<[u32; 3]>, first: usize, rings: usize, across: usize) {
    for i in 0..rings {
        for j in 0..across {
            let a = (first + i * (across + 1) + j) as u32;
            let c = a + across as u32 + 1;
            tris.push([a, a + 1, c]);
            tris.push([a + 1, c + 1, c]);
        }
    }
}

fn mesh_normals(vert: &Vertices, tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; vert.pos.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| vert.pos[i as usize]);
        let f = (b - a).cross(c - a);
        for i in t {
            n[*i as usize] += f;
        }
    }
    n.iter()
        .zip(&vert.nor)
        .map(|(a, b)| {
            let a = a.normalize_or(*b);
            if a.dot(*b) < 0.0 {
                -a
            } else {
                a
            }
        })
        .collect()
}

pub fn tri_bvh(pos: &[Vec3], tris: &[[u32; 3]]) -> Result<Bvh, &'static str> {
    let boxes: Vec<Aabb> = tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            Aabb {
                min: a.min(b).min(c),
                max: a.max(b).max(c),
            }
        })
        .collect();
    Bvh::new(&boxes).map_err(|_| "cannot build the triangle tree")
}

/// Directions spread over a cone, for soft shadows.
fn cone(d: Vec3, wide: f32) -> Vec<Vec3> {
    let (a, b) = d.any_orthonormal_pair();
    (0..10)
        .map(|i| {
            let r = wide * 1.3 * ((i as f32 + 0.5) / 10.0).sqrt();
            let t = i as f32 * 2.399_963;
            (d + a * r * t.cos() + b * r * t.sin()).normalize()
        })
        .collect()
}

/// The left eye stalk draws back once and reaches out again.
fn retraction(tentacle: usize, t: f32) -> f32 {
    if tentacle != 1 {
        return 0.0;
    }
    0.75 * smooth(8.6, 9.0, t) * (1.0 - smooth(9.5, 11.2, t))
}

/// Two long tentacles with eyes and two short feelers. UV.x above 2 marks them.
fn tentacles(vert: &mut Vertices, tris: &mut Vec<[u32; 3]>, b: &Body) {
    let t = b.t;
    for k in 0..4 {
        let side = if k % 2 == 0 { 1f32 } else { -1.0 };
        let eye = k < 2;
        let f = retraction(k, t);
        let ph = k as f32 * 2.1;
        let (u, v) = if eye {
            (0.945, side * 0.20)
        } else {
            (0.981, side * 0.47)
        };
        let (root, n) = b.surface(u, v);
        let (_, d2) = b.axis(0.96);
        let d = vec3(d2.x, 0.0, d2.y);
        let s = vec3(-d2.y, 0.0, d2.x) * side;
        let wob = |a: f32, c: f32| (t * a + ph + c).sin();
        let (len, r0, r1, dir, bend);
        if eye {
            len = 10.2 * (1.0 - 0.52 * f) * (1.0 + 0.07 * wob(0.9, 0.0));
            (r0, r1) = (0.80, 0.40);
            dir = (Vec3::Y * 0.90
                + d * (0.62 + 0.20 * wob(0.8, 0.0) - 0.75 * f)
                + s * (0.42 + 0.18 * wob(1.15, 1.0) + 0.18 * f))
                .normalize();
            bend = d * (1.1 + 0.9 * wob(1.4, 2.0)) * (1.0 - f * 0.7)
                + s * (0.9 * wob(1.0, 4.0) + 0.6)
                + Vec3::Y * 0.5 * wob(1.7, 1.0);
        } else {
            len = 3.3 * (1.0 + 0.12 * wob(2.6, 0.0));
            (r0, r1) = (0.52, 0.27);
            dir = (d * 0.95 + s * (0.42 + 0.16 * wob(2.1, 0.0))
                - Vec3::Y * (0.34 + 0.20 * wob(3.1, 1.0)))
            .normalize();
            bend = s * 0.35 * wob(2.7, 3.0) - Vec3::Y * (0.35 + 0.3 * wob(3.3, 0.0));
        }
        let first = vert.pos.len();
        let base = root - n * 0.75;
        let (rings, across) = if eye { (44, 18) } else { (24, 14) };
        let curve = |x: f32| base + dir * (len + 0.55) * x + bend * x * x;
        let mut e = dir.any_orthonormal_vector();
        for i in 0..=rings {
            let x = i as f32 / rings as f32;
            let along = (curve((x + 0.01).min(1.01)) - curve(x - 0.01)).normalize();
            e = (e - along * along.dot(e)).normalize();
            let g = along.cross(e);
            // Wide root that flows out of the head, slim stalk, round knob.
            let knob = if eye { 0.54 } else { 0.34 };
            let mut r = r1
                + (r0 - r1) * (1.0 - x).powf(1.6)
                + r0 * 0.75 * (1.0 - x / 0.22).max(0.0).powi(2);
            r = mix(r, knob, smooth(0.80, 0.93, x))
                * (1.0 + 0.035 * (x * 60.0).sin() * (1.0 - x) * (1.0 + 1.6 * f));
            let cap = sat((x - 0.93) / 0.07);
            r *= (1.0 - cap * cap).max(0.0004).sqrt();
            let slope = if cap > 0.0 {
                cap / (1.0 - cap * cap + 0.02).sqrt()
            } else {
                0.8 * (1.0 - x / 0.22).max(0.0) + 0.05
            };
            for j in 0..=across {
                let a = (j % across) as f32 / across as f32 * TAU;
                let o = e * a.cos() + g * a.sin();
                let nn = (o + along * slope).normalize();
                vert.push(
                    curve(x) + o * r,
                    nn,
                    along,
                    along.cross(nn),
                    vec2(2.5 + k as f32 + x * 0.499, a / TAU),
                );
            }
        }
        grid(tris, first, rings, across);
    }
}

/// Light that reaches a vertex, passes through it, and the share of its surroundings
/// that the body leaves open.
type Gathered = (Vec3, Vec3, f32);

struct Baked {
    light: Vec<Vec3>,
    through: Vec<Vec3>,
    open: Vec<f32>,
}

fn blocked(bvh: &Bvh, pos: &[Vec3], tris: &[[u32; 3]], o: Vec3, d: Vec3, far: f32) -> bool {
    let ray = Ray { origin: o, dir: d };
    bvh.any(&ray, far, |i, t| {
        let [a, b, c] = tris[i as usize].map(|k| pos[k as usize]);
        ray_triangle(&ray, t, a, b, c).is_some()
    })
}

fn bake(
    vert: &Vertices,
    tris: &[[u32; 3]],
    bvh: &Bvh,
    body: usize,
    env: &Env,
    skin: &Skin,
) -> Baked {
    let dirs: Vec<Vec3> = (0..56)
        .map(|i| {
            let y = 1.0 - (i as f32 + 0.5) / 28.0;
            let a = i as f32 * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            vec3(a.cos() * r, y, a.sin() * r)
        })
        .collect();
    // Directions below the horizon see the ground, which mirrors a little of the sky.
    let sky: Vec<Vec3> = dirs
        .iter()
        .map(|&d| {
            if d.y > 0.0 {
                env.soft(d)
            } else {
                env.soft(vec3(d.x, -d.y, d.z)) * 0.16 + vec3(0.040, 0.030, 0.022)
            }
        })
        .collect();
    let lamps = [key(), rim()].map(|l| {
        let irradiance = l.color * PI * l.width * l.width;
        (l.dir, irradiance, cone(l.dir, 0.15))
    });
    let white = skin.tissue.albedo();
    let gather = |i: usize, curve: f32, thick: f32| -> Gathered {
        let n = vert.nor[i];
        let o = vert.pos[i] + n * 0.06;
        let (mut e, mut all, mut back) = (Vec3::ZERO, 0.0, Vec3::ZERO);
        for (d, l) in dirs.iter().zip(&sky) {
            // A wide wrap, since light spreads below the surface.
            let c = n.dot(*d);
            if c > -0.15 {
                let w = (c + 0.15) / 1.15;
                all += w * lum(*l);
                if !blocked(bvh, &vert.pos, tris, o, *d, 40.0) {
                    e += *l * w;
                }
            }
            back += *l * (-c).max(0.0);
        }
        let k = 4.0 * PI / dirs.len() as f32;
        let open = lum(e) / all.max(1e-4);
        let mut lit = e * k;
        let mut behind = back * k * 0.6;
        for (dir, irradiance, spread) in &lamps {
            let seen = spread
                .iter()
                .filter(|d| !blocked(bvh, &vert.pos, tris, o, **d, 40.0))
                .count() as f32
                / spread.len() as f32;
            let c = n.dot(*dir);
            lit += skin.tissue.diffuse(c, curve) / white
                * *irradiance
                * if c > -0.05 { seen } else { seen.max(0.35) };
            behind += *irradiance * (-c).max(0.0) * 1.2;
        }
        (lit, skin.tissue.transmitted(thick) * behind, open)
    };
    let count = vert.pos.len();
    let mut out = Baked {
        light: vec![Vec3::ZERO; count],
        through: vec![Vec3::ZERO; count],
        open: vec![0.0; count],
    };
    // The body on a coarse grid, smoothed by the distance that each color travels.
    let (gi, gj) = (NU / STEP + 1, (NA - 1) / STEP + 1);
    let mut g: Vec<Gathered> = (0..gi * gj)
        .into_par_iter()
        .map(|n| {
            let (i, j) = (n / gj * STEP, n % gj * STEP);
            let v = i * NA + j;
            let u = vert.uv[v].x;
            let q = 1.0 - (vert.uv[v].y * 2.0 - 1.0).abs();
            let w = half_width(u);
            let thick = mix(0.0021, 0.0016 * w, smooth(0.36, 0.60, q));
            gather(
                v,
                mix(900.0, 1000.0 / w.max(1.0), smooth(0.3, 0.6, q)),
                thick,
            )
        })
        .collect();
    // Red spreads furthest, so it gets the most passes.
    for pass in 0..5 {
        let old = g.clone();
        for i in 0..gi {
            for j in 0..gj {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(gi - 1));
                let (c, d) = (j.saturating_sub(1), (j + 1).min(gj - 1));
                let mean = |f: &dyn Fn(&Gathered) -> Vec3| {
                    0.4 * f(&old[i * gj + j])
                        + 0.15
                            * (f(&old[a * gj + j])
                                + f(&old[b * gj + j])
                                + f(&old[i * gj + c])
                                + f(&old[i * gj + d]))
                };
                let e = mean(&|x| x.0);
                let o = &mut g[i * gj + j];
                o.0.x = e.x;
                if pass < 2 {
                    o.0.y = e.y;
                }
                if pass < 1 {
                    o.0.z = e.z;
                    o.1 = mean(&|x| x.1);
                }
            }
        }
    }
    for i in 0..=NU {
        for j in 0..NA {
            let (x, y) = (i as f32 / STEP as f32, j as f32 / STEP as f32);
            let (a, b) = ((x as usize).min(gi - 2), (y as usize).min(gj - 2));
            let (fx, fy) = (x - a as f32, y - b as f32);
            let at = |a: usize, b: usize| g[a * gj + b];
            let (p, q, r, s) = (at(a, b), at(a + 1, b), at(a, b + 1), at(a + 1, b + 1));
            let n = i * NA + j;
            out.light[n] = p.0.lerp(q.0, fx).lerp(r.0.lerp(s.0, fx), fy);
            out.through[n] = p.1.lerp(q.1, fx).lerp(r.1.lerp(s.1, fx), fy);
            out.open[n] = mix(mix(p.2, q.2, fx), mix(r.2, s.2, fx), fy);
        }
    }
    let rest: Vec<Gathered> = (body..count)
        .into_par_iter()
        .map(|i| gather(i, 1500.0, 0.0021))
        .collect();
    for (n, (a, b, c)) in rest.into_iter().enumerate() {
        out.light[body + n] = a;
        out.through[body + n] = b;
        out.open[body + n] = c;
    }
    out
}

impl Mesh {
    pub fn new(b: &Body, skin: &Skin, env: &Env) -> Result<Self, &'static str> {
        let rows: Vec<Vec<_>> = (0..=NU)
            .into_par_iter()
            .map(|i| {
                let x = i as f32 / NU as f32;
                // Rings crowd at both ends, where the body closes.
                let u = (x - 0.12 * (x * TAU).sin() / TAU) * 0.9988 + 0.0006;
                (0..NA)
                    .map(|j| {
                        let v = j as f32 / (NA - 1) as f32 * 2.0 - 1.0;
                        let (p, n, a, s) = b.frame(u, v);
                        let r = skin.relief.get(u, v * 0.5 + 0.5, 1.6).x;
                        let ends = smooth(0.0, 0.03, u) * smooth(1.0, 0.985, u);
                        let lift = (mantle_lift(u, 1.0 - v.abs()) + r) * ends;
                        (p + n * lift, n, a, s, vec2(u, v * 0.5 + 0.5))
                    })
                    .collect()
            })
            .collect();
        let mut vert = Vertices::default();
        let mut tris = Vec::new();
        for r in rows {
            for (p, n, a, s, uv) in r {
                vert.push(p, n, a, s, uv);
            }
        }
        grid(&mut tris, 0, NU, NA - 1);
        // Close the snout. Its normals turn forward, so no seam shows.
        let last = (NU * NA) as u32;
        for j in 0..NQ as u32 {
            let (a, b) = (last + j, last + NA as u32 - 1 - j);
            tris.push([a, a + 1, b]);
            tris.push([a + 1, b - 1, b]);
        }
        let ahead = {
            let d = b.axis(0.99).1;
            vec3(d.x, 0.25, d.y).normalize()
        };
        for i in 0..vert.nor.len() {
            let k = smooth(0.990, 0.9992, vert.uv[i].x);
            vert.nor[i] = vert.nor[i].lerp(ahead, 0.8 * k).normalize_or(Vec3::Y);
        }
        let body_tris = tris.len();
        // The mantle rim bends the surface. Take its normal from the mesh.
        let smooth_normals = mesh_normals(&vert, &tris);
        for (i, smoothed) in smooth_normals.iter().enumerate() {
            let q = 1.0 - (vert.uv[i].y * 2.0 - 1.0).abs();
            let k = bell((mantle(vert.uv[i].x, q) - 0.985) / 0.12) * 0.85;
            vert.nor[i] = vert.nor[i].lerp(*smoothed, k).normalize_or(Vec3::Y);
        }
        let body_verts = vert.pos.len();
        tentacles(&mut vert, &mut tris, b);
        let bvh = tri_bvh(&vert.pos, &tris)?;
        let baked = bake(&vert, &tris, &bvh, body_verts, env, skin);
        Ok(Self {
            vert,
            light: baked.light,
            through: baked.through,
            open: baked.open,
            tris,
            bvh,
            body_tris,
        })
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.vert.pos
    }

    fn corners(&self, i: u32) -> [Vec3; 3] {
        self.tris[i as usize].map(|k| self.vert.pos[k as usize])
    }

    /// Distance and triangle of the first hit.
    pub fn hit(&self, r: &Ray, far: f32) -> Option<(f32, u32)> {
        self.bvh.closest(r, far, |i, t| {
            let [a, b, c] = self.corners(i);
            ray_triangle(r, t, a, b, c).map(|h| h.0)
        })
    }

    /// Radiance of the wet skin towards `-r.dir`. `pixel` is the width of a pixel there.
    pub fn shade(&self, r: &Ray, tri: u32, pixel: f32, skin: &Skin, env: &Env) -> Vec3 {
        let [a, b, c] = self.corners(tri);
        let (_, v, w) = ray_triangle(r, f32::INFINITY, a, b, c).unwrap_or((0.0, 0.33, 0.33));
        let id = self.tris[tri as usize].map(|k| k as usize);
        let k = [1.0 - v - w, v, w];
        let sum = |f: &[Vec3]| f[id[0]] * k[0] + f[id[1]] * k[1] + f[id[2]] * k[2];
        let n = sum(&self.vert.nor).normalize_or(Vec3::Y);
        let (along, side) = (sum(&self.vert.along), sum(&self.vert.side));
        let light = sum(&self.light);
        let through = sum(&self.through);
        let open: f32 = (0..3).map(|i| self.open[id[i]] * k[i]).sum();
        let uv =
            self.vert.uv[id[0]] * k[0] + self.vert.uv[id[1]] * k[1] + self.vert.uv[id[2]] * k[2];
        // Bumped normals of the skin and of the mucus on top, albedo and share of the
        // light that shines through.
        let (rough, coat, mut albedo, tint);
        if (tri as usize) < self.body_tris {
            let lod = (pixel / (LEN / TW as f32)).max(1.0).log2() - 0.3;
            let g = skin.relief.get(uv.x, uv.y, lod);
            let col = skin.color.get(uv.x, uv.y, lod);
            albedo = col.truncate();
            let q = 1.0 - (uv.y * 2.0 - 1.0).abs();
            tint = (1.0 - 0.8 * col.w)
                * mix(1.0, 0.38, smooth(0.45, 0.36, q))
                * (1.0 - 0.75 * smooth(0.95, 0.985, uv.x));
            let ends = smooth(0.0, 0.03, uv.x) * smooth(1.0, 0.985, uv.x);
            let s = (along * g.y + side * g.z) * ends;
            rough = (n - s * 0.95).normalize();
            // The mucus fills the furrows, so its own surface is flatter than the skin.
            let g = skin.relief.get(uv.x, uv.y, lod.max(0.0) + 1.2);
            coat = (n - (along * g.y + side * g.z) * ends * 0.55).normalize();
        } else {
            (rough, coat) = (n, n);
            let k = uv.x as i32 - 2;
            let x = (uv.x - 2.5 - k as f32).rem_euclid(1.0) / 0.499;
            let eye = uv.x < 4.2;
            let grain = value_noise3(vec3(
                x * 34.0,
                (uv.y * TAU).cos() * 2.5,
                (uv.y * TAU).sin() * 2.5,
            ));
            albedo = vec3(0.23, 0.18, 0.14)
                .lerp(vec3(0.10, 0.08, 0.066), smooth(0.35, 0.75, grain) * 0.8);
            // The root has the color of the head.
            albedo = albedo.lerp(vec3(0.19, 0.15, 0.115), smooth(0.30, 0.02, x));
            let mut t = 0.45 * smooth(0.0, 0.4, x);
            if eye {
                albedo = albedo.lerp(vec3(0.36, 0.30, 0.235), smooth(0.78, 0.86, x));
                albedo = albedo.lerp(vec3(0.010, 0.008, 0.008), smooth(0.945, 0.965, x));
                t *= 1.0 - 0.9 * smooth(0.94, 0.965, x);
            }
            tint = t;
        }
        let lamp = key().dir;
        let bump = ((0.5 + 0.5 * rough.dot(lamp)) / (0.5 + 0.5 * n.dot(lamp)).max(0.12))
            .clamp(0.45, 1.8)
            * ((0.6 + 0.4 * rough.y) / (0.6 + 0.4 * n.y).max(0.15)).clamp(0.5, 1.6);
        // Thin parts glow with the light from behind.
        let mut c = (albedo * light * bump
            + (albedo * 0.5 + vec3(0.20, 0.165, 0.125)) * through * tint)
            / PI;
        // The mirror of the mucus, sharp on its own surface and wide on the skin below.
        let look = |m: Vec3, blur: f32| {
            let medium = ClearMedium {
                ior: 1.36,
                absorption: Vec3::ZERO,
            };
            let facing = if m.dot(r.dir) < -0.03 {
                m
            } else {
                (m - r.dir * (m.dot(r.dir) + 0.03)).normalize()
            };
            let s = medium.split(r.dir, facing);
            let d = s.reflected;
            let seen = smooth(0.0, 0.55, open) * mix(1.0, open, 0.5);
            let l = if d.y > 0.02 {
                env.get(d, blur)
            } else {
                env.get(vec3(d.x, -d.y.min(-0.02), d.z).normalize(), blur.max(0.3)) * 0.14
                    + vec3(0.022, 0.016, 0.010)
            };
            l.min(Vec3::splat(14.0)) * s.reflectance * seen
        };
        c = c * 0.97 + look(coat, 0.035) * 0.95 + look(rough, 0.22) * 0.60;
        c
    }
}
