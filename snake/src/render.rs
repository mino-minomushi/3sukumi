//! Traces one frame of the Japanese rat snake (`3sukumi-mesh-v1`) on `symplect3d` v0.3.0:
//! - Per-vertex stratified soft-shadow & ambient-occlusion bake (`VertexLight`) for
//!   flicker-free crevices and ~10x faster 16-spp antialiasing.
//! - `frame_rgba`: transparent RGBA frame matching `slug`'s camera, lighting, AgX exposure
//!   and 12 px outline color bleed.
//! - `render_clay_shadow_split`: `symplect3d::render::try_render_with` Beauty | Clay split
//!   with real 3D ground shadows on `y = 0` (`0 px` geometry parity).

use crate::{
    light::{key, lum, rand_u32, rim, smooth, Env},
    mesh_seq::{MeshFrame, MeshTopology, PART_DORSAL, PART_EYE, PART_FLANK, PART_TONGUE},
};
use rayon::prelude::*;
use std::{
    f32::consts::{PI, TAU},
    io,
};
use symplect3d::{
    backend::CpuRayonBackend,
    camera::Camera,
    color::{linear_to_srgb, tonemap_agx, triangular_dither, ToneMapper},
    glam::{vec2, vec3, Vec2, Vec3},
    material::{wet_sand_material, LightingRig},
    math::{fbm2, Ray},
    mesh::{MeshHit, TriangleMesh},
    refraction::ClearMedium,
    render::{compose_split, try_render_with, ImageBuffer, RenderConfig, RenderOptions, Scene},
    sdf::Hit,
};

pub const FPS: u32 = 24;
pub const FRAMES: u32 = 360;
pub const SECONDS: f32 = FRAMES as f32 / FPS as f32;

/// Canonical `slug/metadata.json` camera converted from mm to SI metres (`× 0.001`).
pub const CAMERA_TARGET_M: Vec3 = Vec3::new(0.0075, 0.0100, -0.0033);
pub const CAMERA_AZIMUTH_DEG: f32 = 24.0;
pub const CAMERA_ELEVATION_DEG: f32 = 14.0;
pub const CAMERA_DISTANCE_M: f32 = 0.170;
pub const VERTICAL_FOV_DEG: f32 = 21.0;

const EXPOSURE: f32 = 1.18;
const BLEED: usize = 12;
const SURFACE_GROUND: u16 = 1;
const SURFACE_SNAKE: u16 = 2;

pub fn camera_position_m() -> Vec3 {
    let (a, e) = (
        CAMERA_AZIMUTH_DEG.to_radians(),
        CAMERA_ELEVATION_DEG.to_radians(),
    );
    CAMERA_TARGET_M + vec3(a.sin() * e.cos(), e.sin(), a.cos() * e.cos()) * CAMERA_DISTANCE_M
}

pub fn camera() -> Camera {
    Camera::look_at(
        camera_position_m(),
        CAMERA_TARGET_M,
        Vec3::Y,
        VERTICAL_FOV_DEG,
    )
}

pub fn project(cam: &Camera, p_m: Vec3, width: u32, height: u32) -> Vec2 {
    let d = p_m - cam.position;
    let z = d.dot(cam.forward);
    let scale = height as f32 / (2.0 * cam.tan_half_fov);
    vec2(
        width as f32 * 0.5 + d.dot(cam.right) / z * scale,
        height as f32 * 0.5 - d.dot(cam.up) / z * scale,
    )
}

fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let t = up.cross(n).normalize_or_zero();
    let b = n.cross(t);
    (t, b)
}

fn jitter_cone(dir: Vec3, angular_radius: f32, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = orthonormal_basis(dir);
    let r = angular_radius * u1.sqrt();
    let phi = TAU * u2;
    (dir + (t * phi.cos() + b * phi.sin()) * r).normalize_or(dir)
}

fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = orthonormal_basis(n);
    let r = u1.sqrt();
    let phi = TAU * u2;
    let z = (1.0 - u1).max(0.0).sqrt();
    (t * (r * phi.cos()) + b * (r * phi.sin()) + n * z).normalize_or(n)
}

pub struct World {
    pub topology: MeshTopology,
    pub env: Env,
    pub backend: CpuRayonBackend,
}

impl World {
    pub fn new(topology: MeshTopology) -> Self {
        Self {
            topology,
            env: Env::new(),
            backend: CpuRayonBackend::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct VertexLight {
    key_vis: f32,
    rim_vis: f32,
    ao: f32,
}

fn bake_vertex_light(
    mesh: &TriangleMesh,
    cam: &Camera,
    width: u32,
    height: u32,
) -> Vec<VertexLight> {
    let positions = mesh.positions();
    let normals = mesh.normals();
    let k_lamp = key();
    let r_lamp = rim();
    let margin = 320.0;

    (0..positions.len())
        .into_par_iter()
        .map(|vi| {
            let p = positions[vi];
            let d = p - cam.position;
            if d.dot(cam.forward) <= 0.005 {
                return VertexLight {
                    key_vis: 1.0,
                    rim_vis: 1.0,
                    ao: 1.0,
                };
            }
            let q = project(cam, p, width, height);
            if q.x < -margin
                || q.x > width as f32 + margin
                || q.y < -margin
                || q.y > height as f32 + margin
            {
                return VertexLight {
                    key_vis: 1.0,
                    rim_vis: 1.0,
                    ao: 1.0,
                };
            }
            let n = normals.get(vi).copied().unwrap_or(Vec3::Y);
            let n = if n.length_squared() > 0.25 {
                n
            } else {
                Vec3::Y
            };
            let orig = p + n * 0.00010;
            let u = |k: u32| {
                rand_u32(
                    (vi as u32)
                        .wrapping_mul(747_796_405)
                        .wrapping_add(k * 2_891_336_453),
                )
            };

            let mut k_sum = 0.0f32;
            for s in 0..4u32 {
                let u1 = (s as f32 + u(1 + s * 2)) * 0.25;
                let u2 = u(2 + s * 2);
                let dir = jitter_cone(k_lamp.dir, k_lamp.width * 0.70, u1, u2);
                if n.dot(dir) > -0.15 && !mesh.occluded(&Ray::new(orig, dir), 4.0) {
                    k_sum += 0.25;
                }
            }

            let mut r_sum = 0.0f32;
            for s in 0..2u32 {
                let u1 = (s as f32 + u(11 + s * 2)) * 0.5;
                let u2 = u(12 + s * 2);
                let dir = jitter_cone(r_lamp.dir, r_lamp.width * 0.70, u1, u2);
                if n.dot(dir) > -0.25 && !mesh.occluded(&Ray::new(orig, dir), 4.0) {
                    r_sum += 0.5;
                }
            }

            let mut ao_open = 0.0f32;
            for s in 0..4u32 {
                let u1 = (s as f32 + u(21 + s * 2)) * 0.25;
                let u2 = u(22 + s * 2);
                let dir = cosine_hemisphere(n, u1, u2);
                if !mesh.occluded(&Ray::new(orig, dir), 0.018) {
                    ao_open += 0.25;
                }
            }

            VertexLight {
                key_vis: k_sum,
                rim_vis: r_sum,
                ao: 0.26 + 0.74 * ao_open,
            }
        })
        .collect()
}

#[inline]
fn interpolate_light(
    triangles: &[[u32; 3]],
    vlight: &[VertexLight],
    tri_id: u32,
    bary: Vec2,
) -> VertexLight {
    let [i0, i1, i2] = triangles[tri_id as usize].map(|i| i as usize);
    let w1 = bary.x;
    let w2 = bary.y;
    let w0 = 1.0 - w1 - w2;
    let (a, b, c) = (vlight[i0], vlight[i1], vlight[i2]);
    VertexLight {
        key_vis: a.key_vis * w0 + b.key_vis * w1 + c.key_vis * w2,
        rim_vis: a.rim_vis * w0 + b.rim_vis * w1 + c.rim_vis * w2,
        ao: a.ao * w0 + b.ao * w1 + c.ao * w2,
    }
}

fn shade_snake_hit(
    topology: &MeshTopology,
    vlight: &[VertexLight],
    env: &Env,
    ray: &Ray,
    mhit: &MeshHit,
) -> (Vec3, f32, f32) {
    let sp = topology.sample(mhit.triangle_id, mhit.bary);
    let vl = interpolate_light(&topology.triangles, vlight, mhit.triangle_id, mhit.bary);
    let mut n = mhit.shading_normal;
    if n.dot(ray.dir) > 0.0 {
        n = -n;
    }

    let k_lamp = key();
    let r_lamp = rim();

    let wrap = match sp.part_id {
        PART_TONGUE => 0.30,
        3..=5 => 0.16,
        PART_DORSAL | PART_FLANK => 0.08,
        _ => 0.06,
    };
    let k_ndl = ((n.dot(k_lamp.dir) + wrap) / (1.0 + wrap)).max(0.0);
    let r_ndl = ((n.dot(r_lamp.dir) + wrap) / (1.0 + wrap)).max(0.0);

    let k_irrad = k_lamp.color * (PI * k_lamp.width * k_lamp.width * 1.15) * k_ndl * vl.key_vis;
    let r_irrad = r_lamp.color * (PI * r_lamp.width * r_lamp.width * 1.15) * r_ndl * vl.rim_vis;
    let sky_irrad = env.soft(n) * (PI * 0.92 * vl.ao);

    let mut sss_back = Vec3::ZERO;
    if sp.part_id == PART_TONGUE {
        let back = (-n.dot(r_lamp.dir)).max(0.0) * vl.rim_vis
            + (-n.dot(k_lamp.dir)).max(0.0) * vl.key_vis * 0.5;
        sss_back = vec3(0.45, 0.08, 0.09) * back * 0.85;
    }

    let diffuse = (sp.albedo * (k_irrad + r_irrad + sky_irrad)) / PI + sss_back;

    let facing = if n.dot(ray.dir) < -0.02 {
        n
    } else {
        (n - ray.dir * (n.dot(ray.dir) + 0.02)).normalize_or(n)
    };
    let view_cos = (-ray.dir.dot(facing)).clamp(0.0, 1.0);
    let sky_open = smooth(0.26, 0.88, vl.ao);

    let spec = if sp.part_id == PART_EYE {
        let cornea = ClearMedium {
            ior: 1.49,
            absorption: Vec3::ZERO,
        };
        let split = cornea.split(ray.dir, facing);
        let upper_mask = smooth(-0.15, 0.35, split.reflected.y) * 0.88 + 0.12;
        env.get(split.reflected, 0.014).min(Vec3::splat(16.0))
            * split.reflectance
            * (0.35 + 0.65 * sky_open)
            * upper_mask
            * 1.25
    } else if sp.part_id == PART_TONGUE {
        let saliva = ClearMedium::WATER;
        let split = saliva.split(ray.dir, facing);
        env.get(split.reflected, 0.028).min(Vec3::splat(14.0)) * split.reflectance * vl.ao * 0.95
    } else {
        let keratin = ClearMedium {
            ior: if sp.part_id <= PART_FLANK {
                1.454
            } else {
                1.43
            },
            absorption: Vec3::ZERO,
        };
        let split = keratin.split(ray.dir, facing);
        let blur = (sp.roughness * sp.roughness * 0.52 + 0.020).clamp(0.02, 0.48);
        let mut glint = env.get(split.reflected, blur).min(Vec3::splat(12.0))
            * split.reflectance
            * (0.28 + 0.72 * sky_open)
            * (1.15 - 0.55 * sp.roughness);
        if sp.part_id == PART_DORSAL || sp.part_id == PART_FLANK {
            let graze = smooth(0.58, 0.10, view_cos);
            let film_tint = vec3(0.76, 1.04, 0.96).lerp(vec3(1.06, 0.98, 0.80), view_cos);
            glint *= Vec3::ONE.lerp(film_tint, 0.35 * graze);
        }
        glint
    };

    let beauty = (diffuse * 0.96 + spec)
        .min(Vec3::splat(12.0))
        .max(Vec3::ZERO);
    (beauty, vl.key_vis, vl.ao)
}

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

pub fn frame_rgba(
    world: &World,
    mesh_frame: &MeshFrame,
    width: u32,
    height: u32,
    samples: u32,
) -> io::Result<Vec<u8>> {
    let mesh = world
        .topology
        .build_mesh(&world.backend, mesh_frame, SURFACE_SNAKE)?;
    let cam = camera();
    let vlight = bake_vertex_light(&mesh, &cam, width, height);
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for &p in mesh.positions() {
        let q = project(&cam, p, width, height);
        lo = lo.min(q);
        hi = hi.max(q);
    }

    let offsets = pattern(samples);
    let (w, h) = (width as usize, height as usize);
    let frame_idx = mesh_frame.frame_index;
    let mut rgba = vec![0u8; w * h * 4];

    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            if (y as f32) < lo.y - 2.0 || (y as f32) > hi.y + 2.0 {
                return;
            }
            let first = (lo.x - 2.0).max(0.0) as usize;
            let end = ((hi.x + 3.0).max(0.0) as usize).min(w);
            for x in first..end {
                let (mut sum, mut hits) = (Vec3::ZERO, 0u32);
                for &jitter in &offsets {
                    let ray = cam.ray(x as u32, y as u32, width, height, jitter);
                    if let Some(mhit) = mesh.intersect(&ray, 4.0) {
                        let (c, _, _) =
                            shade_snake_hit(&world.topology, &vlight, &world.env, &ray, &mhit);
                        sum += c;
                        hits += 1;
                    }
                }
                if hits == 0 {
                    continue;
                }
                let mut c = sum / hits as f32 * EXPOSURE;
                let l = lum(c);
                c = Vec3::splat(l).lerp(c, 1.08);
                let s = linear_to_srgb(tonemap_agx(c.max(Vec3::ZERO)));
                let grain = triangular_dither(x as u32, y as u32, frame_idx) * 0.8 / 255.0;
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

struct SnakeClayStage<'a> {
    world: &'a World,
    mesh: TriangleMesh,
    vlight: Vec<VertexLight>,
    rig: LightingRig,
}

impl Scene for SnakeClayStage<'_> {
    fn name(&self) -> &'static str {
        "sansukumi_snake_stage"
    }

    fn description(&self) -> &'static str {
        "Japanese rat snake over wet stone with 3D shadows and Beauty/Clay parity"
    }

    fn camera(&self, _: f32) -> Camera {
        camera()
    }

    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let mut t_ground = f32::INFINITY;
        if ray.dir.y < -1e-6 {
            let tg = -ray.origin.y / ray.dir.y;
            if tg > 1e-5 && tg < 4.0 {
                t_ground = tg;
            }
        }
        if let Some(mhit) = self.mesh.intersect(ray, t_ground) {
            return Some(mhit.hit);
        }
        if t_ground.is_finite() {
            let pos = ray.at(t_ground);
            let e = 0.0004;
            let h = |x: f32, z: f32| 0.00035 * fbm2(vec2(x, z) * 65.0, 3);
            let gx = (h(pos.x + e, pos.z) - h(pos.x - e, pos.z)) / (2.0 * e);
            let gz = (h(pos.x, pos.z + e) - h(pos.x, pos.z - e)) / (2.0 * e);
            let n = vec3(-gx, 1.0, -gz).normalize();
            return Some(Hit {
                t: t_ground,
                position: pos,
                normal: n,
                surface_id: SURFACE_GROUND,
            });
        }
        None
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> Vec3 {
        self.shade_pair(ray, hit, time).0
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> f32 {
        self.shade_pair(ray, hit, time).1
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> (Vec3, f32) {
        let Some(hit) = hit else {
            let sky = self.world.env.get(ray.dir, 0.08);
            return (sky, lum(sky));
        };
        let k_dir = key().dir;
        if hit.surface_id == SURFACE_SNAKE {
            if let Some(mhit) = self.mesh.intersect(ray, hit.t + 1e-4) {
                let (beauty, shadow, ao) = shade_snake_hit(
                    &self.world.topology,
                    &self.vlight,
                    &self.world.env,
                    ray,
                    &mhit,
                );
                let mut n = mhit.shading_normal;
                if n.dot(ray.dir) > 0.0 {
                    n = -n;
                }
                let clay = self.rig.shade_clay(n, -ray.dir, shadow, ao);
                return (beauty * EXPOSURE, clay);
            }
        }
        let orig = hit.position + Vec3::Y * 1e-4;
        let shadow = if self.mesh.occluded(&Ray::new(orig, k_dir), 4.0) {
            0.0
        } else {
            1.0
        };
        let r_shadow = if self.mesh.occluded(&Ray::new(orig, rim().dir), 4.0) {
            0.25
        } else {
            1.0
        };
        let ao = if self.mesh.occluded(&Ray::new(orig, Vec3::Y), 0.035) {
            0.45
        } else {
            0.96
        };
        let mut stone = wet_sand_material(hit.position * 12.0, 0.35);
        stone.albedo = vec3(0.18, 0.175, 0.165);
        stone.roughness = 0.44;
        let beauty = self.rig.shade_beauty(
            &stone,
            hit.normal,
            -ray.dir,
            shadow * 0.85 + 0.15 * r_shadow,
            ao,
        );
        let clay = self.rig.shade_clay(hit.normal, -ray.dir, shadow, ao);
        (beauty, clay)
    }
}

pub fn render_clay_shadow_split(
    world: &World,
    mesh_frame: &MeshFrame,
    width: u32,
    height: u32,
    samples: u32,
) -> io::Result<ImageBuffer> {
    let mesh = world
        .topology
        .build_mesh(&world.backend, mesh_frame, SURFACE_SNAKE)?;
    let cam = camera();
    let vlight = bake_vertex_light(&mesh, &cam, width, height);
    let rig = LightingRig {
        sun_dir: key().dir,
        sun_color: vec3(2.5, 2.38, 2.16),
        sky_zenith: vec3(0.56, 0.62, 0.72),
        sky_horizon: vec3(0.32, 0.34, 0.33),
        ground_bounce: vec3(0.08, 0.065, 0.05),
        fog_density: 0.0,
    };
    let stage = SnakeClayStage {
        world,
        mesh,
        vlight,
        rig,
    };
    let cfg = RenderConfig {
        width,
        height,
        frame: mesh_frame.frame_index,
        fps: FPS,
        samples,
    };
    let opts = RenderOptions::default().tone_mapper(ToneMapper::Agx);
    let dual = try_render_with(&stage, &world.backend, cfg, opts)?;
    Ok(compose_split(&dual.beauty, &dual.clay))
}
