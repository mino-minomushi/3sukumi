//! Zero-dependency reader for `3sukumi-mesh-v1` (`topology.bin` + `frames/NNNN.bin`).
//!
//! Coordinates are right-handed Y-up in SI metres (`y = 0` ground plane), matching
//! `symplect3d` natively. Copy or import this module in `collab/` to load any creature
//! exported in `3sukumi-mesh-v1` directly into [`symplect3d::mesh::TriangleMesh`].

use std::{
    fs,
    io::{self, ErrorKind},
    path::Path,
};
use symplect3d::{
    backend::ComputeBackend,
    glam::{Vec2, Vec3},
    mesh::TriangleMesh,
};

const TOP_MAGIC: &[u8; 8] = b"3SKMTOP1";
const FRM_MAGIC: &[u8; 8] = b"3SKMFRM1";

/// Semantic part IDs used by `snake` (optional; basic renderers only need `albedo` and `roughness`).
pub const PART_DORSAL: u8 = 1;
pub const PART_FLANK: u8 = 2;
pub const PART_EYE: u8 = 10;
pub const PART_TONGUE: u8 = 11;

/// Interpolated surface appearance at a [`symplect3d::mesh::MeshHit`].
#[derive(Debug, Clone, Copy)]
pub struct SurfacePoint {
    /// Unlit linear sRGB albedo in `0.0..=1.0`.
    pub albedo: Vec3,
    /// Perceptual roughness in `0.0..=1.0`.
    pub roughness: f32,
    /// Semantic part identifier (`0` when not supplied).
    pub part_id: u8,
}

/// Static triangle connectivity and per-vertex appearance shared across frames.
#[derive(Debug, Clone)]
pub struct MeshTopology {
    pub vertex_count: usize,
    pub triangles: Vec<[u32; 3]>,
    pub albedo: Vec<Vec3>,
    pub roughness: Vec<f32>,
    pub part_id: Vec<u8>,
}

/// Per-frame vertex positions (in SI metres) and unit shading normals.
#[derive(Debug, Clone)]
pub struct MeshFrame {
    pub frame_index: u32,
    pub positions_m: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

fn bad(msg: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, msg)
}

fn read_u32(buf: &[u8], off: &mut usize) -> io::Result<u32> {
    let end = off.checked_add(4).ok_or_else(|| bad("unexpected EOF"))?;
    let slice = buf.get(*off..end).ok_or_else(|| bad("unexpected EOF"))?;
    *off = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32(buf: &[u8], off: &mut usize) -> io::Result<f32> {
    Ok(f32::from_bits(read_u32(buf, off)?))
}

fn read_vec3s(buf: &[u8], off: &mut usize, count: usize) -> io::Result<Vec<Vec3>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let x = read_f32(buf, off)?;
        let y = read_f32(buf, off)?;
        let z = read_f32(buf, off)?;
        out.push(Vec3::new(x, y, z));
    }
    Ok(out)
}

impl MeshTopology {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 20 || &bytes[..8] != TOP_MAGIC {
            return Err(bad("invalid 3SKMTOP1 header"));
        }
        let mut off = 8;
        let v_count = read_u32(&bytes, &mut off)? as usize;
        let t_count = read_u32(&bytes, &mut off)? as usize;
        let flags = read_u32(&bytes, &mut off)?;

        let mut triangles = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            let a = read_u32(&bytes, &mut off)?;
            let b = read_u32(&bytes, &mut off)?;
            let c = read_u32(&bytes, &mut off)?;
            if a as usize >= v_count || b as usize >= v_count || c as usize >= v_count {
                return Err(bad("triangle vertex index out of bounds"));
            }
            triangles.push([a, b, c]);
        }
        let albedo = read_vec3s(&bytes, &mut off, v_count)?;
        let mut roughness = Vec::with_capacity(v_count);
        for _ in 0..v_count {
            roughness.push(read_f32(&bytes, &mut off)?.clamp(0.02, 1.0));
        }
        let part_id = if (flags & 1) != 0 {
            let end = off
                .checked_add(v_count)
                .ok_or_else(|| bad("missing part_id array"))?;
            let slice = bytes
                .get(off..end)
                .ok_or_else(|| bad("missing part_id array"))?;
            slice.to_vec()
        } else {
            vec![0; v_count]
        };

        Ok(Self {
            vertex_count: v_count,
            triangles,
            albedo,
            roughness,
            part_id,
        })
    }

    /// Build a [`TriangleMesh`] in SI metres for one frame, ready for `symplect3d`.
    pub fn build_mesh<B: ComputeBackend + ?Sized>(
        &self,
        backend: &B,
        frame: &MeshFrame,
        surface_id: u16,
    ) -> io::Result<TriangleMesh> {
        if frame.positions_m.len() != self.vertex_count {
            return Err(bad("frame vertex_count does not match topology"));
        }
        let mesh = TriangleMesh::new_with(
            backend,
            frame.positions_m.clone(),
            self.triangles.clone(),
            surface_id,
        )?
        .with_shadow_offset_limit(0.00008)?;
        if frame.normals.len() == self.vertex_count {
            mesh.with_normals(frame.normals.clone())
        } else {
            Ok(mesh.with_smooth_normals())
        }
    }

    /// Interpolate linear albedo and roughness across the hit triangle using `bary`.
    #[inline]
    pub fn sample(&self, triangle_id: u32, bary: Vec2) -> SurfacePoint {
        let [i0, i1, i2] = self.triangles[triangle_id as usize].map(|i| i as usize);
        let w1 = bary.x;
        let w2 = bary.y;
        let w0 = 1.0 - w1 - w2;
        let albedo = self.albedo[i0] * w0 + self.albedo[i1] * w1 + self.albedo[i2] * w2;
        let roughness = self.roughness[i0] * w0 + self.roughness[i1] * w1 + self.roughness[i2] * w2;
        let part_id = if w0 >= w1 && w0 >= w2 {
            self.part_id[i0]
        } else if w1 >= w2 {
            self.part_id[i1]
        } else {
            self.part_id[i2]
        };
        SurfacePoint {
            albedo,
            roughness,
            part_id,
        }
    }
}

impl MeshFrame {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 20 || &bytes[..8] != FRM_MAGIC {
            return Err(bad("invalid 3SKMFRM1 header"));
        }
        let mut off = 8;
        let frame_index = read_u32(&bytes, &mut off)?;
        let v_count = read_u32(&bytes, &mut off)? as usize;
        let flags = read_u32(&bytes, &mut off)?;
        let positions_m = read_vec3s(&bytes, &mut off, v_count)?;
        let normals = if (flags & 1) != 0 {
            read_vec3s(&bytes, &mut off, v_count)?
        } else {
            Vec::new()
        };
        Ok(Self {
            frame_index,
            positions_m,
            normals,
        })
    }
}
