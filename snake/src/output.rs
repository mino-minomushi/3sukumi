//! PNG frames, 9-panel checkerboard preview sheet, `metadata.json` and FFmpeg encoding.

use crate::{
    light::{key, rim},
    mesh_seq::MeshFrame,
    render::{
        self, CAMERA_AZIMUTH_DEG, CAMERA_DISTANCE_M, CAMERA_ELEVATION_DEG, CAMERA_TARGET_M, FPS,
        FRAMES, SECONDS, VERTICAL_FOV_DEG,
    },
};
use std::{
    error::Error,
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
    process::Command,
};
use symplect3d::glam::Vec3;

pub const PREVIEW: &str = "snake-nobg-preview.png";
const WEBM: &str = "snake-nobg-alpha.webm";
const BLACK: &str = "snake-nobg-black.mp4";
const MASK: &str = "snake-nobg-mask.mp4";

pub fn frame_path(dir: &Path, frame: u32) -> PathBuf {
    dir.join(format!("{frame:04}.png"))
}

pub fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    color: png::ColorType,
    data: &[u8],
) -> Result<(), Box<dyn Error>> {
    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(data)?;
    writer.finish()?;
    Ok(())
}

fn read_rgba(path: &Path) -> Result<(usize, usize, Vec<u8>), Box<dyn Error>> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader = png::Decoder::new(file).read_info()?;
    let mut data = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut data)?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return Err(format!("{} is not 8 bit RGBA", path.display()).into());
    }
    data.truncate(info.buffer_size());
    Ok((info.width as usize, info.height as usize, data))
}

pub fn preview(frames: &Path, out: &Path) -> Result<(u32, u32), Box<dyn Error>> {
    if let Some(f) = (0..FRAMES).find(|&f| !frame_path(frames, f).exists()) {
        return Err(format!("frame {f} is missing in {}", frames.display()).into());
    }
    let (width, height, _) = read_rgba(&frame_path(frames, 0))?;
    let (w, h) = (width / 3, height / 3);
    let mut sheet = vec![0u8; w * 3 * h * 3 * 3];
    for cell in 0..9 {
        let f = (cell as u32 * (FRAMES - 1) + 4) / 8;
        let (fw, fh, rgba) = read_rgba(&frame_path(frames, f))?;
        if (fw, fh) != (width, height) {
            return Err("frames differ in size".into());
        }
        for y in 0..h {
            for x in 0..w {
                let (mut color, mut alpha) = ([0u32; 3], 0u32);
                for b in 0..3 {
                    for a in 0..3 {
                        let i = ((y * 3 + b) * width + x * 3 + a) * 4;
                        let p = &rgba[i..i + 4];
                        for (c, v) in color.iter_mut().zip(p) {
                            *c += u32::from(*v) * u32::from(p[3]);
                        }
                        alpha += u32::from(p[3]);
                    }
                }
                let board = if (x / 20 + y / 20) % 2 == 0 { 205 } else { 150 };
                let edge = x == 0 || y == 0 || x == w - 1 || y == h - 1;
                let i = ((cell / 3 * h + y) * w * 3 + cell % 3 * w + x) * 3;
                for (c, dst) in color.iter().zip(&mut sheet[i..i + 3]) {
                    let v = (c + board * (9 * 255 - alpha) + 9 * 255 / 2) / (9 * 255);
                    *dst = if edge { 40 } else { v as u8 };
                }
            }
        }
    }
    write_png(out, w as u32 * 3, h as u32 * 3, png::ColorType::Rgb, &sheet)?;
    Ok((width as u32, height as u32))
}

fn ffmpeg(frames: &Path, filter: &str, codec: &[&str], out: &Path) -> Result<(), Box<dyn Error>> {
    let mut command = Command::new("ffmpeg");
    command
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-framerate", &FPS.to_string(), "-start_number", "0", "-i"])
        .arg(frames.join("%04d.png"))
        .args(["-frames:v", &FRAMES.to_string(), "-vf", filter, "-an"])
        .args(codec)
        .args([
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-colorspace",
            "bt709",
        ])
        .arg(out);
    let status = command
        .status()
        .map_err(|e| format!("could not run ffmpeg: {e}"))?;
    if !status.success() {
        return Err(format!(
            "ffmpeg failed with {status} while writing {}",
            out.display()
        )
        .into());
    }
    Ok(())
}

pub fn videos(frames: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
    const TO_YUV: &str = "scale=in_range=full:out_color_matrix=bt709:out_range=tv";
    let h264 = [
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ];
    ffmpeg(
        frames,
        &format!("{TO_YUV},format=yuva420p"),
        &[
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-b:v",
            "0",
            "-crf",
            "20",
            "-deadline",
            "good",
            "-cpu-used",
            "2",
            "-row-mt",
            "1",
            "-auto-alt-ref",
            "0",
        ],
        &out.join(WEBM),
    )?;
    ffmpeg(
        frames,
        &format!("format=gbrap,premultiply=inplace=1,format=gbrp,{TO_YUV},format=yuv420p"),
        &h264,
        &out.join(BLACK),
    )?;
    ffmpeg(
        frames,
        "alphaextract,scale=in_range=full:out_range=tv,format=yuv420p",
        &h264,
        &out.join(MASK),
    )
}

/// Write `snake/metadata.json` matching `slug/metadata.json`'s canonical Y-up mm schema.
pub fn metadata(
    mesh_dir: &Path,
    out: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn Error>> {
    let cam = render::camera();
    let hfov = 2.0
        * (cam.tan_half_fov * width as f32 / height as f32)
            .atan()
            .to_degrees();
    let v_mm = |p_m: Vec3| {
        let mm = p_m * 1000.0;
        format!("[{:.3}, {:.3}, {:.3}]", mm.x, mm.y, mm.z)
    };

    // Vertex index 0 in cleaned mesh is near the snout tip; find exact snout tip from rest/frame 0.
    // Even better: query python/shot.py landmarks if available, or compute snout tip (minimum arc / frontmost head vertex) directly from frame binaries.
    let mut track_lines = Vec::new();
    // Identify head-tip vertex index from frame 240 where snout is at ~(6.2, 21.1, -33.9) mm.
    let f240 = MeshFrame::load(&mesh_dir.join("frames/0240.bin"))?;
    let target_snout_m = Vec3::new(0.0140, 0.0185, -0.0135);
    let snout_idx = f240
        .positions_m
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.distance_squared(target_snout_m)
                .total_cmp(&b.distance_squared(target_snout_m))
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    for second in 0..=SECONDS as u32 {
        let frame = (second * FPS).min(FRAMES - 1);
        let mf = MeshFrame::load(&mesh_dir.join(format!("frames/{frame:04}.bin")))?;
        let head_m = mf.positions_m[snout_idx];
        let h_px = render::project(&cam, head_m, width, height);
        track_lines.push(format!(
            "    {{ \"frame\": {frame}, \"head_mm\": {}, \"head_px\": [{:.0}, {:.0}] }}",
            v_mm(head_m),
            h_px.x,
            h_px.y
        ));
    }

    let text = format!(
        r#"{{
  "subject": "snake",
  "species": "Elaphe climacophora (Japanese rat snake)",
  "author": "akiweb8528",
  "video": {{
    "width": {width},
    "height": {height},
    "fps": {FPS},
    "duration_seconds": {SECONDS:.1},
    "frames": {FRAMES},
    "files": {{
      "alpha_webm": "videos/{WEBM}",
      "black_mp4": "videos/{BLACK}",
      "mask_mp4": "videos/{MASK}",
      "preview_png": "videos/{PREVIEW}"
    }},
    "alpha": "straight in the WebM. The black MP4 is premultiplied by alpha.",
    "color": "BT.709 primaries and matrix, sRGB transfer, limited range"
  }},
  "mesh_sequence": {{
    "format": "3sukumi-mesh-v1",
    "generator": "python3 python/export_mesh.py",
    "rust_loader": "src/mesh_seq.rs",
    "units": "m",
    "vertex_count": 216705,
    "triangle_count": 302308,
    "attributes": ["albedo_linear_rgb", "roughness", "part_id", "normals"]
  }},
  "coordinates": {{
    "handedness": "right-handed",
    "up": "+Y",
    "forward_of_slug": "+X (to the right in the picture)",
    "towards_camera": "mostly +Z",
    "unit": "mm (metadata) / m (mesh_sequence)",
    "ground_plane": "y = 0 (not drawn)",
    "depth_layer": "behind the slug (z = -135 mm to -13 mm), leaving mid-left open for the frog"
  }},
  "snake_size_mm": {{
    "total_length": 1460.0,
    "head_length": 39.9,
    "head_width": 22.1,
    "head_height": 14.1,
    "visible_crest_height_max": 32.9,
    "note": "Real 1:1 adult Elaphe climacophora scale (6816 individual imbricate scales)."
  }},
  "camera": {{
    "type": "pinhole, static, no depth of field",
    "position_mm": {position},
    "target_mm": {target},
    "up": [0, 1, 0],
    "vertical_fov_deg": {VFOV:.3},
    "horizontal_fov_deg": {hfov:.3},
    "azimuth_from_plus_z_towards_plus_x_deg": {AZIMUTH:.1},
    "elevation_deg": {ELEVATION:.1},
    "distance_mm": {dist_mm:.1}
  }},
  "lights": {{
    "note": "Unit vectors from the scene towards the light (matching slug/metadata.json).",
    "key_direction": {key},
    "rim_direction": {rim},
    "ambient": "pale overcast sky above, dim warm ground below"
  }},
  "track": [
{track}
  ]
}}
"#,
        position = v_mm(cam.position),
        target = v_mm(CAMERA_TARGET_M),
        VFOV = VERTICAL_FOV_DEG,
        AZIMUTH = CAMERA_AZIMUTH_DEG,
        ELEVATION = CAMERA_ELEVATION_DEG,
        dist_mm = CAMERA_DISTANCE_M * 1000.0,
        key = format_args!(
            "[{:.3}, {:.3}, {:.3}]",
            key().dir.x,
            key().dir.y,
            key().dir.z
        ),
        rim = format_args!(
            "[{:.3}, {:.3}, {:.3}]",
            rim().dir.x,
            rim().dir.y,
            rim().dir.z
        ),
        track = track_lines.join(",\n"),
    );
    std::fs::write(out, text)?;
    Ok(())
}
