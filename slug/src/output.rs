//! Everything that is written to disk: PNG frames, the preview sheet, `metadata.json` and
//! the videos, which ffmpeg encodes from the frames.

use crate::{motion::*, render, util::*};
use std::{
    error::Error,
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
    process::Command,
};

pub const PREVIEW: &str = "slug-nobg-preview.png";
const WEBM: &str = "slug-nobg-alpha.webm";
const BLACK: &str = "slug-nobg-black.mp4";
const MASK: &str = "slug-nobg-mask.mp4";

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

/// Nine frames, evenly spread over the shot, on a checkerboard that shows transparency.
/// Also checks that all frames exist. Returns the size of the frames.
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
                // Mean of 3 by 3 pixels, with the color weighted by alpha.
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
                for (c, out) in color.iter().zip(&mut sheet[i..i + 3]) {
                    let v = (c + board * (9 * 255 - alpha) + 9 * 255 / 2) / (9 * 255);
                    *out = if edge { 40 } else { v as u8 };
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
        .args(["-color_primaries", "bt709", "-color_trc", "iec61966-2-1"])
        .args(["-colorspace", "bt709", "-color_range", "tv"])
        .args(["-threads", "3", "-map_metadata", "-1"])
        .arg(out);
    let status = command
        .status()
        .map_err(|e| format!("cannot run ffmpeg ({e}); install it and run --encode-only"))?;
    if !status.success() {
        return Err(format!("ffmpeg failed for {}", out.display()).into());
    }
    Ok(())
}

/// The three videos, all from the same frames.
pub fn videos(frames: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
    const TO_YUV: &str = "scale=out_color_matrix=bt709:out_range=tv";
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
    // Over black, the picture is the color times alpha.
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

/// What others need to match the camera, the scale and the light.
pub fn metadata(
    motion: &Motion,
    out: &Path,
    width: u32,
    height: u32,
) -> Result<(), Box<dyn Error>> {
    let cam = render::camera();
    let hfov = 2.0
        * (cam.tan_half_fov * width as f32 / height as f32)
            .atan()
            .to_degrees();
    let v = |p: Vec3| format!("[{:.3}, {:.3}, {:.3}]", p.x, p.y, p.z);
    // Once per second: where the snout and the tail are, in the world and in the picture.
    let track: Vec<String> = (0..=SECONDS as u32)
        .map(|second| {
            let frame = (second * FPS).min(FRAMES - 1);
            let t = frame as f32 / FPS as f32;
            let head = motion.head(t);
            let tail = motion.at(motion.arc(t) - LEN);
            let head = vec3(head.x, 2.0, head.y);
            let tail = vec3(tail.x, 0.5, tail.y);
            let px = |p| {
                let q = render::project(&cam, p, width, height);
                format!("[{:.0}, {:.0}]", q.x, q.y)
            };
            format!(
                "    {{ \"frame\": {frame}, \"head_mm\": {}, \"tail_mm\": {}, \"head_px\": {}, \"tail_px\": {} }}",
                v(head),
                v(tail),
                px(head),
                px(tail)
            )
        })
        .collect();
    let key = crate::light::key().dir;
    let rim = crate::light::rim().dir;
    let text = format!(
        r#"{{
  "subject": "slug",
  "author": "tuzuminami",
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
  "coordinates": {{
    "handedness": "right-handed",
    "up": "+Y",
    "forward_of_slug": "+X (to the right in the picture)",
    "towards_camera": "mostly +Z",
    "unit": "mm",
    "ground_plane": "y = 0 (not drawn)",
    "origin": "on the ground, in the middle of the way that the body sweeps"
  }},
  "slug_size_mm": {{
    "body_length": {LEN:.1},
    "body_width_max": 11.7,
    "body_height_max": 8.5,
    "lowest_point_y": -0.35,
    "eye_tentacle_length": 10.2,
    "note": "Real size. Width and height change by a few percent with the crawl."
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
    "distance_mm": {DISTANCE:.1}
  }},
  "lights": {{
    "note": "Unit vectors from the slug towards the light.",
    "key_direction": {key},
    "rim_direction": {rim},
    "ambient": "pale overcast sky above, dim warm ground below"
  }},
  "track": [
{track}
  ]
}}
"#,
        position = v(cam.position),
        target = v(render::CAMERA_TARGET),
        VFOV = render::VERTICAL_FOV_DEG,
        AZIMUTH = render::CAMERA_AZIMUTH_DEG,
        ELEVATION = render::CAMERA_ELEVATION_DEG,
        DISTANCE = render::CAMERA_DISTANCE,
        key = v(key),
        rim = v(rim),
        track = track.join(",\n"),
    );
    std::fs::write(out, text)?;
    Ok(())
}
