//! Renders the slug with a transparent background and encodes the videos.
//!
//! ```text
//! cargo run --release                       # all 360 frames, preview, videos, metadata
//! cargo run --release -- --frames 0,180     # some frames only, as PNG
//! cargo run --release -- --frames 0..120    # a part of the shot (end excluded)
//! cargo run --release -- --encode-only      # videos from the frames on disk
//! ```
mod beads;
mod body;
mod light;
mod motion;
mod output;
mod render;
mod skin;
mod util;

use motion::FRAMES;
use std::{error::Error, path::PathBuf, time::Instant};

const USAGE: &str = "options:
  --frames LIST     frames such as 0,180,359 or 0..120, default: all 360
  --size WxH        default 1920x1080
  --samples N       samples per pixel, default 16
  --frames-dir DIR  where the RGBA PNGs go, default: frames/
  --resume          keep frames that are on disk already
  --no-encode       render only
  --encode-only     encode the frames on disk";

struct Options {
    frames: Vec<u32>,
    width: u32,
    height: u32,
    samples: u32,
    frames_dir: PathBuf,
    resume: bool,
    render: bool,
    encode: bool,
}

fn parse_frames(spec: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut list = Vec::new();
    for part in spec.split(',') {
        match part.split_once("..") {
            Some((a, b)) => list.extend(a.parse::<u32>()?..b.parse::<u32>()?),
            None => list.push(part.parse()?),
        }
    }
    list.sort_unstable();
    list.dedup();
    if list.is_empty() || list.iter().any(|&f| f >= FRAMES) {
        return Err(format!("frames must lie in 0..{FRAMES}").into());
    }
    Ok(list)
}

fn options(root: &std::path::Path) -> Result<Options, Box<dyn Error>> {
    let mut o = Options {
        frames: (0..FRAMES).collect(),
        width: 1920,
        height: 1080,
        samples: 16,
        frames_dir: root.join("frames"),
        resume: false,
        render: true,
        encode: true,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match arg.as_str() {
            "--frames" => o.frames = parse_frames(&value()?)?,
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or(USAGE)?;
                (o.width, o.height) = (w.parse()?, h.parse()?);
            }
            "--samples" => o.samples = value()?.parse()?,
            "--frames-dir" => o.frames_dir = value()?.into(),
            "--resume" => o.resume = true,
            "--no-encode" => o.encode = false,
            "--encode-only" => o.render = false,
            _ => return Err(USAGE.into()),
        }
    }
    let even = |v: u32| (48..=7680).contains(&v) && v % 2 == 0;
    if !even(o.width) || !even(o.height) || !(1..=64).contains(&o.samples) {
        return Err("width and height must be even, samples from 1 to 64".into());
    }
    // Videos need the whole shot.
    if o.render && o.frames.len() != FRAMES as usize {
        o.encode = false;
    }
    Ok(o)
}

fn main() -> Result<(), Box<dyn Error>> {
    // `cargo run` names the directory of the crate, wherever it is called from.
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_else(|| ".".into()));
    let o = options(&root)?;
    let clock = Instant::now();
    let world = render::World::new()?;
    if o.render {
        std::fs::create_dir_all(&o.frames_dir)?;
        println!("prepared in {:.1} s", clock.elapsed().as_secs_f32());
        for (done, &f) in o.frames.iter().enumerate() {
            let path = output::frame_path(&o.frames_dir, f);
            if o.resume && path.exists() {
                continue;
            }
            let one = Instant::now();
            let rgba = render::frame(&world, f, o.width, o.height, o.samples)?;
            // A stopped run leaves no half written frame behind.
            let part = path.with_extension("tmp");
            output::write_png(&part, o.width, o.height, png::ColorType::Rgba, &rgba)?;
            std::fs::rename(&part, &path)?;
            println!(
                "frame {f:3} ({}/{}) {:.2} s",
                done + 1,
                o.frames.len(),
                one.elapsed().as_secs_f32()
            );
        }
        println!("rendered in {:.1} s", clock.elapsed().as_secs_f32());
    }
    if o.encode {
        let videos = root.join("videos");
        std::fs::create_dir_all(&videos)?;
        let (width, height) = output::preview(&o.frames_dir, &videos.join(output::PREVIEW))?;
        output::metadata(&world.motion, &root.join("metadata.json"), width, height)?;
        output::videos(&o.frames_dir, &videos)?;
        println!("videos written to {}", videos.display());
    }
    Ok(())
}
