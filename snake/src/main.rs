//! Loads the `3sukumi-mesh-v1` Japanese rat snake sequence into `symplect3d` v0.3.0,
//! renders transparent RGBA frames, encodes `videos/`, and optionally renders a
//! Beauty | Clay ground-shadow split frame via `symplect3d::render::try_render_with`.

mod light;
mod mesh_seq;
mod output;
mod render;

use mesh_seq::{MeshFrame, MeshTopology};
use render::FRAMES;
use std::{
    error::Error,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const USAGE: &str = "options:
  --frames LIST            frames such as 0,180,359 or 0..120, default: all 360
  --size WxH               default 1920x1080
  --samples N              samples per pixel, default 16
  --mesh-dir DIR           where topology.bin and frames/*.bin live, default: mesh/
  --frames-dir DIR         where RGBA PNGs go, default: frames/
  --resume                 keep PNG frames already on disk
  --no-encode              render PNGs only
  --encode-only            encode videos from PNGs on disk
  --clay-shadow-demo PATH  render a Beauty | Clay + 3D ground shadow split PNG for frame[0]";

struct Options {
    frames: Vec<u32>,
    width: u32,
    height: u32,
    samples: u32,
    mesh_dir: PathBuf,
    frames_dir: PathBuf,
    resume: bool,
    render: bool,
    encode: bool,
    clay_demo: Option<PathBuf>,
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

fn options(root: &Path) -> Result<Options, Box<dyn Error>> {
    let mut o = Options {
        frames: (0..FRAMES).collect(),
        width: 1920,
        height: 1080,
        samples: 16,
        mesh_dir: root.join("mesh"),
        frames_dir: root.join("frames"),
        resume: false,
        render: true,
        encode: true,
        clay_demo: None,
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
            "--mesh-dir" => o.mesh_dir = value()?.into(),
            "--frames-dir" => o.frames_dir = value()?.into(),
            "--resume" => o.resume = true,
            "--no-encode" => o.encode = false,
            "--encode-only" => o.render = false,
            "--clay-shadow-demo" => {
                o.clay_demo = Some(value()?.into());
                o.encode = false;
            }
            _ => return Err(USAGE.into()),
        }
    }
    let even = |v: u32| (48..=7680).contains(&v) && v % 2 == 0;
    if !even(o.width) || !even(o.height) || !(1..=64).contains(&o.samples) {
        return Err("width and height must be even, samples from 1 to 64".into());
    }
    if o.render && o.frames.len() != FRAMES as usize {
        o.encode = false;
    }
    Ok(o)
}

fn ensure_meshes(root: &Path, mesh_dir: &Path, frames: &[u32]) -> Result<(), Box<dyn Error>> {
    let top_ok = mesh_dir.join("topology.bin").exists();
    let missing: Vec<String> = frames
        .iter()
        .filter(|&&f| !mesh_dir.join(format!("frames/{f:04}.bin")).exists())
        .map(u32::to_string)
        .collect();
    if top_ok && missing.is_empty() {
        return Ok(());
    }
    let spec = if missing.len() == FRAMES as usize || !top_ok && frames.len() == FRAMES as usize {
        format!("0..{FRAMES}")
    } else {
        frames
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let py = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
    println!("exporting missing mesh frames via {py} python/export_mesh.py --frames {spec}");
    let status = Command::new(&py)
        .arg(root.join("python/export_mesh.py"))
        .args(["--frames", &spec, "--out"])
        .arg(mesh_dir)
        .arg("--resume")
        .status()
        .map_err(|e| format!("failed to invoke {py}: {e}"))?;
    if !status.success() {
        return Err(format!("python/export_mesh.py exited with {status}").into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_else(|| ".".into()));
    let o = options(&root)?;
    let clock = Instant::now();

    if let Some(demo_out) = &o.clay_demo {
        let f = o.frames[0];
        ensure_meshes(&root, &o.mesh_dir, &[f])?;
        let topology = MeshTopology::load(&o.mesh_dir.join("topology.bin"))?;
        let world = render::World::new(topology);
        let mf = MeshFrame::load(&o.mesh_dir.join(format!("frames/{f:04}.bin")))?;
        let split = render::render_clay_shadow_split(&world, &mf, o.width, o.height, o.samples)?;
        if let Some(parent) = demo_out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        split.save_png(demo_out)?;
        println!(
            "clay+shadow split written to {} in {:.2} s",
            demo_out.display(),
            clock.elapsed().as_secs_f32()
        );
        return Ok(());
    }

    if o.render {
        ensure_meshes(&root, &o.mesh_dir, &o.frames)?;
        let topology = MeshTopology::load(&o.mesh_dir.join("topology.bin"))?;
        let world = render::World::new(topology);
        std::fs::create_dir_all(&o.frames_dir)?;
        println!("prepared in {:.1} s", clock.elapsed().as_secs_f32());
        for (done, &f) in o.frames.iter().enumerate() {
            let path = output::frame_path(&o.frames_dir, f);
            if o.resume && path.exists() {
                continue;
            }
            let one = Instant::now();
            let mf = MeshFrame::load(&o.mesh_dir.join(format!("frames/{f:04}.bin")))?;
            let rgba = render::frame_rgba(&world, &mf, o.width, o.height, o.samples)?;
            let part = path.with_extension("tmp");
            output::write_png(&part, o.width, o.height, png::ColorType::Rgba, &rgba)?;
            std::fs::rename(&part, &path)?;
            if (done + 1) % 24 == 0 || done + 1 == o.frames.len() || o.frames.len() <= 8 {
                println!(
                    "frame {f:3} ({}/{}) {:.2} s",
                    done + 1,
                    o.frames.len(),
                    one.elapsed().as_secs_f32()
                );
            }
        }
        println!("rendered in {:.1} s", clock.elapsed().as_secs_f32());
    }
    if o.encode {
        ensure_meshes(
            &root,
            &o.mesh_dir,
            &[
                0, 24, 48, 72, 96, 120, 144, 168, 192, 216, 240, 264, 288, 312, 336, 359,
            ],
        )?;
        let videos = root.join("videos");
        std::fs::create_dir_all(&videos)?;
        let (width, height) = output::preview(&o.frames_dir, &videos.join(output::PREVIEW))?;
        output::metadata(&o.mesh_dir, &root.join("metadata.json"), width, height)?;
        output::videos(&o.frames_dir, &videos)?;
        println!("videos written to {}", videos.display());
    }
    Ok(())
}
