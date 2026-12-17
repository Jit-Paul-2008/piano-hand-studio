#!/usr/bin/env python3
"""Piano Hand Studio: one command line for every song.

  python studio.py setup                       download free tools/assets that are not in git (SoundFont)
  python studio.py new <slug> <file.mid> --title "..."   create songs/<slug>/
  python studio.py plan <slug>                 fingering + hand motion -> build/<slug>/plan.json
  python studio.py audio <slug>                piano audio -> build/<slug>/audio.wav
  python studio.py render <slug> [--chunk i/n] Blender frames -> build/<slug>/frames/
  python studio.py compose <slug>              frames + audio + wordmark -> build/<slug>/<slug>.mp4
  python studio.py all <slug>                  everything above, locally
  python studio.py matrix <slug>               JSON chunk list for GitHub Actions

Common option: --preset preview|final (default: the song's own preset).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SF2_URL = "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz"


# ------------------------------------------------------------------ config
def song_cfg(slug: str) -> dict:
    d = ROOT / "songs" / slug
    if not (d / "song.toml").exists():
        sys.exit(f"songs/{slug}/song.toml not found (python studio.py new {slug} file.mid)")
    cfg = tomllib.loads((d / "song.toml").read_text())
    cfg.setdefault("midi", "song.mid")
    cfg.setdefault("preset", "final")
    cfg.setdefault("lead_in", 2.0)
    cfg.setdefault("tail", 2.5)
    cfg.setdefault("look", {})
    cfg["dir"] = d
    cfg["slug"] = slug
    return cfg


def preset_cfg(name: str) -> dict:
    presets = tomllib.loads((ROOT / "presets.toml").read_text())
    if name not in presets:
        sys.exit(f"unknown preset {name!r}; have {list(presets)}")
    return presets[name]


def channel_cfg() -> dict:
    p = ROOT / "channel.toml"
    return tomllib.loads(p.read_text()) if p.exists() else {}


def build_dir(slug: str, preset: str) -> Path:
    d = ROOT / "build" / slug / preset
    d.mkdir(parents=True, exist_ok=True)
    return d


def blender_bin() -> str:
    b = os.environ.get("BLENDER") or str(ROOT / ".tools" / "blender" / "blender")
    if not Path(b).exists() and not shutil.which(b):
        sys.exit(f"Blender not found at {b}; set BLENDER=/path/to/blender")
    return b


def hand_asset() -> Path:
    for name in ("piano_hands_bare.blend", "piano_hands.blend"):
        if (ROOT / "assets" / name).exists():
            return ROOT / "assets" / name
    sys.exit("no hand asset in assets/ (build it with scripts/build_hand_asset.py)")


# ------------------------------------------------------------------ steps
def cmd_setup(a):
    from studio.audio import SF2_DIR
    if list(SF2_DIR.rglob("*.sf2")):
        print("SoundFont present")
        return
    SF2_DIR.mkdir(parents=True, exist_ok=True)
    tar = SF2_DIR / "salamander.tar.xz"
    print("downloading Salamander Grand Piano SF2 (~310 MB, CC-BY 3.0)...")
    urllib.request.urlretrieve(SF2_URL, tar)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(SF2_DIR)], check=True)
    tar.unlink()
    print("ok")


def cmd_new(a):
    d = ROOT / "songs" / a.slug
    if d.exists():
        sys.exit(f"songs/{a.slug} already exists")
    d.mkdir(parents=True)
    shutil.copy(a.midi, d / "song.mid")
    tmpl = (ROOT / "songs" / "_template" / "song.toml").read_text()
    title = a.title or a.slug.replace("-", " ").title()
    tmpl = tmpl.replace('title = "Song title"', f"title = {json.dumps(title)}")
    (d / "song.toml").write_text(tmpl)
    print(f"created songs/{a.slug}/ — edit song.toml (composer, arrangement), then: python studio.py plan {a.slug}")


def _plan_path(cfg, preset):
    return build_dir(cfg["slug"], preset) / "plan.json"


def cmd_plan(a):
    from studio.midi_io import read_midi
    from studio.motion import build_plan
    cfg = song_cfg(a.slug)
    preset = a.preset or cfg["preset"]
    pc = preset_cfg(preset)
    notes = read_midi(cfg["dir"] / cfg["midi"], offset=cfg["lead_in"])
    if not notes:
        sys.exit("no notes in MIDI")
    duration = max(n.end for n in notes) + cfg["tail"]
    if pc.get("max_seconds"):
        duration = min(duration, float(pc["max_seconds"]))
        notes = [n for n in notes if n.start < duration - 0.3]
    plan = build_plan(notes, int(pc["fps"]), duration)
    plan["song"] = {k: v for k, v in cfg.items() if k not in ("dir",)}
    plan["preset"] = preset
    out = _plan_path(cfg, preset)
    out.write_text(json.dumps(plan))
    misses = {s: plan["hands"][s]["p95_miss_mm"] for s in "LR"}
    print(f"plan: {len(notes)} notes, {plan['n_frames']} frames ({duration:.1f} s), "
          f"fingertip error p95 {misses} mm -> {out.relative_to(ROOT)}")


def _load_plan(cfg, preset):
    p = _plan_path(cfg, preset)
    if not p.exists():
        sys.exit(f"{p.relative_to(ROOT)} missing: run plan first")
    return json.loads(p.read_text())


def cmd_audio(a):
    from studio import audio
    cfg = song_cfg(a.slug)
    preset = a.preset or cfg["preset"]
    plan = _load_plan(cfg, preset)
    out = build_dir(a.slug, preset) / "audio.wav"
    audio.render(cfg["dir"] / cfg["midi"], out, cfg["lead_in"], plan["duration"])
    print(f"audio -> {out.relative_to(ROOT)}")


def chunks(n_frames: int, per: int) -> list[tuple[int, int]]:
    k = max(1, math.ceil(n_frames / per))
    k = min(k, 250)  # GitHub matrix limit is 256 jobs
    size = math.ceil(n_frames / k)
    return [(1 + i * size, min(n_frames, (i + 1) * size)) for i in range(k)]


def cmd_matrix(a):
    cfg = song_cfg(a.slug)
    preset = a.preset or cfg["preset"]
    plan = _load_plan(cfg, preset)
    ch = chunks(plan["n_frames"], int(preset_cfg(preset)["chunk_frames"]))
    print(json.dumps({"chunk": [f"{s}-{e}" for s, e in ch]}))


def cmd_render(a):
    cfg = song_cfg(a.slug)
    preset = a.preset or cfg["preset"]
    pc = preset_cfg(preset)
    plan_p = _plan_path(cfg, preset)
    plan = _load_plan(cfg, preset)
    if a.frames:
        rng = a.frames
    elif a.chunk:
        i, n = (int(v) for v in a.chunk.split("/"))
        s, e = chunks(plan["n_frames"], math.ceil(plan["n_frames"] / n))[i - 1]
        rng = f"{s}-{e}"
    else:
        rng = f"1-{plan['n_frames']}"
    frames = build_dir(a.slug, preset) / "frames"
    frames.mkdir(exist_ok=True)
    cmd = [blender_bin(), "-b", str(hand_asset()), "--python", str(ROOT / "blender" / "render_scene.py"), "--",
           "--plan", str(plan_p), "--out", str(frames), "--res", pc["res"], "--samples", str(pc["samples"]),
           "--motion-blur", str(int(pc.get("motion_blur", True))), "--frames", rng,
           "--look", json.dumps(cfg.get("look", {}))]
    print("render frames", rng)
    subprocess.run(cmd, check=True)


def wordmark_png(text: str, width: int, height: int, opacity: float, out: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    spaced = "   ".join(" ".join(w) for w in text.upper().split())
    size = max(12, int(height * 0.032))
    font = None
    for cand in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(cand).exists():
            font = ImageFont.truetype(cand, size)
            break
    font = font or ImageFont.load_default(size=size)
    d = ImageDraw.Draw(img)
    w = d.textlength(spaced, font=font)
    d.text(((width - w) / 2, height * 0.93 - size / 2), spaced, font=font, fill=(235, 230, 255, int(255 * opacity)))
    img.save(out)
    return out


def cmd_compose(a):
    cfg = song_cfg(a.slug)
    preset = a.preset or cfg["preset"]
    pc = preset_cfg(preset)
    bd = build_dir(a.slug, preset)
    plan = _load_plan(cfg, preset)
    frames = sorted((bd / "frames").glob("f_*.png"))
    if len(frames) < plan["n_frames"]:
        print(f"warning: {len(frames)}/{plan['n_frames']} frames present")
    w, h = (int(v) for v in pc["res"].split("x"))
    ch = channel_cfg()
    out = bd / f"{a.slug}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(pc["fps"]), "-start_number", "1",
           "-i", str(bd / "frames" / "f_%04d.png")]
    audio = bd / "audio.wav"
    if audio.exists():
        cmd += ["-i", str(audio)]
    fc = "[0:v]format=yuv420p[v]"
    if ch.get("wordmark"):
        wm = wordmark_png(ch["wordmark"], w, h, float(ch.get("wordmark_opacity", 0.55)), bd / "wordmark.png")
        cmd += ["-i", str(wm)]
        wm_idx = 2 if audio.exists() else 1
        fc = f"[0:v][{wm_idx}:v]overlay=0:0,format=yuv420p[v]"
    cmd += ["-filter_complex", fc, "-map", "[v]"]
    if audio.exists():
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "256k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    print(f"video -> {out.relative_to(ROOT)}")
    write_description(cfg, bd)


def write_description(cfg, bd: Path):
    lines = [cfg.get("title", cfg["slug"]), ""]
    if cfg.get("composer"):
        lines.append(f"Composer: {cfg['composer']}")
    if cfg.get("arrangement"):
        lines.append(f"Arrangement: {cfg['arrangement']}")
    lines += ["", "Piano sound: Salamander Grand Piano by Alexander Holm (CC-BY 3.0)",
              "Hands and video are computer-generated (Blender, MakeHuman/MPFB CC0 assets)."]
    (bd / "description.txt").write_text("\n".join(lines) + "\n")


def cmd_all(a):
    cmd_plan(a)
    cmd_audio(a)
    cmd_render(a)
    cmd_compose(a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    s = sub.add_parser("new")
    s.add_argument("slug")
    s.add_argument("midi")
    s.add_argument("--title", default="")
    for name in ("plan", "audio", "render", "compose", "all", "matrix"):
        s = sub.add_parser(name)
        s.add_argument("slug")
        s.add_argument("--preset", default="")
        if name in ("render", "all"):
            s.add_argument("--chunk", default="", help="i/n: render the i-th of n equal parts")
            s.add_argument("--frames", default="", help="explicit range, e.g. 1-120")
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
