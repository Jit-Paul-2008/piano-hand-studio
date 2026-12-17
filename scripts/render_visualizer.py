#!/usr/bin/env python3
"""Render the glowing Synthesia-style falling-note + particle layer and composite with Blender frames."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from midi_fingering import BLACK_KEY_WIDTH_M, KEY_GEOMS, MIDI_MAX, MIDI_MIN, WHITE_KEY_WIDTH_M


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_light_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class ParticleSystem:
    """Lightweight deterministic particle burst generator at note strike positions."""

    def __init__(self, notes: list[dict], seed: int = 123):
        self.rng = np.random.default_rng(seed)
        self.bursts = []
        for n in notes:
            count = 10 + int((n["velocity"] / 127.0) * 14)
            angles = self.rng.uniform(-math.pi * 0.88, -math.pi * 0.12, count)
            speeds = self.rng.uniform(22.0, 95.0, count)
            lifetimes = self.rng.uniform(0.35, 0.95, count)
            radii = self.rng.uniform(1.2, 3.4, count)
            jx = self.rng.uniform(-6.0, 6.0, count)
            self.bursts.append(
                {
                    "t0": n["start"],
                    "pitch": n["pitch"],
                    "vx": np.cos(angles) * speeds,
                    "vy": np.sin(angles) * speeds - 28.0,
                    "life": lifetimes,
                    "rad": radii,
                    "jx": jx,
                }
            )


def render_and_composite(
    plan_path: Path,
    blender_dir: Path,
    audio_path: Path,
    out_mp4: Path,
    title: str = "Nocturne in C Minor",
    subtitle: str = "PIANO HAND STUDIO",
    watermark: str = "PIANO HAND STUDIO",
    res_x: int = 1280,
    res_y: int = 720,
    lookahead_s: float = 2.4,
    vfx_dir: Path | None = None,
    preview_frames: list[int] | None = None,
    preview_dir: Path | None = None,
    no_hands: bool = False,
) -> None:
    plan = json.loads(plan_path.read_text())
    fps = plan["fps"]
    n_frames = plan["n_frames"]
    notes = plan["notes"]

    # Camera math matching build_blender_scene.py (loc=(0, cam_y, 1.820), lens=50mm, sensor=36mm)
    cam_z = 1.820
    cam_y = 0.250 if no_hands else 0.135
    world_w = cam_z * (36.0 / 50.0)
    world_h = world_w * (res_y / res_x)
    y_top = cam_y + world_h * 0.5
    key_back_y = 0.153
    hit_y = int(round(res_y * (y_top - key_back_y) / world_h))

    # Precompute pixel X bounds for all 88 keys
    key_px: dict[int, tuple[int, int, int, bool]] = {}
    for p in range(MIDI_MIN, MIDI_MAX + 1):
        kg = KEY_GEOMS[p]
        kw = BLACK_KEY_WIDTH_M if kg.is_black else WHITE_KEY_WIDTH_M * 0.88
        cx = res_x * (0.5 + kg.x / world_w)
        hw = 0.5 * res_x * kw / world_w
        key_px[p] = (int(round(cx - hw)), int(round(cx + hw)), int(round(cx)), kg.is_black)

    # Octave C markers (C1..C8)
    octave_xs = [key_px[p][0] for p in range(24, MIDI_MAX + 1, 12) if p in key_px]

    ps = ParticleSystem(notes)
    font_title = load_font(int(res_y * 0.075))
    font_sub = load_light_font(int(res_y * 0.032))
    font_wm = load_light_font(int(res_y * 0.018))

    # Pre-render centered wide-tracked classic serif watermark directly below the keyboard
    wm_layer = Image.new("RGBA", (res_x, res_y), (0, 0, 0, 0))
    if watermark.strip():
        wm_draw = ImageDraw.Draw(wm_layer)
        wm_text = " ".join(watermark.strip().upper())
        bbox = wm_draw.textbbox((0, 0), wm_text, font=font_wm)
        tw = bbox[2] - bbox[0]
        wm_draw.text(
            ((res_x - tw) // 2, int(res_y * (0.915 if no_hands else 0.942))),
            wm_text,
            font=font_wm,
            fill=(205, 198, 215, 128 if no_hands else 108),
        )

    # Open FFmpeg rawvideo pipe + audio mux (unless saving single PNG previews)
    proc = None
    if preview_frames is None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{res_x}x{res_y}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(audio_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
    elif preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    px_per_sec = hit_y / lookahead_s
    scale_res = res_y / 720.0

    # Feathered vertical mask for Three.js VFX so bloom stops softly just onto the back edge of keys
    feather_y = np.ones((res_y, 1, 1), dtype=np.float32)
    cut0 = max(0, hit_y - int(4 * scale_res))
    cut1 = min(res_y, hit_y + int(22 * scale_res))
    if cut1 > cut0:
        feather_y[cut0:cut1, 0, 0] = np.linspace(1.0, 0.0, cut1 - cut0, dtype=np.float32) ** 1.6
    feather_y[cut1:, 0, 0] = 0.0

    # Subtle real-camera vignette & film grain LUT for natural dark-room realism
    yy, xx = np.mgrid[0:res_y, 0:res_x].astype(np.float32)
    nx = (xx / res_x - 0.5) * 2.0
    ny = (yy / res_y - 0.5) * 2.0
    vignette = np.clip(1.0 - 0.16 * (nx * nx + ny * ny), 0.72, 1.0)[:, :, None]
    grain_rng = np.random.default_rng(1337)

    frame_iter = preview_frames if preview_frames is not None else range(n_frames)
    for f in frame_iter:
        t = f / fps
        b_path = blender_dir / f"frame_{f:05d}.png"
        if b_path.exists():
            base = Image.open(b_path).convert("RGBA")
            if base.size != (res_x, res_y):
                base = base.resize((res_x, res_y), Image.Resampling.LANCZOS)
        else:
            base = Image.new("RGBA", (res_x, res_y), (0, 0, 0, 255))

        vfx_path = (vfx_dir / f"vfx_{f:05d}.png") if vfx_dir is not None else None
        if vfx_path is not None and vfx_path.exists():
            vfx_img = Image.open(vfx_path).convert("RGB")
            if vfx_img.size != (res_x, res_y):
                vfx_img = vfx_img.resize((res_x, res_y), Image.Resampling.LANCZOS)
            base_arr = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
            vfx_arr = (np.asarray(vfx_img, dtype=np.float32) / 255.0) * feather_y
            blended = (1.0 - (1.0 - base_arr) * (1.0 - vfx_arr)) * vignette
            grain = grain_rng.normal(0.0, 0.008, (res_y, res_x, 1)).astype(np.float32)
            # Only apply subtle film grain where lit (>0.01) so pitch-black regions remain deep black
            lit_mask = np.clip(np.max(blended, axis=2, keepdims=True) * 6.0, 0.0, 1.0)
            blended = np.clip(blended + grain * lit_mask, 0.0, 1.0)
            comp = Image.fromarray((blended * 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
            comp = Image.alpha_composite(comp, wm_layer)
        else:
            # Fallback PIL renderer if no Three.js VFX directory supplied
            fx_bars = Image.new("RGBA", (res_x, res_y), (0, 0, 0, 0))
            d_bars = ImageDraw.Draw(fx_bars)
            for ox in octave_xs:
                d_bars.line([(ox, 0), (ox, hit_y)], fill=(120, 100, 175, 22), width=1)
            flare_boxes = []
            for n in notes:
                st, en = n["start"], n["end"]
                if en < t - 0.05 or st > t + lookahead_s:
                    continue
                x0, x1, cx, is_black = key_px[n["pitch"]]
                y_bot = hit_y - (st - t) * px_per_sec
                y_top_bar = hit_y - (en - t) * px_per_sec
                yb = min(float(hit_y), y_bot)
                yt = max(-10.0, y_top_bar)
                if yb <= 0 or yt >= hit_y:
                    continue
                vel_f = 0.65 + 0.35 * (n["velocity"] / 127.0)
                outer_col = (135, 65, 245, int(220 * vel_f)) if not is_black else (165, 85, 255, int(235 * vel_f))
                core_col = (225, 195, 255, int(230 * vel_f))
                rad = max(2, int(4 * scale_res))
                d_bars.rounded_rectangle([x0, yt, x1, yb], radius=rad, fill=outer_col)
                if x1 - x0 >= 6:
                    inset = max(1, (x1 - x0) // 4)
                    d_bars.rounded_rectangle([x0 + inset, yt + 2, x1 - inset, max(yt + 3, yb - 2)], radius=max(1, rad - 1), fill=core_col)
                if st - 0.02 <= t <= en + 0.04:
                    flare_boxes.append((x0, x1, cx, vel_f))
            glow = fx_bars.crop((0, 0, res_x, hit_y + 10)).filter(ImageFilter.GaussianBlur(radius=6.0 * scale_res))
            glow_full = Image.new("RGBA", (res_x, res_y), (0, 0, 0, 0))
            glow_full.paste(glow, (0, 0))
            fx_flare = Image.new("RGBA", (res_x, res_y), (0, 0, 0, 0))
            d_flare = ImageDraw.Draw(fx_flare)
            for x0, x1, cx, vel_f in flare_boxes:
                fw = max(6, int((x1 - x0) * 1.35))
                fh = int(14 * scale_res)
                d_flare.ellipse([cx - fw, hit_y - fh, cx + fw, hit_y + fh], fill=(185, 150, 255, int(190 * vel_f)))
                d_flare.rectangle([x0 - 1, hit_y - 4, x1 + 1, hit_y + 5], fill=(255, 250, 255, int(240 * vel_f)))
            for b in ps.bursts:
                dt = t - b["t0"]
                if dt < 0.0 or dt > 1.0:
                    continue
                _, _, cx, _ = key_px[b["pitch"]]
                alive = dt < b["life"]
                if not np.any(alive):
                    continue
                prog = dt / b["life"][alive]
                xs = cx + b["jx"][alive] * scale_res + b["vx"][alive] * dt * scale_res
                ys = hit_y + b["vy"][alive] * dt * scale_res - 18.0 * (dt ** 2) * scale_res
                alphas = (1.0 - prog) ** 1.6 * 195
                rads = b["rad"][alive] * scale_res * (0.7 + 0.6 * prog)
                for px, py, al, rr in zip(xs, ys, alphas, rads):
                    if 0 <= px < res_x and 0 <= py < hit_y + 12:
                        d_flare.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(215, 180, 255, int(al)))
            fx_flare_blur = fx_flare.filter(ImageFilter.GaussianBlur(radius=3.5 * scale_res))
            comp = Image.alpha_composite(base, glow_full)
            comp = Image.alpha_composite(comp, fx_bars)
            comp = Image.alpha_composite(comp, fx_flare_blur)
            comp = Image.alpha_composite(comp, fx_flare)
            comp = Image.alpha_composite(comp, wm_layer)

        # Intro title fade (0.0s -> 2.1s) & outro fade-to-black (28.7s -> 30.45s)
        if t < 2.1:
            alpha_bg = 1.0 if t < 1.1 else max(0.0, 1.0 - (t - 1.1) / 1.0)
            alpha_txt = min(1.0, t / 0.45) if t < 1.2 else max(0.0, 1.0 - (t - 1.2) / 0.85)
            overlay = Image.new("RGBA", (res_x, res_y), (0, 0, 0, int(255 * alpha_bg)))
            od = ImageDraw.Draw(overlay)
            tb = od.textbbox((0, 0), title, font=font_title)
            sb = od.textbbox((0, 0), subtitle, font=font_sub)
            od.text(((res_x - (tb[2] - tb[0])) // 2, int(res_y * 0.36)), title, font=font_title, fill=(245, 240, 255, int(255 * alpha_txt)))
            od.text(((res_x - (sb[2] - sb[0])) // 2, int(res_y * 0.50)), subtitle, font=font_sub, fill=(180, 165, 225, int(220 * alpha_txt)))
            comp = Image.alpha_composite(comp, overlay)
        elif t > plan["duration"] - 1.6:
            fade = min(1.0, max(0.0, (t - (plan["duration"] - 1.6)) / 1.4))
            overlay = Image.new("RGBA", (res_x, res_y), (0, 0, 0, int(255 * fade)))
            comp = Image.alpha_composite(comp, overlay)

        if preview_frames is not None and preview_dir is not None:
            comp.convert("RGB").save(preview_dir / f"comp_{f:05d}.png")
        elif proc is not None and proc.stdin is not None:
            proc.stdin.write(comp.convert("RGB").tobytes())

    if proc is not None and proc.stdin is not None:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
        print(f"Composited final video -> {out_mp4}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=str(root / "output" / "performance_plan.json"))
    parser.add_argument("--blender-dir", default=str(root / "output" / "frames"))
    parser.add_argument("--vfx-dir", default=None)
    parser.add_argument("--audio", default=str(root / "output" / "demo_audio.wav"))
    parser.add_argument("--out", default=str(root / "output" / "prototype_30s.mp4"))
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument("--title", default="Nocturne in C Minor")
    parser.add_argument("--subtitle", default="PIANO HAND STUDIO")
    parser.add_argument("--watermark", default="PIANO HAND STUDIO")
    parser.add_argument("--preview-frames", default=None)
    parser.add_argument("--preview-dir", default=None)
    parser.add_argument("--no-hands", action="store_true")
    args = parser.parse_args()
    pframes = [int(x) for x in args.preview_frames.split(",")] if args.preview_frames else None
    pdir = Path(args.preview_dir) if args.preview_dir else None
    render_and_composite(
        Path(args.plan),
        Path(args.blender_dir),
        Path(args.audio),
        Path(args.out),
        title=args.title,
        subtitle=args.subtitle,
        watermark=args.watermark,
        res_x=args.res_x,
        res_y=args.res_y,
        vfx_dir=Path(args.vfx_dir) if args.vfx_dir else None,
        preview_frames=pframes,
        preview_dir=pdir,
        no_hands=args.no_hands,
    )
