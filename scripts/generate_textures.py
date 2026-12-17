#!/usr/bin/env python3
"""Generate seamless real-world PBR texture maps (albedo, roughness, bump) for wood, keys, felt, glove leather, and cotton."""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _tileable_fbm(size: int, scales: tuple[int, ...], weights: tuple[float, ...], seed: int, stretch_y: float = 1.0) -> np.ndarray:
    """Periodic Fourier/grid-blended multi-octave noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for freq, w in zip(scales, weights):
        fx = max(2, int(round(freq)))
        fy = max(2, int(round(freq / stretch_y)))
        grid = rng.uniform(0.0, 1.0, (fy, fx)).astype(np.float32)
        gx = (xx / size) * fx
        gy = (yy / size) * fy
        x0 = np.floor(gx).astype(np.int32) % fx
        y0 = np.floor(gy).astype(np.int32) % fy
        x1 = (x0 + 1) % fx
        y1 = (y0 + 1) % fy
        tx = gx - np.floor(gx)
        ty = gy - np.floor(gy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        c00 = grid[y0, x0]
        c10 = grid[y0, x1]
        c01 = grid[y1, x0]
        c11 = grid[y1, x1]
        interp = (c00 * (1 - sx) + c10 * sx) * (1 - sy) + (c01 * (1 - sx) + c11 * sx) * sy
        acc += w * interp
    acc -= acc.min()
    if acc.max() > 1e-6:
        acc /= acc.max()
    return acc


def _save_gray(arr: np.ndarray, path: Path) -> None:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def _save_rgb(arr: np.ndarray, path: Path) -> None:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def generate_wood_textures(out_dir: Path, size: int = 1024) -> None:
    """Straight-grained quarter-sawn dark walnut/espresso hardwood with fine longitudinal vessel pores."""
    yy, xx = np.mgrid[0:size, 0:size]
    u = xx / size
    v = yy / size
    warp = _tileable_fbm(size, (3, 7, 14), (0.6, 0.3, 0.1), seed=11, stretch_y=6.0)
    # Fine straight grain lines running horizontally/along board width (X) or front-back depending on box axes
    fibers = _tileable_fbm(size, (18, 48, 128), (0.45, 0.35, 0.20), seed=13, stretch_y=12.0)
    rings_coord = (u * 38.0 + warp * 1.6) * (2.0 * np.pi)
    rings = 0.5 + 0.5 * np.sin(rings_coord)
    vessels = _tileable_fbm(size, (64, 140, 240), (0.4, 0.35, 0.25), seed=17, stretch_y=14.0)

    pore_mask = np.clip((vessels - 0.62) / 0.38, 0.0, 1.0)
    grain = np.clip(0.38 * rings + 0.62 * fibers - 0.30 * pore_mask, 0.0, 1.0)

    dark = np.array([0.036, 0.021, 0.015], dtype=np.float32)
    warm = np.array([0.118, 0.068, 0.038], dtype=np.float32)
    rgb = dark[None, None, :] * (1.0 - grain[..., None]) + warm[None, None, :] * grain[..., None]
    rough = np.clip(0.18 + 0.14 * (1.0 - grain) + 0.18 * pore_mask, 0.10, 0.55)
    bump = np.clip(0.60 * grain - 0.50 * pore_mask + 0.30, 0.0, 1.0)

    _save_rgb(rgb, out_dir / "wood_albedo.png")
    _save_gray(rough, out_dir / "wood_roughness.png")
    _save_gray(bump, out_dir / "wood_bump.png")


def generate_key_textures(out_dir: Path, size: int = 512) -> None:
    """Real ivory keytop micro-lines & natural finger-polish roughness, plus fine ebony sharp wood."""
    long_grain = _tileable_fbm(size, (12, 32, 96), (0.45, 0.35, 0.20), seed=23, stretch_y=7.0)
    fine_wear = _tileable_fbm(size, (24, 64, 160), (0.4, 0.35, 0.25), seed=29, stretch_y=2.5)

    # Ivory / mineral-topped white keys
    iv_a = np.array([0.84, 0.80, 0.72], dtype=np.float32)
    iv_b = np.array([0.92, 0.89, 0.83], dtype=np.float32)
    iv_mix = np.clip(0.65 * long_grain + 0.35 * fine_wear, 0.0, 1.0)
    iv_rgb = iv_a[None, None, :] * (1.0 - iv_mix[..., None]) + iv_b[None, None, :] * iv_mix[..., None]
    iv_rough = np.clip(0.14 + 0.11 * fine_wear, 0.08, 0.32)
    iv_bump = np.clip(0.55 * long_grain + 0.45 * fine_wear, 0.0, 1.0)
    _save_rgb(iv_rgb, out_dir / "ivory_albedo.png")
    _save_gray(iv_rough, out_dir / "ivory_roughness.png")
    _save_gray(iv_bump, out_dir / "ivory_bump.png")

    # Carved matte-satin ebony sharps
    eb_grain = _tileable_fbm(size, (18, 56, 140), (0.45, 0.35, 0.20), seed=31, stretch_y=9.0)
    eb_a = np.array([0.055, 0.050, 0.048], dtype=np.float32)
    eb_b = np.array([0.115, 0.098, 0.088], dtype=np.float32)
    eb_rgb = eb_a[None, None, :] * (1.0 - eb_grain[..., None]) + eb_b[None, None, :] * eb_grain[..., None]
    eb_rough = np.clip(0.24 + 0.18 * (1.0 - eb_grain), 0.18, 0.48)
    _save_rgb(eb_rgb, out_dir / "ebony_albedo.png")
    _save_gray(eb_rough, out_dir / "ebony_roughness.png")
    _save_gray(eb_grain, out_dir / "ebony_bump.png")


def generate_leather_glove_textures(out_dir: Path, size: int = 1024) -> None:
    """Matte fine-knit charcoal cashmere/suede pianist glove texture (zero plastic dot artifacts)."""
    yy, xx = np.mgrid[0:size, 0:size]
    # Tight anisotropic technical knit stitches + soft matte suede fiber nap
    rib_u = 0.5 + 0.5 * np.sin((xx / size) * 260.0 * 2.0 * np.pi)
    rib_v = 0.5 + 0.5 * np.sin((yy / size) * 190.0 * 2.0 * np.pi + 0.4 * rib_u)
    knit = np.power(np.clip(0.58 * rib_u + 0.42 * rib_v, 0.0, 1.0), 0.75)

    nap = _tileable_fbm(size, (64, 140, 260), (0.45, 0.35, 0.20), seed=47, stretch_y=1.8)
    macro_fold = _tileable_fbm(size, (6, 14, 28), (0.55, 0.30, 0.15), seed=41, stretch_y=2.2)

    height = np.clip(0.45 * knit + 0.38 * nap + 0.17 * macro_fold, 0.0, 1.0)
    height = gaussian_filter(height, sigma=0.45, mode="wrap")

    # Deep matte charcoal textile albedo with subtle fiber contrast (avoids glossy plastic dome)
    val = np.clip(0.030 + 0.036 * height + 0.014 * macro_fold, 0.020, 0.088)
    rgb = np.stack([val * 0.98, val * 0.98, val * 1.02], axis=-1)
    # High matte fabric roughness (0.64..0.88) kills synthetic plastic sheen while catching colored rim light
    rough = np.clip(0.86 - 0.18 * knit - 0.06 * nap, 0.58, 0.92)

    _save_rgb(rgb, out_dir / "glove_albedo.png")
    _save_gray(rough, out_dir / "glove_roughness.png")
    _save_gray(height, out_dir / "glove_bump.png")


def generate_cotton_and_felt_textures(out_dir: Path, size: int = 512) -> None:
    """2x2 diagonal twill weave for white dress-shirt cuffs + tangled crimson wool damper felt."""
    yy, xx = np.mgrid[0:size, 0:size]
    # Crisp twill weave pattern
    warp = 0.5 + 0.5 * np.sin((xx / size) * 220.0 * 2.0 * np.pi)
    weft = 0.5 + 0.5 * np.sin((yy / size) * 220.0 * 2.0 * np.pi)
    twill = 0.5 + 0.5 * np.sin(((xx + yy) / size) * 110.0 * 2.0 * np.pi)
    slub = _tileable_fbm(size, (16, 48, 128), (0.5, 0.3, 0.2), seed=53)
    weave_h = np.clip(0.45 * warp + 0.35 * weft + 0.20 * twill, 0.0, 1.0)
    col_var = np.clip(0.76 + 0.10 * slub + 0.06 * weave_h, 0.65, 0.92)
    cotton_rgb = np.stack([col_var, col_var * 0.985, col_var * 0.965], axis=-1)
    cotton_rough = np.clip(0.74 + 0.18 * (1.0 - weave_h), 0.65, 0.95)
    _save_rgb(cotton_rgb, out_dir / "cotton_albedo.png")
    _save_gray(cotton_rough, out_dir / "cotton_roughness.png")
    _save_gray(np.clip(0.7 * weave_h + 0.3 * slub, 0.0, 1.0), out_dir / "cotton_bump.png")

    felt_fibers = _tileable_fbm(size, (40, 96, 180), (0.4, 0.35, 0.25), seed=61)
    felt_rgb = np.stack([0.32 + 0.14 * felt_fibers, 0.018 + 0.015 * felt_fibers, 0.025 + 0.018 * felt_fibers], axis=-1)
    _save_rgb(felt_rgb, out_dir / "felt_albedo.png")
    _save_gray(felt_fibers, out_dir / "felt_bump.png")


def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_wood_textures(out_dir)
    generate_key_textures(out_dir)
    generate_leather_glove_textures(out_dir)
    generate_cotton_and_felt_textures(out_dir)
    print(f"Generated 14 real-world PBR textures -> {out_dir}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_all(root / "assets" / "textures")
