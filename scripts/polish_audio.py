#!/usr/bin/env python3
"""Warm acoustic studio EQ & subtle concert-hall reverb polish for FluidSynth WAV audio."""

from pathlib import Path
import sys
import wave
import numpy as np
from scipy.signal import butter, fftconvolve, filtfilt


def polish_piano_wav(wav_path: Path) -> None:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    stereo = raw.reshape(-1, n_ch)
    if n_ch == 1:
        stereo = np.column_stack([stereo[:, 0], stereo[:, 0]])

    # Gentle studio warmth: tame brittle >6.5 kHz digital sheen
    b_lo, a_lo = butter(2, 6500.0 / (sr * 0.5), btype="low")
    warm = np.column_stack([filtfilt(b_lo, a_lo, stereo[:, 0]), filtfilt(b_lo, a_lo, stereo[:, 1])]).astype(np.float32)

    # Subtle concert room convolution tail (0.9s)
    ir_len = int(0.95 * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    rng = np.random.default_rng(91)
    out = warm.copy()
    for ch in range(2):
        ir = rng.normal(0.0, 1.0, ir_len).astype(np.float32) * np.exp(-4.8 * t)
        for tap_ms, gain in [(11, 0.25), (23, 0.18), (38, 0.12)]:
            idx = int((tap_ms + ch * 4) * sr / 1000.0)
            if idx < ir_len:
                ir[idx] += gain
        ir[0] = 0.0
        wet = fftconvolve(warm[:, ch], ir, mode="full")[: len(warm)]
        out[:, ch] = 0.90 * warm[:, ch] + 0.014 * wet

    peak = float(np.max(np.abs(out))) or 1.0
    if peak > 0.90:
        out *= 0.90 / peak

    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Polished acoustic studio piano audio -> {wav_path}")


if __name__ == "__main__":
    polish_piano_wav(Path(sys.argv[1]))
