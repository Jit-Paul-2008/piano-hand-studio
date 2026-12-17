#!/usr/bin/env python3
"""Render a MIDI file into a percussive acoustic grand-piano WAV with realistic string decay & soundboard warmth."""

from pathlib import Path
import sys
import wave
import mido
import numpy as np
from scipy.signal import butter, filtfilt, fftconvolve


def midi_to_hz(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def synthesize_note(pitch: int, dur_s: float, vel: int, sr: int) -> np.ndarray:
    f0 = midi_to_hz(pitch)
    vel_norm = np.clip(vel / 127.0, 0.08, 1.0)
    tail_s = 1.9 if pitch < 48 else (1.3 if pitch < 72 else 0.85)
    total_s = dur_s + tail_s
    n_samples = int(total_s * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr

    inharmonicity = 0.00010 + 0.00040 * ((pitch - 21) / 87.0) ** 2
    max_partials = 16 if pitch < 54 else (11 if pitch < 75 else 6)

    sig = np.zeros(n_samples, dtype=np.float32)
    brightness = 0.30 + 0.70 * (vel_norm ** 1.45)

    for k in range(1, max_partials + 1):
        fk = f0 * k * np.sqrt(1.0 + inharmonicity * (k ** 2))
        if fk >= sr * 0.43:
            break
        # Acoustic piano characteristic: upper partials decay MUCH faster than fundamental (avoids organ sound!)
        amp = (1.0 / (k ** (1.35 - 0.40 * brightness))) * (0.90 if k % 2 == 0 else 1.0)
        base_decay = 0.85 + 0.032 * max(0, pitch - 32)
        decay_k = base_decay + (0.65 * (k ** 1.15))
        # Sharp percussive prompt peak + gentler warm ring
        env_k = 0.78 * np.exp(-decay_k * t) + 0.22 * np.exp(-0.38 * decay_k * t)

        phase = (k * 0.67) % (2 * np.pi)
        detune = 1.0 + (0.00045 if pitch >= 36 else 0.00018) * (1 if k % 2 else -1)
        partial = 0.62 * np.sin(2.0 * np.pi * fk * t + phase) + 0.38 * np.sin(
            2.0 * np.pi * fk * detune * t + phase * 1.4
        )
        sig += amp * env_k * partial

    # Percussive wooden hammer strike + soundboard thud (first 20ms)
    hammer_env = np.exp(-t / 0.0045)
    rng = np.random.default_rng(pitch * 131 + vel)
    n_h = min(n_samples, int(0.035 * sr))
    noise = rng.normal(0.0, 1.0, n_h).astype(np.float32)
    # Soft felt-filter on hammer noise
    noise = np.convolve(noise, np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float32), mode="same")
    sig[:n_h] += noise * hammer_env[:n_h] * (0.14 + 0.22 * vel_norm)
    sig += (0.14 * vel_norm) * np.sin(2.0 * np.pi * max(75.0, f0 * 0.5) * t) * np.exp(-t / 0.012)

    # Crisp 2ms attack + key damper release
    attack_n = max(1, int(0.002 * sr))
    env = np.ones(n_samples, dtype=np.float32)
    env[:attack_n] = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    rel_start = int(dur_s * sr)
    if rel_start < n_samples:
        rel_t = np.arange(n_samples - rel_start, dtype=np.float32) / sr
        env[rel_start:] *= np.exp(-rel_t / (0.34 if pitch < 52 else 0.24))

    return sig * env * (0.34 * (vel_norm ** 1.15))


def apply_soundboard_and_reverb(stereo: np.ndarray, sr: int) -> np.ndarray:
    # Subtle warm grand-piano body low-pass (< 7.5 kHz) + concert hall convolution
    b, a = butter(2, 7500.0 / (sr * 0.5), btype="low")
    filtered = np.column_stack([filtfilt(b, a, stereo[:, 0]), filtfilt(b, a, stereo[:, 1])]).astype(np.float32)

    ir_len = int(1.5 * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    rng = np.random.default_rng(77)
    out = filtered.copy()
    for ch in range(2):
        ir = rng.normal(0.0, 1.0, ir_len).astype(np.float32) * np.exp(-3.6 * t)
        for tap_ms, gain in [(12, 0.32), (27, 0.24), (44, 0.18), (68, 0.12)]:
            idx = int((tap_ms + ch * 5) * sr / 1000.0)
            if idx < ir_len:
                ir[idx] += gain
        ir[0] = 0.0
        wet = fftconvolve(filtered[:, ch], ir, mode="full")[: len(filtered)]
        wet_smooth = np.convolve(wet, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        out[:, ch] = 0.84 * filtered[:, ch] + 0.024 * wet_smooth
    return out


def parse_midi_notes(mid_path: Path) -> tuple[list[tuple[float, float, int, int]], float]:
    mid = mido.MidiFile(str(mid_path))
    tempo = 500_000
    tpb = mid.ticks_per_beat
    merged = mido.merge_tracks(mid.tracks)
    cur_sec = 0.0
    active: dict[tuple[int, int], tuple[float, int]] = {}
    notes: list[tuple[float, float, int, int]] = []
    for msg in merged:
        cur_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            if key in active:
                st, vel = active.pop(key)
                notes.append((st, max(0.04, cur_sec - st), msg.note, vel))
            active[key] = (cur_sec, msg.velocity)
        elif msg.type in ("note_off", "note_on"):
            key = (msg.channel, msg.note)
            if key in active:
                st, vel = active.pop(key)
                notes.append((st, max(0.04, cur_sec - st), msg.note, vel))
    for (_, pitch), (st, vel) in active.items():
        notes.append((st, 0.5, pitch, vel))
    return notes, max(cur_sec + 1.6, 30.0)


def render_midi_to_wav(mid_path: Path, wav_path: Path, duration_s: float = 30.0, sr: int = 44100) -> None:
    notes, detected_len = parse_midi_notes(mid_path)
    total_s = max(duration_s, detected_len)
    n_total = int(total_s * sr)
    stereo = np.zeros((n_total, 2), dtype=np.float32)

    for st, dur, pitch, vel in notes:
        if st >= total_s:
            continue
        mono = synthesize_note(pitch, dur, vel, sr)
        idx0 = int(st * sr)
        idx1 = min(n_total, idx0 + len(mono))
        seg = mono[: idx1 - idx0]
        pan = np.clip((pitch - 21) / 87.0, 0.0, 1.0)
        lg = np.cos(pan * np.pi * 0.5 * 0.68 + 0.16)
        rg = np.sin(pan * np.pi * 0.5 * 0.68 + 0.16)
        stereo[idx0:idx1, 0] += seg * lg
        stereo[idx0:idx1, 1] += seg * rg

    stereo = apply_soundboard_and_reverb(stereo, sr)
    peak = float(np.max(np.abs(stereo))) or 1.0
    if peak > 0.92:
        stereo *= 0.92 / peak

    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Synthesized {len(notes)} notes -> {wav_path} ({total_s:.2f}s)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    mid_in = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "assets" / "mahabharat_30s.mid"
    wav_out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "output" / "mahabharat_audio.wav"
    render_midi_to_wav(mid_in, wav_out)
