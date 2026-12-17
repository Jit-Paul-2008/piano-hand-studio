"""MIDI -> stereo WAV with the Salamander Grand Piano SoundFont (CC-BY 3.0, Alexander Holm).

Plays every note, velocity and sustain-pedal event from the file, shifted by the same lead-in offset as the
video, then adds a light room reverb and a soft high cut.
"""
from __future__ import annotations

import wave
from pathlib import Path

import mido
import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

from . import ROOT

SF2_DIR = ROOT / ".tools" / "sf2"
SR = 48000


def find_sf2() -> Path:
    hits = sorted(SF2_DIR.rglob("*.sf2"))
    if not hits:
        raise FileNotFoundError(f"no .sf2 under {SF2_DIR}; run `python studio.py setup` first")
    return hits[0]


def midi_events(path: Path, offset: float) -> list[tuple[float, mido.Message]]:
    t = offset
    out = []
    for msg in mido.MidiFile(str(path)):  # iterating a MidiFile yields messages with delta seconds, tempo applied
        t += msg.time
        if msg.type in ("note_on", "note_off", "control_change"):
            out.append((t, msg))
    return out


def render(midi: Path, wav: Path, offset: float, duration: float, gain_db: float = 0.0) -> Path:
    import tinysoundfont

    synth = tinysoundfont.Synth(gain=gain_db, samplerate=SR)
    sf = synth.sfload(str(find_sf2()), max_voices=256)
    for ch in range(16):
        synth.program_select(ch, sf, 0, 0)
    total = int(duration * SR)
    buf = np.zeros((total, 2), np.float32)
    pos = 0
    for t, msg in midi_events(midi, offset) + [(duration, None)]:
        target = min(total, int(t * SR))
        if target > pos:
            chunk = np.frombuffer(synth.generate(target - pos), dtype=np.float32).reshape(-1, 2)
            buf[pos:target] = chunk
            pos = target
        if msg is None:
            break
        ch = getattr(msg, "channel", 0)
        if ch == 9:
            continue
        if msg.type == "note_on" and msg.velocity > 0:
            synth.noteon(ch, msg.note, msg.velocity)
        elif msg.type in ("note_on", "note_off"):
            synth.noteoff(ch, msg.note)
        elif msg.type == "control_change":
            synth.control_change(ch, msg.control, msg.value)
    out = polish(buf)
    wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(out * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return wav


def polish(x: np.ndarray) -> np.ndarray:
    sos = butter(2, 9000 / (SR / 2), btype="low", output="sos")
    dry = sosfiltfilt(sos, x, axis=0).astype(np.float32)
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    wet = np.empty_like(dry)
    for c in range(2):
        ir = rng.normal(0, 1, n).astype(np.float32) * np.exp(-3.2 * t).astype(np.float32)
        ir[: int(0.012 * SR)] = 0  # pre-delay
        ir /= np.sqrt(np.sum(ir ** 2))
        wet[:, c] = fftconvolve(dry[:, c], ir)[: len(dry)]
    y = dry + 0.10 * wet
    peak = float(np.max(np.abs(y))) or 1.0
    return y * (0.89 / peak)  # normalise to about -1 dBFS
