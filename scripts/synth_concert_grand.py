#!/usr/bin/env python3
"""Render MIDI through real multi-velocity Salamander Grand Piano V3 SFZ samples with CC64 sustain pedal."""

import argparse
from pathlib import Path
import sys
import wave
import mido
import numpy as np
from scipy.signal import fftconvolve


def parse_midi_with_sustain(mid_path: Path, auto_pedal: bool = True) -> tuple[list[tuple[float, float, int, int]], float]:
    """Parse MIDI notes and apply CC 64 damper-pedal hold (or smart harmonic sustain if no CC64 is present)."""
    mid = mido.MidiFile(str(mid_path))
    tpb = mid.ticks_per_beat

    tempo_events: list[tuple[int, int]] = [(0, 500_000)]
    for tr in mid.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((tick, msg.tempo))
    tempo_events.sort(key=lambda x: x[0])

    def ticks_to_sec(target_tick: int) -> float:
        sec = 0.0
        cur_tick = 0
        cur_tempo = 500_000
        for t_tick, t_val in tempo_events:
            if t_tick >= target_tick:
                break
            if t_tick > cur_tick:
                sec += mido.tick2second(t_tick - cur_tick, tpb, cur_tempo)
                cur_tick = t_tick
            cur_tempo = t_val
        if target_tick > cur_tick:
            sec += mido.tick2second(target_tick - cur_tick, tpb, cur_tempo)
        return sec

    raw_notes: list[tuple[float, float, int, int]] = []
    pedal_changes: list[tuple[float, bool]] = []

    for tr in mid.tracks:
        tick = 0
        active: dict[tuple[int, int], tuple[float, int]] = {}
        for msg in tr:
            tick += msg.time
            sec = ticks_to_sec(tick)
            if msg.type == "control_change" and msg.control == 64:
                pedal_changes.append((sec, msg.value >= 64))
            elif msg.type == "note_on" and msg.velocity > 0:
                key = (msg.channel, msg.note)
                if key in active:
                    st, vel = active.pop(key)
                    raw_notes.append((st, max(st + 0.04, sec), msg.note, vel))
                active[key] = (sec, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                key = (msg.channel, msg.note)
                if key in active:
                    st, vel = active.pop(key)
                    raw_notes.append((st, max(st + 0.04, sec), msg.note, vel))
        for (_, pitch), (st, vel) in active.items():
            raw_notes.append((st, st + 0.5, pitch, vel))

    raw_notes.sort(key=lambda x: (x[0], x[2]))
    if not raw_notes:
        return [], 30.0

    # If no explicit CC64 pedal messages exist, infer clean harmonic re-pedaling on bass pitch changes
    if not pedal_changes and auto_pedal:
        bass_notes = [n for n in raw_notes if n[2] < 57]
        last_t = -10.0
        for st, _, _, _ in bass_notes:
            if st - last_t > 0.35:
                if last_t >= 0:
                    pedal_changes.append((max(0.0, st - 0.025), False))
                pedal_changes.append((st, True))
                last_t = st
        pedal_changes.append((max(n[1] for n in raw_notes) + 0.8, False))

    pedal_changes.sort(key=lambda x: x[0])

    # Apply sustain pedal hold to each note's damper release time
    notes_with_pedal: list[tuple[float, float, int, int]] = []
    max_end = 0.0
    for st, end, pitch, vel in raw_notes:
        damper_up_t = end
        # Check whether pedal is down at `end`
        ped_down = False
        for pt, down in pedal_changes:
            if pt <= end + 1e-4:
                ped_down = down
            else:
                break
        if ped_down:
            for pt, down in pedal_changes:
                if pt > end + 1e-4 and not down:
                    damper_up_t = max(end, pt)
                    break
        # Same-pitch re-strike damps the previous ringing note just before re-attack
        for nst, _, npitch, _ in raw_notes:
            if npitch == pitch and nst > st + 0.02 and nst < damper_up_t:
                damper_up_t = max(end, nst - 0.015)
                break
        dur = min(6.5, max(0.04, damper_up_t - st))
        notes_with_pedal.append((st, dur, pitch, vel))
        max_end = max(max_end, st + dur)

    return notes_with_pedal, max(max_end + 1.5, 30.0)


def render_salamander_wav(
    mid_path: Path,
    wav_path: Path,
    sfz_path: Path,
    sr: int = 44100,
    auto_pedal: bool = True,
) -> None:
    import pysfizz

    notes, total_dur = parse_midi_with_sustain(mid_path, auto_pedal=auto_pedal)
    n_samples = int((total_dur + 2.5) * sr)
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    synth = pysfizz.Synth(sample_rate=sr, block_size=1024)
    synth.load_sfz_file(str(sfz_path))

    # Player-perspective subtle stereo width across the 88-key soundboard + slight velocity humanization
    rng = np.random.default_rng(17)
    note_cache: dict[tuple[int, int, int], np.ndarray] = {}

    for st, note_dur, pitch, vel in notes:
        if not (21 <= pitch <= 108):
            continue
        vel_h = int(np.clip(vel + rng.integers(-3, 4), 18, 127))
        rel_tail = 1.85 if pitch < 52 else (1.35 if pitch < 72 else 0.90)
        render_dur = note_dur + rel_tail

        q_vel = max(16, int(round(vel_h / 4.0) * 4))
        q_dur_ms = int(round(note_dur * 25.0) * 40)
        ck = (pitch, q_vel, q_dur_ms)
        if ck not in note_cache:
            note_audio = synth.render_note(pitch, q_vel, max(0.05, q_dur_ms / 1000.0), render_dur).T
            note_cache[ck] = note_audio.astype(np.float32)
        buf = note_cache[ck]

        # Subtle left-to-right stereo placement matching camera view
        pan = np.clip((pitch - 60) / 48.0, -1.0, 1.0) * 0.28
        lg = np.sqrt(0.5 * (1.0 - pan))
        rg = np.sqrt(0.5 * (1.0 + pan))

        idx0 = max(0, int(st * sr))
        idx1 = min(n_samples, idx0 + len(buf))
        if idx1 > idx0:
            seg = buf[: idx1 - idx0]
            mix[idx0:idx1, 0] += seg[:, 0] * lg
            mix[idx0:idx1, 1] += seg[:, 1] * rg

    # Concert hall early reflections + natural decay tail
    ir_len = int(1.15 * sr)
    t_ir = np.arange(ir_len, dtype=np.float32) / sr
    out = mix.copy()
    for ch in range(2):
        ir = rng.normal(0.0, 1.0, ir_len).astype(np.float32) * np.exp(-4.2 * t_ir)
        for tap_ms, gain in [(12, 0.28), (24, 0.20), (41, 0.14), (62, 0.08)]:
            ti = int((tap_ms + ch * 4) * sr / 1000.0)
            if ti < ir_len:
                ir[ti] += gain
        ir[0] = 0.0
        wet = fftconvolve(mix[:, ch], ir, mode="full")[:n_samples]
        out[:, ch] = 0.88 * mix[:, ch] + 0.015 * wet

    out = out[: int(total_dur * sr)]
    peak = float(np.max(np.abs(out))) or 1.0
    out *= 0.90 / peak

    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Synthesized Salamander Concert Grand WAV ({len(notes)} notes, auto_pedal={auto_pedal}) -> {wav_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("midi_file")
    parser.add_argument("out_wav")
    parser.add_argument("--sfz", default=".tools/salamander/Salamander Grand Piano V3.sfz")
    parser.add_argument("--no-auto-pedal", action="store_true")
    args = parser.parse_args()
    render_salamander_wav(Path(args.midi_file), Path(args.out_wav), Path(args.sfz), auto_pedal=not args.no_auto_pedal)
