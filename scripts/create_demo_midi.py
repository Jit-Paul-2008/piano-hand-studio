#!/usr/bin/env python3
"""Generate an expressive 30-second original atmospheric piano MIDI file."""

from pathlib import Path
import mido


def sec_to_ticks(sec: float, tempo_us: int, ticks_per_beat: int) -> int:
    beats = sec * 1_000_000.0 / tempo_us
    return int(round(beats * ticks_per_beat))


def build_demo_midi(out_path: Path) -> None:
    ticks_per_beat = 480
    bpm = 88
    tempo_us = mido.bpm2tempo(bpm)

    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)

    lh_events: list[tuple[float, float, int, int]] = []  # (start_s, dur_s, pitch, vel)
    rh_events: list[tuple[float, float, int, int]] = []

    # Chord progression in C minor / Eb major mood (original atmospheric piece)
    # 0.0 - 2.0s: title fade-in silence/breath, music starts at 1.8s and runs to 29.0s
    # Bar duration at 88 BPM: 4 * 60/88 = 2.727s
    bar = 4.0 * 60.0 / bpm
    beat = 60.0 / bpm
    t0 = 1.8

    # Section 1 (Bars 0-3): Sparse, moody opening (1.8s - 12.7s)
    prog1 = [
        ([36, 43], [60, 63, 67, 70]),   # Cm7 (C2+G2 bass fifth)
        ([32, 39], [60, 63, 68]),       # Abmaj7 (Ab1+Eb2 bass fifth)
        ([34, 41], [58, 62, 65, 70]),   # Bb (Bb1+F2 bass fifth)
        ([31, 38], [59, 62, 67]),       # G (G1+D2 bass fifth)
    ]
    for i, (bass, chd) in enumerate(prog1):
        bs = t0 + i * bar
        for p in bass:
            lh_events.append((bs, bar * 0.92, p, 68))
        # Pulse chord 3 times per bar
        for k, offset in enumerate([0.0, 1.5 * beat, 3.0 * beat]):
            dur = (1.4 if k < 2 else 0.9) * beat
            for j, p in enumerate(chd):
                rh_events.append((bs + offset + j * 0.012, dur, p, 62 + k * 4))

    # Section 2 (Bars 4-6): Flowing arpeggio + bass fifths (12.7s - 20.9s)
    t1 = t0 + 4 * bar
    prog2 = [
        ([36, 43], [60, 63, 67, 72, 75, 72, 67, 63]),  # Cm
        ([32, 39], [60, 63, 68, 72, 75, 72, 68, 63]),  # Ab
        ([34, 41], [58, 62, 65, 70, 74, 70, 65, 62]),  # Bb
    ]
    for i, (bass, arp) in enumerate(prog2):
        bs = t1 + i * bar
        for p in bass:
            lh_events.append((bs, bar * 0.45, p, 78))
            lh_events.append((bs + 2 * beat, bar * 0.45, p, 72))
        step = bar / len(arp)
        for j, p in enumerate(arp):
            rh_events.append((bs + j * step, step * 1.15, p, 74 + (j % 3) * 5))

    # Section 3 (Bars 7-8): Big climactic chords (20.9s - 26.4s)
    t2 = t0 + 7 * bar
    prog3 = [
        ([36, 43], [60, 63, 67, 72]),
        ([32, 39], [60, 63, 68, 75]),
    ]
    for i, (bass, chd) in enumerate(prog3):
        bs = t2 + i * bar
        for sub in range(4):
            st = bs + sub * beat
            for p in bass:
                lh_events.append((st, beat * 0.85, p, 92 if sub == 0 else 80))
            for j, p in enumerate(chd):
                rh_events.append((st + j * 0.008, beat * 0.85, p, 94 if sub % 2 == 0 else 84))

    # Section 4 (26.4s - 29.2s): Gentle resolving chord fade
    t3 = t0 + 9 * bar
    for p in [36, 43]:
        lh_events.append((t3, 2.6, p, 62))
    for j, p in enumerate([60, 67, 72, 74]):
        rh_events.append((t3 + j * 0.08, 2.5 - j * 0.08, p, 60 - j * 3))

    def make_track(name: str, events: list[tuple[float, float, int, int]], channel: int) -> mido.MidiTrack:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", program=0, channel=channel, time=0))
        raw = []
        for s, d, pitch, vel in events:
            t_on = sec_to_ticks(s, tempo_us, ticks_per_beat)
            t_off = sec_to_ticks(s + d, tempo_us, ticks_per_beat)
            raw.append((t_on, 1, pitch, vel))
            raw.append((t_off, 0, pitch, 0))
        raw.sort(key=lambda x: (x[0], x[1]))
        prev = 0
        for tick, kind, pitch, vel in raw:
            dt = max(0, tick - prev)
            prev = tick
            msg_type = "note_on" if kind == 1 else "note_off"
            tr.append(mido.Message(msg_type, note=pitch, velocity=vel, channel=channel, time=dt))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        return tr

    mid.tracks.append(make_track("LeftHand", lh_events, 0))
    mid.tracks.append(make_track("RightHand", rh_events, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    print(f"Saved {out_path} (total length ~{mid.length:.2f}s, LH={len(lh_events)}, RH={len(rh_events)})")


if __name__ == "__main__":
    build_demo_midi(Path(__file__).resolve().parent.parent / "assets" / "demo_song.mid")
