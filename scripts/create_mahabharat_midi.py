#!/usr/bin/env python3
"""Generate first 30 seconds of Mahabharat ('Hai Katha Sangram Ki', B minor @ 72 BPM)."""

from pathlib import Path
import mido


def sec_to_ticks(sec: float, tempo_us: int, ticks_per_beat: int) -> int:
    return int(round((sec * 1_000_000.0 / tempo_us) * ticks_per_beat))


# MIDI note helper in B minor (B4=71, A#4=70, C#5=73, D5=74, E5=76, F#5=78, G5=79, F#4=66, G4=67)
N = {
    "B1": 35, "E2": 40, "F#2": 42, "G2": 43, "A2": 45, "B2": 47,
    "C#3": 49, "D3": 50, "E3": 52, "F#3": 54, "G3": 55, "A3": 57, "A#3": 58, "B3": 59,
    "C#4": 61, "D4": 62, "E4": 64, "F#4": 66, "G4": 67, "A#4": 70, "B4": 71,
    "C#5": 73, "D5": 74, "E5": 76, "F#5": 78, "G5": 79,
}


def build_mahabharat_midi(out_path: Path) -> None:
    tpb = 480
    bpm = 72
    tempo_us = mido.bpm2tempo(bpm)
    beat = 60.0 / bpm  # 0.8333s

    mid = mido.MidiFile(ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)

    lh: list[tuple[float, float, int, int]] = []
    rh: list[tuple[float, float, int, int]] = []

    def add_mel(notes_seq: list[tuple[str, float, float, int]], t_start: float) -> float:
        cur = t_start
        for name, dur_beats, gap_beats, vel in notes_seq:
            dur_s = dur_beats * beat
            rh.append((cur, dur_s * 0.92, N[name], vel))
            cur += (dur_beats + gap_beats) * beat
        return cur

    def add_lh_pulse(chord_notes: list[str], t_start: float, beats: float, pattern: str = "march", vel: int = 76) -> None:
        if pattern == "march":
            # Dramatic marching pattern: root+fifth on beat 1, upper triad pulse on beat 2, etc.
            n_hits = max(1, int(round(beats)))
            for i in range(n_hits):
                st = t_start + i * beat
                v = vel + (8 if i == 0 else -6)
                if i % 2 == 0:
                    for p in chord_notes[:2]:
                        lh.append((st, beat * 0.85, N[p], v))
                else:
                    for p in chord_notes[1:]:
                        lh.append((st, beat * 0.78, N[p], v - 4))
        else:
            for p in chord_notes:
                lh.append((t_start, beats * beat * 0.92, N[p], vel))

    # 0.0 - 1.5s: title card fade-in
    # 1.5 - 4.0s (3 beats): Dramatic orchestral Bm intro pulse
    t = 1.5
    add_lh_pulse(["B1", "F#2", "B2"], t, 3.0, pattern="hold", vel=84)
    for j, p in enumerate(["B3", "D4", "F#4", "B4"]):
        rh.append((t + j * 0.22, 2.2 - j * 0.18, N[p], 72 + j * 4))
    t += 3.0 * beat  # ~4.0s

    # Phrase 1 (4.0s - 7.3s): "Hai katha sangram ki" -> B4 A#4 C#5 B4 D5 C#5 B4
    add_lh_pulse(["B2", "F#3", "B3"], t, 4.0, pattern="march", vel=80)
    t = add_mel([
        ("B4", 0.5, 0.0, 82),
        ("A#4", 0.5, 0.0, 78),
        ("C#5", 0.5, 0.0, 86),
        ("B4", 0.5, 0.0, 82),
        ("D5", 0.5, 0.0, 90),
        ("C#5", 0.5, 0.0, 84),
        ("B4", 1.0, 0.0, 86),
    ], t)

    # Phrase 2 (7.3s - 10.67s): "Vishwa ke kalyaan ki" -> B4 A#4 C#5 D5 E5 D5 C#5
    add_lh_pulse(["G2", "D3", "G3"], t, 2.0, pattern="march", vel=80)
    add_lh_pulse(["F#2", "C#3", "F#3"], t + 2.0 * beat, 2.0, pattern="march", vel=84)
    t = add_mel([
        ("B4", 0.5, 0.0, 82),
        ("A#4", 0.5, 0.0, 78),
        ("C#5", 0.5, 0.0, 86),
        ("D5", 0.5, 0.0, 88),
        ("E5", 0.5, 0.0, 92),
        ("D5", 0.5, 0.0, 86),
        ("C#5", 1.0, 0.0, 88),
    ], t)

    # Phrase 3 (10.67s - 14.0s): "Dharm adharm aadi anant" -> D5 D5 B4 C#5 A#4 A#4 G4 A#4
    add_lh_pulse(["B2", "F#3", "D3"], t, 2.0, pattern="march", vel=84)
    add_lh_pulse(["F#2", "C#3", "A#3"], t + 2.0 * beat, 2.0, pattern="march", vel=82)
    t = add_mel([
        ("D5", 0.5, 0.0, 88),
        ("D5", 0.5, 0.0, 86),
        ("B4", 0.5, 0.0, 84),
        ("C#5", 0.5, 0.0, 86),
        ("A#4", 0.5, 0.0, 84),
        ("A#4", 0.5, 0.0, 80),
        ("G4", 0.5, 0.0, 78),
        ("A#4", 0.5, 0.0, 84),
    ], t)

    # Phrase 4 (14.0s - 17.33s): "Satya asatya kalesh kalank" -> D5 D5 B4 C#5 A#4 A#4 G4 A#4
    add_lh_pulse(["G2", "D3", "B3"], t, 2.0, pattern="march", vel=84)
    add_lh_pulse(["F#2", "C#3", "F#3"], t + 2.0 * beat, 2.0, pattern="march", vel=84)
    t = add_mel([
        ("D5", 0.5, 0.0, 90),
        ("D5", 0.5, 0.0, 86),
        ("B4", 0.5, 0.0, 84),
        ("C#5", 0.5, 0.0, 86),
        ("A#4", 0.5, 0.0, 84),
        ("A#4", 0.5, 0.0, 80),
        ("G4", 0.5, 0.0, 78),
        ("A#4", 0.5, 0.0, 84),
    ], t)

    # Phrase 5 (17.33s - 21.08s): "Swarth ki katha paramarth ki" -> C#5 B4 C#5 B4 C#5 C#5 A#4 A#4 C#5
    add_lh_pulse(["E2", "B2", "G3"], t, 2.5, pattern="march", vel=82)
    add_lh_pulse(["F#2", "C#3", "A#3"], t + 2.5 * beat, 2.0, pattern="march", vel=86)
    t = add_mel([
        ("C#5", 0.5, 0.0, 86),
        ("B4", 0.5, 0.0, 82),
        ("C#5", 0.5, 0.0, 86),
        ("B4", 0.5, 0.0, 82),
        ("C#5", 0.5, 0.0, 88),
        ("C#5", 0.5, 0.0, 84),
        ("A#4", 0.5, 0.0, 82),
        ("A#4", 0.5, 0.0, 80),
        ("C#5", 0.5, 0.0, 88),
    ], t)

    # Phrase 6 (21.08s - 24.4s): "Shakti hai bhakti hai / Janmo ki mukti hai"
    add_lh_pulse(["B2", "F#3", "B3"], t, 2.0, pattern="march", vel=88)
    add_lh_pulse(["A2", "E3", "A3"], t + 2.0 * beat, 2.0, pattern="march", vel=88)
    t = add_mel([
        ("C#5", 0.35, 0.0, 88), ("C#5", 0.35, 0.0, 86), ("D5", 0.35, 0.0, 90),
        ("C#5", 0.35, 0.0, 86), ("C#5", 0.3, 0.0, 84), ("B4", 0.3, 0.0, 82),
        ("D5", 0.35, 0.0, 90), ("D5", 0.35, 0.0, 88), ("E5", 0.35, 0.0, 94),
        ("D5", 0.35, 0.0, 90), ("D5", 0.3, 0.0, 86), ("C#5", 0.3, 0.0, 86),
    ], t)

    # Phrase 7 (24.4s - 29.3s): "Jeevan ka ye sampoorn saar hai" -> E5 E5 F#5 G5 F#5 B4 C#5 D5 E5 D5 C#5 B4
    add_lh_pulse(["E2", "B2", "E3"], t, 2.0, pattern="march", vel=90)
    add_lh_pulse(["F#2", "C#3", "F#3"], t + 2.0 * beat, 2.0, pattern="march", vel=92)
    add_lh_pulse(["B1", "F#2", "B2"], t + 4.0 * beat, 2.2, pattern="hold", vel=94)
    t = add_mel([
        ("E5", 0.4, 0.0, 92), ("E5", 0.4, 0.0, 90),
        ("F#5", 0.4, 0.0, 95), ("G5", 0.45, 0.0, 98), ("F#5", 0.55, 0.0, 94),
        ("B4", 0.35, 0.0, 86), ("C#5", 0.35, 0.0, 88), ("D5", 0.4, 0.0, 90),
        ("E5", 0.45, 0.0, 92), ("D5", 0.45, 0.0, 88), ("C#5", 0.5, 0.0, 86),
        ("B4", 1.5, 0.0, 90),
    ], t)

    def make_track(name: str, events: list[tuple[float, float, int, int]], channel: int) -> mido.MidiTrack:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", program=0, channel=channel, time=0))
        raw = []
        for s, d, pitch, vel in events:
            raw.append((sec_to_ticks(s, tempo_us, tpb), 1, pitch, vel))
            raw.append((sec_to_ticks(s + d, tempo_us, tpb), 0, pitch, 0))
        raw.sort(key=lambda x: (x[0], x[1]))
        prev = 0
        for tick, kind, pitch, vel in raw:
            dt = max(0, tick - prev)
            prev = tick
            tr.append(mido.Message("note_on" if kind == 1 else "note_off", note=pitch, velocity=vel, channel=channel, time=dt))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        return tr

    mid.tracks.append(make_track("LeftHand", lh, 0))
    mid.tracks.append(make_track("RightHand", rh, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    print(f"Saved Mahabharat MIDI -> {out_path} (len={mid.length:.2f}s, LH={len(lh)}, RH={len(rh)})")


if __name__ == "__main__":
    build_mahabharat_midi(Path(__file__).resolve().parent.parent / "assets" / "mahabharat_30s.mid")
