"""MIDI -> note list, with left/right hand assignment."""
from dataclasses import dataclass
from pathlib import Path

import mido

from .keyboard import KEYS, MIDI_MAX, MIDI_MIN


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    velocity: int
    hand: str = "R"
    finger: int = 0  # 0 = not played by a finger (more than 5 notes in one hand)


def read_midi(path: Path, offset: float = 0.0) -> list[Note]:
    """Read all notes, with tempo changes handled by mido. `offset` shifts every note later in time."""
    mid = mido.MidiFile(str(path))
    notes: list[Note] = []
    hints: list[str | None] = []
    for track in mid.tracks:
        name = next((m.name.lower() for m in track if m.type == "track_name"), "")
        hint = "L" if any(k in name for k in ("left", "lh", "bass")) else "R" if any(k in name for k in ("right", "rh", "melody")) else None
        t = 0.0
        active: dict[tuple[int, int], tuple[float, int]] = {}
        # merge with tempo map: mido gives seconds only for merged playback, so convert per track via tempo map
        for msg, sec in _track_seconds(mid, track):
            t = sec
            if msg.type == "note_on" and msg.velocity > 0:
                key = (msg.channel, msg.note)
                if key in active:
                    s, v = active.pop(key)
                    notes.append(Note(s, max(s + 0.04, t), msg.note, v)); hints.append(hint)
                active[key] = (t, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                key = (msg.channel, msg.note)
                if key in active:
                    s, v = active.pop(key)
                    notes.append(Note(s, max(s + 0.04, t), msg.note, v)); hints.append(hint)
    pairs = [(n, h) for n, h in zip(notes, hints) if MIDI_MIN <= n.pitch <= MIDI_MAX]
    pairs.sort(key=lambda p: (p[0].start, p[0].pitch))
    notes = [p[0] for p in pairs]
    for n in notes:
        n.start += offset
        n.end += offset
    if any(h for _, h in pairs) and all(h for _, h in pairs):
        for n, (_, h) in zip(notes, pairs):
            n.hand = h
    else:
        split_hands(notes)
    return notes


def _track_seconds(mid: mido.MidiFile, track):
    tempo_map = []
    for tr in mid.tracks:
        tick = 0
        for m in tr:
            tick += m.time
            if m.type == "set_tempo":
                tempo_map.append((tick, m.tempo))
    tempo_map.sort()
    tick = 0
    for m in track:
        tick += m.time
        yield m, _tick_to_sec(tick, tempo_map, mid.ticks_per_beat)


def _tick_to_sec(target: int, tempo_map, tpb: int) -> float:
    sec, cur, tempo = 0.0, 0, 500_000
    for t, v in tempo_map:
        if t >= target:
            break
        sec += mido.tick2second(t - cur, tpb, tempo)
        cur, tempo = t, v
    return sec + mido.tick2second(target - cur, tpb, tempo)


def onset_groups(notes: list[Note], window: float = 0.04) -> list[list[Note]]:
    groups: list[list[Note]] = []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if groups and n.start - groups[-1][0].start <= window:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def split_hands(notes: list[Note]) -> None:
    """Assign hands for single-track MIDI: choose a split per chord that keeps each hand's span playable and
    each hand close to where it just was."""
    prev = {"L": KEYS[48].x, "R": KEYS[72].x}
    for grp in onset_groups(notes):
        grp.sort(key=lambda n: n.pitch)
        xs = [KEYS[n.pitch].x for n in grp]
        best, best_cost = 0, 1e9
        for i in range(len(grp) + 1):
            lo, hi = xs[:i], xs[i:]
            cost = 0.0
            for hand, part in (("L", lo), ("R", hi)):
                if not part:
                    continue
                span = part[-1] - part[0]
                cost += (8 + 100 * (span - 0.185) if span > 0.185 else 0.0) + abs((part[0] + part[-1]) / 2 - prev[hand]) * 1.0
                cost += max(0, len(part) - 5) * 5
            if lo and hi and hi[0] - lo[-1] < 0.0:
                cost += 10
            if cost < best_cost:
                best, best_cost = i, cost
        for j, n in enumerate(grp):
            n.hand = "L" if j < best else "R"
        if best:
            prev["L"] = 0.7 * prev["L"] + 0.3 * (xs[0] + xs[best - 1]) / 2
        if best < len(grp):
            prev["R"] = 0.7 * prev["R"] + 0.3 * (xs[best] + xs[-1]) / 2
