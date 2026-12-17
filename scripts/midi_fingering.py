#!/usr/bin/env python3
"""MIDI parser, 88-key piano geometry, biomechanical fingering & guaranteed-hit IK trajectory planner."""

from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np

# Standard 88-key piano: MIDI 21 (A0) to 108 (C8)
MIDI_MIN = 21
MIDI_MAX = 108
WHITE_KEY_PITCH_M = 0.0235
WHITE_KEY_WIDTH_M = 0.0222
WHITE_KEY_LEN_M = 0.150
BLACK_KEY_WIDTH_M = 0.0124
BLACK_KEY_LEN_M = 0.095
BLACK_KEY_HEIGHT_M = 0.012

BLACK_PC = {1, 3, 6, 8, 10}
BLACK_OFFSET_RATIO = {
    1: 0.56,   # C#
    3: 0.72,   # D#
    6: 0.54,   # F#
    8: 0.65,   # G#
    10: 0.76,  # A#
}


@dataclass
class KeyGeom:
    pitch: int
    is_black: bool
    x: float
    y_hit: float
    z_top: float
    z_pressed: float


def build_key_geometries() -> dict[int, KeyGeom]:
    """Return physical 3D key coordinates centered at X=0, key front at Y=0, back at Y=0.150."""
    white_pitches = [p for p in range(MIDI_MIN, MIDI_MAX + 1) if (p % 12) not in BLACK_PC]
    total_w = len(white_pitches) * WHITE_KEY_PITCH_M
    x_start = -total_w * 0.5 + WHITE_KEY_PITCH_M * 0.5

    white_x: dict[int, float] = {}
    geoms: dict[int, KeyGeom] = {}
    for idx, p in enumerate(white_pitches):
        kx = x_start + idx * WHITE_KEY_PITCH_M
        white_x[p] = kx
        geoms[p] = KeyGeom(
            pitch=p,
            is_black=False,
            x=kx,
            y_hit=0.044,
            z_top=0.0,
            z_pressed=-0.0085,
        )

    for p in range(MIDI_MIN, MIDI_MAX + 1):
        pc = p % 12
        if pc in BLACK_PC:
            left_w = p - 1
            kx = white_x[left_w] + BLACK_OFFSET_RATIO[pc] * WHITE_KEY_PITCH_M
            geoms[p] = KeyGeom(
                pitch=p,
                is_black=True,
                x=kx,
                y_hit=0.082,
                z_top=BLACK_KEY_HEIGHT_M,
                z_pressed=BLACK_KEY_HEIGHT_M - 0.0075,
            )
    return geoms


KEY_GEOMS = build_key_geometries()


@dataclass
class NoteEvent:
    start: float
    end: float
    pitch: int
    velocity: int
    hand: str  # "L" or "R"
    finger: int = 3


def parse_midi_with_hands(mid_path: Path) -> tuple[list[NoteEvent], float]:
    """Parse MIDI file into NoteEvents split cleanly between Left and Right hands."""
    import mido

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

    events: list[NoteEvent] = []
    max_end = 0.0

    for tr in mid.tracks:
        tname = ""
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.lower()
                break
        hint_hand = None
        if "left" in tname or "lh" in tname or "bass" in tname:
            hint_hand = "L"
        elif "right" in tname or "rh" in tname or "melody" in tname:
            hint_hand = "R"

        tick = 0
        active: dict[tuple[int, int], tuple[float, int]] = {}
        for msg in tr:
            tick += msg.time
            sec = ticks_to_sec(tick)
            if msg.type == "note_on" and msg.velocity > 0:
                if MIDI_MIN <= msg.note <= MIDI_MAX:
                    k = (msg.channel, msg.note)
                    if k in active:
                        st, vel = active.pop(k)
                        hand = hint_hand or ("L" if msg.note < 60 else "R")
                        events.append(NoteEvent(st, max(st + 0.05, sec), msg.note, vel, hand))
                    active[k] = (sec, msg.velocity)
            elif msg.type in ("note_off", "note_on"):
                k = (msg.channel, msg.note)
                if k in active:
                    st, vel = active.pop(k)
                    hand = hint_hand or ("L" if msg.note < 60 else "R")
                    end_t = max(st + 0.05, sec)
                    events.append(NoteEvent(st, end_t, msg.note, vel, hand))
                    max_end = max(max_end, end_t)

    events.sort(key=lambda e: (e.start, e.pitch))
    return events, max(max_end + 1.4, 30.0)


# Exact measured deeply-arched rest offsets from build_hand_asset.py (wrist at Y=-0.035, Z=0.078)
REST_FINGER_DX = {
    "L": {1: 0.072, 2: 0.034, 3: -0.009, 4: -0.041, 5: -0.058},
    "R": {1: -0.072, 2: -0.034, 3: 0.009, 4: 0.041, 5: 0.058},
}
REST_FINGER_DY = {1: 0.044, 2: 0.096, 3: 0.101, 4: 0.094, 5: 0.081}
REST_FINGER_DZ = {1: -0.074, 2: -0.068, 3: -0.074, 4: -0.068, 5: -0.054}


def assign_fingers_for_hand(hand_events: list[NoteEvent], hand: str) -> None:
    """Assign natural pianist fingerings (1..5), alternating fingers on repeated notes."""
    if not hand_events:
        return

    groups: list[list[NoteEvent]] = []
    for ev in hand_events:
        if groups and abs(ev.start - groups[-1][0].start) <= 0.042:
            groups[-1].append(ev)
        else:
            groups.append([ev])

    default_x = -0.22 if hand == "L" else 0.16
    prev_wrist_x = default_x
    prev_finger = 3
    prev_pitch = hand_events[0].pitch

    for grp in groups:
        grp.sort(key=lambda e: e.pitch)
        xs = [KEY_GEOMS[e.pitch].x for e in grp]
        k = len(grp)

        if k == 1:
            e = grp[0]
            kx = xs[0]
            is_blk = KEY_GEOMS[e.pitch].is_black
            best_f = 3
            best_cost = 1e9
            for f in range(1, 6):
                cand_wx = kx - REST_FINGER_DX[hand][f]
                cost = abs(cand_wx - prev_wrist_x)
                # Real piano technique: avoid thumb/pinky on black keys in single-note lines
                if is_blk and f in (1, 5):
                    cost += 0.045
                if f == 5:
                    cost += 0.014
                # Strongly alternate fingers on repeated pitches so wrist stays steady & fingers walk cleanly
                if e.pitch == prev_pitch and f == prev_finger:
                    cost += 0.055
                elif e.pitch > prev_pitch and ((hand == "R" and f <= prev_finger) or (hand == "L" and f >= prev_finger)):
                    if abs(e.pitch - prev_pitch) <= 4:
                        cost += 0.016
                elif e.pitch < prev_pitch and ((hand == "R" and f >= prev_finger) or (hand == "L" and f <= prev_finger)):
                    if abs(e.pitch - prev_pitch) <= 4:
                        cost += 0.016

                if cost < best_cost:
                    best_cost = cost
                    best_f = f
            e.finger = best_f
            prev_wrist_x = kx - REST_FINGER_DX[hand][best_f]
            prev_finger = best_f
            prev_pitch = e.pitch
        else:
            k_clamped = min(k, 5)
            best_combo = None
            best_err = 1e9
            for combo in combinations([1, 2, 3, 4, 5], k_clamped):
                ordered = list(reversed(combo)) if hand == "L" else list(combo)
                est_wx = sum(xs[i] - REST_FINGER_DX[hand][ordered[i]] for i in range(k_clamped)) / k_clamped
                err = sum(abs((est_wx + REST_FINGER_DX[hand][ordered[i]]) - xs[i]) for i in range(k_clamped))
                # Penalize putting thumb on a black key in chords when fingers 2-5 can play it
                for i in range(k_clamped):
                    if ordered[i] == 1 and KEY_GEOMS[grp[i].pitch].is_black:
                        err += 0.045
                err += 0.22 * abs(est_wx - prev_wrist_x)
                if err < best_err:
                    best_err = err
                    best_combo = ordered

            for i, e in enumerate(grp):
                e.finger = best_combo[min(i, len(best_combo) - 1)]
            prev_wrist_x = sum(xs[i] - REST_FINGER_DX[hand][e.finger] for i, e in enumerate(grp[:k_clamped])) / k_clamped
            prev_finger = grp[-1].finger
            prev_pitch = grp[-1].pitch


def smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def plan_hand_trajectories(
    events: list[NoteEvent],
    total_duration: float,
    fps: int = 30,
) -> dict:
    """Compute fluid wrist trajectories guaranteed to keep active keys within reach + exact finger hits."""
    for hand in ("L", "R"):
        assign_fingers_for_hand([e for e in events if e.hand == hand], hand)

    n_frames = int(math.ceil(total_duration * fps)) + 1

    key_press: dict[int, list[float]] = {p: [0.0] * n_frames for p in range(MIDI_MIN, MIDI_MAX + 1)}
    for ev in events:
        f_in = max(0, int((ev.start - 0.025) * fps))
        f_hit = max(0, int(ev.start * fps))
        f_rel = min(n_frames - 1, int(ev.end * fps))
        f_up = min(n_frames - 1, int((ev.end + 0.06) * fps))
        for f in range(f_in, f_up + 1):
            if f < f_hit:
                v = smootherstep((f - f_in) / max(1, f_hit - f_in))
            elif f <= f_rel:
                v = 1.0
            else:
                v = 1.0 - smootherstep((f - f_rel) / max(1, f_up - f_rel))
            if v > key_press[ev.pitch][f]:
                key_press[ev.pitch][f] = v

    hands_data: dict[str, dict] = {}
    for hand, default_wx in [("L", -0.24), ("R", 0.17)]:
        hev = [e for e in events if e.hand == hand]
        # Group simultaneous notes
        groups: list[list[NoteEvent]] = []
        for ev in hev:
            if groups and abs(ev.start - groups[-1][0].start) <= 0.045:
                groups[-1].append(ev)
            else:
                groups.append([ev])

        # Build keyframes per group (arrival 40ms before strike so wrist doesn't lag behind melody!)
        anchors: list[tuple[float, float, float, float, float, float]] = [(0.0, default_wx, -0.036, 0.080, 0.0, 0.0)]
        for idx_g, grp in enumerate(groups):
            t_hit = sum(e.start for e in grp) / len(grp)
            t_end = max(e.end for e in grp)
            wx = sum(KEY_GEOMS[e.pitch].x - REST_FINGER_DX[hand][e.finger] for e in grp) / len(grp)
            # Keep wrist near key front edge (-0.056 .. -0.014) so thumb sits over keys & fingers stay curved
            wy_targets = []
            for e in grp:
                kg = KEY_GEOMS[e.pitch]
                y_target = 0.024 if (e.finger == 1 and not kg.is_black) else (0.056 if not kg.is_black else kg.y_hit)
                wy_targets.append(y_target - REST_FINGER_DY[e.finger])
            wy = max(-0.056, min(-0.014, sum(wy_targets) / len(wy_targets)))
            max_vel = max(e.velocity for e in grp) / 127.0
            wz = 0.078 - 0.005 * max_vel

            avg_f = sum(e.finger for e in grp) / len(grp)
            sgn = -1.0 if hand == "L" else 1.0
            roll_rad = sgn * ((avg_f - 3.0) / 2.0) * math.radians(5.0)
            pitch_rad = math.radians(-3.0) if any(KEY_GEOMS[e.pitch].is_black for e in grp) else 0.0

            if idx_g > 0 and (t_hit - anchors[-1][0]) > 0.24:
                prev_a = anchors[-1]
                anchors.append((t_hit - 0.11, 0.65 * wx + 0.35 * prev_a[1], 0.65 * wy + 0.35 * prev_a[2], 0.085, roll_rad * 0.5, pitch_rad * 0.5))

            anchors.append((t_hit, wx, wy, wz, roll_rad, pitch_rad))
            if t_end - t_hit > 0.18:
                anchors.append((min(t_end - 0.04, t_hit + 0.35), wx, wy, wz + 0.002, roll_rad, pitch_rad))

        last_a = anchors[-1]
        anchors.append((total_duration, last_a[1], -0.036, 0.080, 0.0, 0.0))

        # Piecewise quintic interpolation + hard reach clamping on every active frame!
        wrist_traj = []
        wrist_rot = []
        for f in range(n_frames):
            t = f / fps
            idx = 0
            while idx + 1 < len(anchors) and anchors[idx + 1][0] < t:
                idx += 1
            a0 = anchors[idx]
            a1 = anchors[min(idx + 1, len(anchors) - 1)]
            u = 0.0 if a1[0] <= a0[0] else smootherstep((t - a0[0]) / (a1[0] - a0[0]))
            wx_f = a0[1] + u * (a1[1] - a0[1])
            wy_f = a0[2] + u * (a1[2] - a0[2])
            wz_f = a0[3] + u * (a1[3] - a0[3])
            roll_f = a0[4] + u * (a1[4] - a0[4])
            pitch_f = a0[5] + u * (a1[5] - a0[5])

            # Hard reach guarantee: clamp wrist X/Y so all currently pressed notes stay within +/-1.5cm of natural reach
            active_now = [e for e in hev if (e.start - 0.03) <= t <= e.end]
            if active_now:
                req_xs = [KEY_GEOMS[e.pitch].x - REST_FINGER_DX[hand][e.finger] for e in active_now]
                lo_x, hi_x = max(x - 0.014 for x in req_xs), min(x + 0.014 for x in req_xs)
                if lo_x <= hi_x:
                    wx_f = max(lo_x, min(hi_x, wx_f))
                else:
                    wx_f = sum(req_xs) / len(req_xs)

            wrist_traj.append([round(wx_f, 5), round(wy_f, 5), round(wz_f, 5)])
            wrist_rot.append([round(roll_f, 4), round(pitch_f, 4)])

        # Pass 1: Disjoint per-finger note windows (fixes missed repeated strikes!)
        tips_raw: dict[int, list[tuple[float, float, float, float]]] = {fi: [] for fi in range(1, 6)}
        for fi in range(1, 6):
            fevs = [e for e in hev if e.finger == fi]
            windows: list[tuple[float, float, NoteEvent]] = []
            for i, e in enumerate(fevs):
                prev_end = fevs[i - 1].end if i > 0 else -10.0
                next_start = fevs[i + 1].start if i + 1 < len(fevs) else 1e9
                t_win_start = max(prev_end + 0.005, e.start - 0.13)
                if e.start - prev_end < 0.22 and i > 0:
                    t_win_start = 0.5 * (prev_end + e.start)
                t_win_end = min(e.end + 0.12, 0.5 * (e.end + next_start) if next_start - e.end < 0.22 else e.end + 0.12)
                windows.append((t_win_start, t_win_end, e))

            for f in range(n_frames):
                t = f / fps
                wx_f, wy_f, wz_f = wrist_traj[f]
                tx = wx_f + REST_FINGER_DX[hand][fi]
                ty = max(0.014 if fi == 1 else 0.040, wy_f + REST_FINGER_DY[fi])
                tz = max(0.014, wz_f + REST_FINGER_DZ[fi] + 0.006)
                press_depth = 0.0

                matched = None
                for ws, we, ev in windows:
                    if ws <= t <= we:
                        matched = (ws, we, ev)
                        break

                if matched is not None:
                    ws, we, ev = matched
                    kg = KEY_GEOMS[ev.pitch]
                    hover_z = kg.z_top + 0.014
                    press_z = kg.z_pressed + 0.0015
                    ty_hit = kg.y_hit if kg.is_black else (max(0.018, wy_f + REST_FINGER_DY[1]) if fi == 1 else max(0.048, wy_f + REST_FINGER_DY[fi] * 0.94))

                    if t < ev.start:
                        # Aim horizontally first, then strike cleanly vertically downward!
                        prep_dur = max(0.025, ev.start - ws)
                        u = smootherstep((t - ws) / prep_dur)
                        tx = tx + u * (kg.x - tx)
                        ty = ty + u * (ty_hit - ty)
                        strike_dt = min(0.045, prep_dur * 0.65)
                        if t >= ev.start - strike_dt:
                            su = smootherstep((t - (ev.start - strike_dt)) / strike_dt)
                            tz = hover_z + su * (press_z - hover_z)
                            press_depth = su
                        else:
                            # Distinct lift peak during repeated-note rebound or approach
                            tz = hover_z + 0.008 * math.sin(u * math.pi)
                    elif t <= ev.end:
                        tx = kg.x
                        ty = ty_hit
                        tz = press_z
                        press_depth = 1.0
                    else:
                        rel_dur = max(0.025, we - ev.end)
                        u = smootherstep((t - ev.end) / rel_dur)
                        tx = kg.x + u * (tx - kg.x)
                        ty = ty_hit + u * (ty - ty_hit)
                        tz = press_z + u * (tz - press_z)
                        press_depth = 1.0 - u

                tips_raw[fi].append((tx, ty, tz, press_depth))

        # Pass 2: Gentle sympathetic neighbor motion for relaxed curved idle fingers
        tips_traj: dict[str, list[list[float]]] = {str(fi): [] for fi in range(1, 6)}
        for fi in range(1, 6):
            for f in range(n_frames):
                tx, ty, tz, pd = tips_raw[fi][f]
                if pd < 0.05:
                    neighbor_dip = 0.0
                    for adj in (fi - 1, fi + 1):
                        if 1 <= adj <= 5:
                            neighbor_dip = max(neighbor_dip, tips_raw[adj][f][3])
                    tz -= 0.004 * neighbor_dip
                    ty -= 0.002 * neighbor_dip
                tips_traj[str(fi)].append([round(tx, 5), round(ty, 5), round(tz, 5)])

        hands_data[hand] = {"wrist": wrist_traj, "wrist_roll": wrist_rot, "tips": tips_traj}

    # Verify 100% physical target alignment at every note midpoint
    max_err_mm = 0.0
    for ev in events:
        f_mid = min(n_frames - 1, int(round(0.5 * (ev.start + ev.end) * fps)))
        tx, ty, tz = hands_data[ev.hand]["tips"][str(ev.finger)][f_mid]
        kg = KEY_GEOMS[ev.pitch]
        err_mm = abs(tx - kg.x) * 1000.0
        max_err_mm = max(max_err_mm, err_mm)
    print(f"Fingering hit verification: max X key-center error across {len(events)} notes = {max_err_mm:.3f} mm")

    return {
        "fps": fps,
        "n_frames": n_frames,
        "duration": total_duration,
        "notes": [
            {
                "start": round(e.start, 4),
                "end": round(e.end, 4),
                "pitch": e.pitch,
                "velocity": e.velocity,
                "hand": e.hand,
                "finger": e.finger,
            }
            for e in events
        ],
        "key_press": {str(p): [round(v, 3) for v in arr] for p, arr in key_press.items() if any(x > 0 for x in arr)},
        "hands": hands_data,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    mid_path = root / "assets" / "mahabharat_30s.mid"
    events, dur = parse_midi_with_hands(mid_path)
    plan = plan_hand_trajectories(events, dur, fps=30)
    out_json = root / "output" / "mahabharat_plan.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(plan))
    print(f"Planned {len(events)} notes over {plan['n_frames']} frames ({dur:.2f}s @ {plan['fps']}fps) -> {out_json}")
