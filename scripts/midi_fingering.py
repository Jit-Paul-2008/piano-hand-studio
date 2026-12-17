#!/usr/bin/env python3
"""MIDI parser, ONNX Transformer human fingering predictor, and PianoVAM-calibrated biomechanical IK planner."""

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

# Lumikey ONNX model black-key indices relative to A0=21: A#, C#, D#, F#, G#
LUMIKEY_BLACK_OFFSETS = {1, 4, 6, 9, 11}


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
            y_hit=0.046,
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


REST_FINGER_DX = {
    "L": {1: 0.0622, 2: 0.0264, 3: -0.0089, 4: -0.0325, 5: -0.0491},
    "R": {1: -0.0622, 2: -0.0264, 3: 0.0089, 4: 0.0325, 5: 0.0491},
}
REST_FINGER_DY = {1: 0.0839, 2: 0.1436, 3: 0.1529, 4: 0.1433, 5: 0.1089}
REST_FINGER_DZ = {1: -0.0750, 2: -0.0643, 3: -0.0679, 4: -0.0609, 5: -0.0527}
# Natural asymmetrical Pianist idle lift from PianoVAM (middle slightly higher arch than pinky/index)
IDLE_ARCH_Z = {1: 0.008, 2: 0.011, 3: 0.014, 4: 0.011, 5: 0.007}

# Anatomical maximum horizontal span (meters) between pairs of fingers (f_lo < f_hi)
MAX_FINGER_PAIR_GAP = {
    (1, 2): 0.112,
    (1, 3): 0.145,
    (1, 4): 0.168,
    (1, 5): 0.195,
    (2, 3): 0.070,
    (2, 4): 0.092,
    (2, 5): 0.122,
    (3, 4): 0.050,
    (3, 5): 0.078,
    (4, 5): 0.046,
}


def _chord_biomech_penalty(
    xs: list[float],
    ordered_fingers: list[int],
    hand: str,
    is_blacks: list[bool] | None = None,
) -> float:
    """Return biomechanical penalty for finger stretch; strongly rejects impossible stretches & unnecessary thumb-on-black."""
    est_wx = sum(xs[m] - REST_FINGER_DX[hand][ordered_fingers[m]] for m in range(len(xs))) / len(xs)
    reach_err = sum(abs((est_wx + REST_FINGER_DX[hand][ordered_fingers[m]]) - xs[m]) for m in range(len(xs)))
    penalty = reach_err * 95.0
    chord_span = (max(xs) - min(xs)) if xs else 0.0
    if is_blacks is not None and chord_span <= 0.122:
        for m, f_num in enumerate(ordered_fingers):
            if f_num == 1 and is_blacks[m]:
                penalty += 6.5
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            f_lo, f_hi = sorted((ordered_fingers[a], ordered_fingers[b]))
            gap = abs(xs[b] - xs[a])
            rest_gap = abs(REST_FINGER_DX[hand][f_lo] - REST_FINGER_DX[hand][f_hi])
            max_gap = MAX_FINGER_PAIR_GAP.get((f_lo, f_hi), 0.12)
            if gap > max_gap:
                penalty += 1000.0 + (gap - max_gap) * 500.0
            else:
                stretch = max(0.0, gap - rest_gap) / max(0.02, max_gap - rest_gap)
                penalty += 4.5 * (stretch ** 2)
    return penalty


def _lumikey_is_black(midi: int) -> float:
    if midi < 0:
        return -1.0
    return 1.0 if ((midi - 21) % 12) in LUMIKEY_BLACK_OFFSETS else 0.0


def _build_lumikey_tokens(current_midi: int, finger_last_midi: list[float], finger_last_time: list[float], lookahead: list[dict]) -> np.ndarray:
    tokens = np.zeros((26, 5), dtype=np.float32)
    tokens[:, 4] = -1.0
    ref_norm = (current_midi - 21) / 87.0

    for f in range(5):
        m = finger_last_midi[f]
        tokens[f, 0] = ((m - 21) / 87.0 - ref_norm) if m >= 0 else -1.0
        tokens[f, 1] = 1.0 if finger_last_time[f] == float("inf") else max(0.0, min(finger_last_time[f], 10.0)) / 10.0
        tokens[f, 2] = _lumikey_is_black(int(m)) if m >= 0 else -1.0
        tokens[f, 3] = 0.0

    tokens[5, 0] = ((current_midi - 21) % 12) / 11.0
    tokens[5, 1] = 0.0
    tokens[5, 2] = _lumikey_is_black(current_midi)
    tokens[5, 3] = 0.5

    for j in range(20):
        if j < len(lookahead):
            ln = lookahead[j]
            m = ln["midi"]
            tokens[6 + j, 0] = ((m - 21) / 87.0 - ref_norm) if m >= 0 else -1.0
            tu = ln["time_until"]
            tokens[6 + j, 1] = -1.0 if tu < 0 else min(tu / 1000.0, 10.0) / 10.0
            tokens[6 + j, 2] = _lumikey_is_black(m) if m >= 0 else -1.0
            tokens[6 + j, 3] = 1.0
        else:
            tokens[6 + j, :] = -1.0
    return tokens


def assign_fingers_transformer(hand_events: list[NoteEvent], hand: str, model_dir: Path) -> bool:
    """Predict natural human fingerings using the pretrained lumikey Transformer ONNX model."""
    onnx_path = model_dir / f"fingering_{'left' if hand == 'L' else 'right'}.onnx"
    if not onnx_path.exists() or not hand_events:
        return False
    try:
        import onnxruntime as ort
    except ImportError:
        return False

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    sorted_ev = sorted(hand_events, key=lambda e: (e.start, e.pitch))
    finger_last_midi = [-1.0] * 5
    finger_last_time = [float("inf")] * 5

    # Group simultaneous chord notes to prevent collisions within a single chord
    i = 0
    while i < len(sorted_ev):
        t0 = sorted_ev[i].start
        j = i + 1
        while j < len(sorted_ev) and abs(sorted_ev[j].start - t0) <= 0.042:
            j += 1
        chord = sorted_ev[i:j]

        if len(chord) == 1:
            ev = chord[0]
            lookahead = [
                {"midi": sorted_ev[k].pitch, "time_until": (sorted_ev[k].start - ev.start) * 1000.0}
                for k in range(i + 1, min(len(sorted_ev), i + 21))
            ]
            tok = _build_lumikey_tokens(ev.pitch, finger_last_midi, finger_last_time, lookahead)
            logits = sess.run(None, {inp_name: tok[None, :, :]})[0][0]
            # Avoid thumb on black key if an adjacent white-friendly finger is almost as likely
            if KEY_GEOMS[ev.pitch].is_black:
                logits[0] -= 3.2
            ev.finger = int(np.argmax(logits)) + 1

            fidx = ev.finger - 1
            finger_last_midi[fidx] = ev.pitch
            finger_last_time[fidx] = -(ev.end - ev.start)
            if i + 1 < len(sorted_ev):
                dt = sorted_ev[i + 1].start - ev.start
                for f in range(5):
                    if finger_last_time[f] != float("inf"):
                        finger_last_time[f] += dt
        else:
            # Multi-note chord: score each valid monotonic finger combo using Transformer logits + span feasibility
            chord_logits = []
            for idx_c, ev in enumerate(chord):
                lookahead = [
                    {"midi": sorted_ev[k].pitch, "time_until": (sorted_ev[k].start - ev.start) * 1000.0}
                    for k in range(i + idx_c + 1, min(len(sorted_ev), i + idx_c + 21))
                ]
                tok = _build_lumikey_tokens(ev.pitch, finger_last_midi, finger_last_time, lookahead)
                lg = sess.run(None, {inp_name: tok[None, :, :]})[0][0]
                if KEY_GEOMS[ev.pitch].is_black:
                    lg[0] -= 3.5
                chord_logits.append(lg)

            k_clamped = min(len(chord), 5)
            xs = [KEY_GEOMS[e.pitch].x for e in chord]
            blacks = [KEY_GEOMS[e.pitch].is_black for e in chord]
            best_combo = None
            best_score = -1e9
            for combo in combinations([1, 2, 3, 4, 5], k_clamped):
                ordered = list(reversed(combo)) if hand == "L" else list(combo)
                model_score = sum(float(chord_logits[m][ordered[m] - 1]) for m in range(k_clamped))
                score = model_score - _chord_biomech_penalty(xs, ordered, hand, blacks)
                if score > best_score:
                    best_score = score
                    best_combo = ordered

            for idx_c, ev in enumerate(chord):
                ev.finger = best_combo[min(idx_c, len(best_combo) - 1)]
                fidx = ev.finger - 1
                finger_last_midi[fidx] = ev.pitch
                finger_last_time[fidx] = -(ev.end - ev.start)
            if j < len(sorted_ev):
                dt = sorted_ev[j].start - t0
                for f in range(5):
                    if finger_last_time[f] != float("inf"):
                        finger_last_time[f] += dt
        i = j
    return True


def assign_fingers_heuristic(hand_events: list[NoteEvent], hand: str) -> None:
    """Fallback heuristic fingering if ONNX models are unavailable."""
    if not hand_events:
        return
    groups: list[list[NoteEvent]] = []
    for ev in hand_events:
        if groups and abs(ev.start - groups[-1][0].start) <= 0.042:
            groups[-1].append(ev)
        else:
            groups.append([ev])

    prev_wrist_x = -0.22 if hand == "L" else 0.16
    prev_finger = 3
    prev_pitch = hand_events[0].pitch

    for grp in groups:
        grp.sort(key=lambda e: e.pitch)
        xs = [KEY_GEOMS[e.pitch].x for e in grp]
        k = len(grp)
        if k == 1:
            e = grp[0]
            best_f, best_cost = 3, 1e9
            for f in range(1, 6):
                cost = abs((xs[0] - REST_FINGER_DX[hand][f]) - prev_wrist_x)
                if KEY_GEOMS[e.pitch].is_black and f in (1, 5):
                    cost += 0.045
                if e.pitch == prev_pitch and f == prev_finger:
                    cost += 0.055
                if cost < best_cost:
                    best_cost, best_f = cost, f
            e.finger = best_f
            prev_wrist_x = xs[0] - REST_FINGER_DX[hand][best_f]
            prev_finger, prev_pitch = best_f, e.pitch
        else:
            k_clamped = min(k, 5)
            best_combo, best_err = None, 1e9
            for combo in combinations([1, 2, 3, 4, 5], k_clamped):
                ordered = list(reversed(combo)) if hand == "L" else list(combo)
                est_wx = sum(xs[i] - REST_FINGER_DX[hand][ordered[i]] for i in range(k_clamped)) / k_clamped
                err = _chord_biomech_penalty(xs, ordered, hand) + 0.22 * abs(est_wx - prev_wrist_x)
                if err < best_err:
                    best_err, best_combo = err, ordered
            for i, e in enumerate(grp):
                e.finger = best_combo[min(i, len(best_combo) - 1)]
            prev_wrist_x = sum(xs[i] - REST_FINGER_DX[hand][e.finger] for i, e in enumerate(grp[:k_clamped])) / k_clamped
            prev_finger, prev_pitch = grp[-1].finger, grp[-1].pitch


def smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def plan_hand_trajectories(
    events: list[NoteEvent],
    total_duration: float,
    fps: int = 30,
    model_dir: Path | None = None,
) -> dict:
    """Compute Transformer-fingered, PianoVAM-calibrated biomechanical trajectories."""
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent.parent / "assets" / "models"

    for hand in ("L", "R"):
        hev = [e for e in events if e.hand == hand]
        used_onnx = assign_fingers_transformer(hev, hand, model_dir)
        if not used_onnx:
            assign_fingers_heuristic(hev, hand)
        else:
            print(f"Predicted {hand} hand fingerings with Transformer ONNX ({len(hev)} notes)")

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
    tips_state: dict[str, dict[int, list[list[float]]]] = {}

    for hand, default_wx in [("L", -0.24), ("R", 0.17)]:
        hev = [e for e in events if e.hand == hand]
        groups: list[list[NoteEvent]] = []
        for ev in hev:
            if groups and abs(ev.start - groups[-1][0].start) <= 0.045:
                groups[-1].append(ev)
            else:
                groups.append([ev])

        anchors: list[tuple[float, float, float, float, float, float]] = [(0.0, default_wx, -0.074, 0.072, 0.0, 0.0)]
        for idx_g, grp in enumerate(groups):
            t_hit = sum(e.start for e in grp) / len(grp)
            t_end = max(e.end for e in grp)
            wx = sum(KEY_GEOMS[e.pitch].x - REST_FINGER_DX[hand][e.finger] for e in grp) / len(grp)
            wy_targets = []
            for e in grp:
                kg = KEY_GEOMS[e.pitch]
                if e.finger == 1:
                    y_target = 0.072 if kg.is_black else 0.020
                else:
                    y_target = kg.y_hit if kg.is_black else 0.056
                wy_targets.append(y_target - REST_FINGER_DY[e.finger])
            wy = max(-0.098, min(-0.036 if any(KEY_GEOMS[e.pitch].is_black and e.finger == 1 for e in grp) else -0.052, sum(wy_targets) / len(wy_targets)))
            max_vel = max(e.velocity for e in grp) / 127.0
            has_pinky_white = any(e.finger == 5 and not KEY_GEOMS[e.pitch].is_black for e in grp)
            wz = (0.064 if has_pinky_white else 0.070) - 0.004 * max_vel

            avg_f = sum(e.finger for e in grp) / len(grp)
            sgn = -1.0 if hand == "L" else 1.0
            # Natural forearm pronation/supination roll toward active side (helps short pinky drop cleanly)
            roll_rad = sgn * ((avg_f - 3.0) / 2.0) * math.radians(10.5)
            pitch_rad = math.radians(-3.5) if any(KEY_GEOMS[e.pitch].is_black for e in grp) else 0.0

            if idx_g > 0 and (t_hit - anchors[-1][0]) > 0.24:
                prev_a = anchors[-1]
                anchors.append((t_hit - 0.11, 0.65 * wx + 0.35 * prev_a[1], 0.65 * wy + 0.35 * prev_a[2], 0.072, roll_rad * 0.5, pitch_rad * 0.5))

            anchors.append((t_hit, wx, wy, wz, roll_rad, pitch_rad))
            if t_end - t_hit > 0.18:
                anchors.append((min(t_end - 0.04, t_hit + 0.35), wx, wy, wz + 0.002, roll_rad, pitch_rad))

        last_a = anchors[-1]
        anchors.append((total_duration, last_a[1], -0.068, 0.068, 0.0, 0.0))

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

            # Subtle organic breathing / phrase sway
            wz_f += 0.0012 * math.sin(t * 2.1 + (0.0 if hand == "L" else 0.9))

            active_now = [e for e in hev if (e.start - 0.03) <= t <= e.end]
            if active_now:
                req_xs = [KEY_GEOMS[e.pitch].x - REST_FINGER_DX[hand][e.finger] for e in active_now]
                lo_x, hi_x = max(x - 0.014 for x in req_xs), min(x + 0.014 for x in req_xs)
                wx_f = max(lo_x, min(hi_x, wx_f)) if lo_x <= hi_x else (sum(req_xs) / len(req_xs))

            wrist_traj.append([round(wx_f, 5), round(wy_f, 5), round(wz_f, 5)])
            wrist_rot.append([round(roll_f, 4), round(pitch_f, 4)])

        tips_raw: dict[int, list[tuple[float, float, float, float]]] = {fi: [] for fi in range(1, 6)}
        for fi in range(1, 6):
            fevs = [e for e in hev if e.finger == fi]
            windows: list[tuple[float, float, NoteEvent]] = []
            for i, e in enumerate(fevs):
                prev_end = fevs[i - 1].end if i > 0 else -10.0
                next_start = fevs[i + 1].start if i + 1 < len(fevs) else 1e9
                t_win_start = max(prev_end + 0.005, e.start - 0.14)
                if e.start - prev_end < 0.22 and i > 0:
                    t_win_start = 0.5 * (prev_end + e.start)
                t_win_end = min(e.end + 0.12, 0.5 * (e.end + next_start) if next_start - e.end < 0.22 else e.end + 0.12)
                windows.append((t_win_start, t_win_end, e))

            for f in range(n_frames):
                t = f / fps
                wx_f, wy_f, wz_f = wrist_traj[f]
                tx = wx_f + REST_FINGER_DX[hand][fi]
                min_forward_dy = 0.045 if fi == 1 else (0.095 if fi == 5 else 0.108)
                ty = max(0.012 if fi == 1 else 0.044, wy_f + max(min_forward_dy, REST_FINGER_DY[fi]))
                tz = max(0.012, wz_f + REST_FINGER_DZ[fi] + IDLE_ARCH_Z[fi])
                press_depth = 0.0

                matched = None
                for ws, we, ev in windows:
                    if ws <= t <= we:
                        matched = (ws, we, ev)
                        break

                if matched is not None:
                    ws, we, ev = matched
                    kg = KEY_GEOMS[ev.pitch]
                    hover_z = kg.z_top + 0.013
                    press_z = kg.z_pressed + 0.0015
                    min_hit_y = wy_f + min_forward_dy
                    ty_hit = max(min_hit_y, kg.y_hit) if kg.is_black else (max(0.016, wy_f + REST_FINGER_DY[1]) if fi == 1 else max(0.048, wy_f + REST_FINGER_DY[fi] * 0.96, min_hit_y))

                    if t < ev.start:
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

        tips_state[hand] = tips_raw
        tips_traj: dict[str, list[list[float]]] = {str(fi): [] for fi in range(1, 6)}
        for fi in range(1, 6):
            for f in range(n_frames):
                tx, ty, tz, pd = tips_raw[fi][f]
                if pd < 0.05:
                    neighbor_dip = 0.0
                    for adj in (fi - 1, fi + 1):
                        if 1 <= adj <= 5:
                            neighbor_dip = max(neighbor_dip, tips_raw[adj][f][3])
                    tz -= 0.0045 * neighbor_dip
                    ty -= 0.0020 * neighbor_dip
                tips_traj[str(fi)].append([round(tx, 5), round(ty, 5), round(tz, 5)])

        hands_data[hand] = {"wrist": wrist_traj, "wrist_roll": wrist_rot, "tips": tips_traj}

    # Inter-hand thumb collision guard: keep idle thumbs separated when hands approach C4
    for f in range(n_frames):
        lt = hands_data["L"]["tips"]["1"][f]
        rt = hands_data["R"]["tips"]["1"][f]
        overlap = lt[0] - (rt[0] - 0.030)
        if overlap > 0:
            l_pd = tips_state["L"][1][f][3]
            r_pd = tips_state["R"][1][f][3]
            if l_pd < 0.2 and r_pd < 0.2:
                lt[0] = round(lt[0] - overlap * 0.55, 5)
                rt[0] = round(rt[0] + overlap * 0.55, 5)
                lt[2] = round(lt[2] + 0.005, 5)
                rt[2] = round(rt[2] + 0.005, 5)
            elif l_pd < 0.2:
                lt[0] = round(lt[0] - overlap, 5)
                lt[2] = round(lt[2] + 0.007, 5)
            elif r_pd < 0.2:
                rt[0] = round(rt[0] + overlap, 5)
                rt[2] = round(rt[2] + 0.007, 5)

    # Verify 100% key-center hit accuracy across all notes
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
