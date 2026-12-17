"""Performance planner: notes -> per-frame wrist pose, elbow, finger joint angles and key depression.

Every finger pose comes from the FK solver in handmodel.py, so the fingers stay inside anatomical joint limits.
Fingertips are aimed at the exact key surface."""
import math

import numpy as np

from . import fingering
from .handmodel import HandModel
from .keyboard import KEY_TRAVEL, KEYS
from .midi_io import Note, onset_groups

# Starting guess for the relaxed pose relative to the (over-curled) rest pose: (spread, flex1, flex2) per finger.
# HandPlanner refines it so all five fingertips rest at the same height (TIP_LEVEL below the wrist).
PRIOR = {1: np.array([0.0, 0.0, 0.0]), 2: np.array([0.0, 0.12, -0.42]), 3: np.array([0.0, 0.12, -0.42]),
         4: np.array([0.0, 0.12, -0.42]), 5: np.array([0.0, 0.10, -0.38])}
CONTACT = 0.004       # fingertip bone tail sits this far above the touching skin
IDLE_LIFT = 0.006     # idle fingertips float this far above the white key tops
FOREARM = 0.2385 * 0.998
TIP_LEVEL = -0.060    # relaxed fingertip height relative to the wrist joint


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def quat_from_mat(m: np.ndarray) -> list[float]:
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    return [round(v, 6) for v in q]


def rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


class HandPlanner:
    def __init__(self, hm: HandModel, side: str, notes: list[Note], fps: int, n_frames: int, body_x: float):
        self.hm, self.side, self.fps, self.n = hm, side, fps, n_frames
        self.notes = [n for n in notes if n.hand == side]
        L = hm.sides[side]["wrist_rest"]
        self.R_rest = L[:3, :3]
        self.rest_loc = L[:3, 3]
        self.sgn = 1.0 if side == "R" else -1.0
        self.shoulder = np.array([body_x + self.sgn * 0.20, -0.62])
        self.prior = {}
        for f in range(1, 6):
            g = self.R_rest @ hm.tip_local(side, f, PRIOR[f])
            if f == 1:  # thumb tucked forward along the keys, not splayed sideways
                want = np.array([g[0] * 0.78, g[1] + 0.032, TIP_LEVEL])
            else:
                want = np.array([g[0], g[1] + (0.012 if f in (2, 3, 4) else 0.0), TIP_LEVEL])
            self.prior[f] = hm.solve(side, f, self.R_rest.T @ want, PRIOR[f], w_prior=2e-5, iters=30)
        self.offs = {f: self.R_rest @ hm.tip_local(side, f, self.prior[f]) for f in range(1, 6)}
        self.dx = {f: float(self.offs[f][0]) for f in range(1, 6)}

    def compute_visual_ends(self) -> None:
        """A finger lets go of a key when the hand has to move on, unless the key is held well past the next chord
        (then the hand stays and keeps it down). Audio is unaffected; this only shapes the motion."""
        onsets = sorted({round(g[0].start, 4) for g in onset_groups(self.notes)})
        self.vis_end = {}
        for n in self.notes:
            nxt = next((o for o in onsets if o > n.start + 0.01), None)
            if nxt is None or n.end > nxt + 0.08:
                self.vis_end[id(n)] = n.end
            else:
                self.vis_end[id(n)] = max(n.start + 0.03, min(n.end, nxt - 0.06))

    # ---------- wrist path ----------
    def y_on_key(self, key, natural_y: float, f: int) -> float:
        if key.is_black:
            return min(0.14, max(0.07, natural_y))
        return min(0.06 if f == 1 else 0.10, max(0.006, natural_y))

    @staticmethod
    def preferred_y(key, f: int) -> float:
        if key.is_black:
            return 0.09 if f == 1 else 0.11
        return 0.025 if f == 1 else 0.055

    def yaw_at(self, x: float, y: float) -> float:
        d = np.array([self.shoulder[0] - x, self.shoulder[1] - y])
        return -0.55 * math.atan2(-d[0], -d[1])

    def rotated_offs(self, yaw: float) -> dict:
        Rz = rot("z", yaw)
        return {f: Rz @ self.offs[f] for f in range(1, 6)}

    def anchors(self):
        groups = [g for g in onset_groups(self.notes) if any(n.finger for n in g)]
        out = []
        for g in groups:
            played = [n for n in g if n.finger]
            t0 = g[0].start
            fingers_now = {n.finger for n in played}
            held = [n for n in self.notes if n.finger and n.start < t0 - 0.01 and n.end > t0 + 0.08
                    and n.finger not in fingers_now]
            played = played + held
            offs = self.offs
            for _ in range(3):  # fixed point: hand yaw depends on where the wrist ends up
                need = [KEYS[n.pitch].x - offs[n.finger][0] for n in played]
                cx = float(0.5 * (min(need) + max(need)))  # centre between the extremes: stretches split evenly
                cy = float(np.clip(np.mean([self.preferred_y(KEYS[n.pitch], n.finger) - offs[n.finger][1]
                                            for n in played]), -0.08, -0.01))
                offs = self.rotated_offs(self.yaw_at(cx, cy))
            black = any(KEYS[n.pitch].is_black for n in played)
            fbar = np.mean([n.finger for n in played])
            release = max(self.vis_end[id(n)] for n in g if n.finger)
            out.append((g[0].start, cx, cy, black, fbar, max(n.velocity for n in played) / 127, release))
        return out

    def wrist_path(self):
        A = self.anchors()
        t = np.arange(self.n) / self.fps
        if not A:
            A = [(0.0, KEYS[72 if self.side == "R" else 48].x - self.dx[3], -0.045, False, 3.0, 0.5, 0.0)]
        keys_t, keys_v = [], []
        for i, (tg, cx, cy, black, fbar, vel, _rel) in enumerate(A):
            if i > 0:
                ptg, pcx, pcy, pblack, pf, _, prel = A[i - 1]
                dist = math.hypot(cx - pcx, cy - pcy)
                dur = min(0.35, max(0.07, 0.06 + dist * 1.3))
                # leave only after the previous chord is released, but always leave enough time to arrive
                t_start = max(ptg + 0.03, tg - 0.02 - dur, min(prel - 0.03, tg - 0.09))
                keys_t.append(t_start); keys_v.append(keys_v[-1])
            roll = self.sgn * (fbar - 3.0) / 2.0 * math.radians(9)
            keys_t.append(tg - 0.02); keys_v.append((cx, cy, 0.008 if black else 0.0, roll))
        keys_t = np.array(keys_t)
        V = np.array(keys_v)
        out = np.empty((self.n, 4))
        for f, tt in enumerate(t):
            j = np.searchsorted(keys_t, tt) - 1
            if j < 0:
                out[f] = V[0]
            elif j >= len(keys_t) - 1:
                out[f] = V[-1]
            else:
                u = smoothstep((tt - keys_t[j]) / max(1e-6, keys_t[j + 1] - keys_t[j]))
                out[f] = V[j] + u * (V[j + 1] - V[j])
        z_base = IDLE_LIFT + CONTACT - np.mean([self.offs[f][2] for f in range(1, 6)])
        z = z_base + out[:, 2] + 0.0012 * np.sin(t * 1.7 + (0 if self.side == "R" else 1.3))
        # arm weight: a small dip on loud chords
        for n in self.notes:
            if n.finger:
                k = (t - n.start)
                z -= 0.0025 * (n.velocity / 127) * np.exp(-((k - 0.03) / 0.06) ** 2)
        return np.column_stack([out[:, 0], out[:, 1], z, out[:, 3]])

    # ---------- per-frame solve ----------
    def plan(self):
        self.strike_err = []
        self.compute_visual_ends()
        wp = self.wrist_path()
        t_arr = np.arange(self.n) / self.fps
        by_finger = {f: sorted([n for n in self.notes if n.finger == f], key=lambda n: n.start) for f in range(1, 6)}
        wrist_loc, wrist_q, elbow, angles = [], [], [], {f: [] for f in range(1, 6)}
        warm = {f: self.prior[f].copy() for f in range(1, 6)}
        miss = 0.0
        ptr = {f: 0 for f in range(1, 6)}
        for fi in range(self.n):
            t = t_arr[fi]
            x, y, z, roll = wp[fi]
            loc = np.array([x, y, z])
            d = np.array([self.shoulder[0] - x, self.shoulder[1] - y])
            d /= np.linalg.norm(d)
            R = rot("z", self.yaw_at(x, y)) @ rot("y", roll) @ self.R_rest
            el = loc + FOREARM * np.array([d[0], d[1], 0.15]) / math.sqrt(1 + 0.15 ** 2)
            wrist_loc.append([round(v, 5) for v in loc]); elbow.append([round(v, 5) for v in el])
            wrist_q.append(quat_from_mat(R))
            for f in range(1, 6):
                lst = by_finger[f]
                while ptr[f] < len(lst) and self.vis_end[id(lst[ptr[f]])] + 0.12 < t:
                    ptr[f] += 1
                prior_tip = loc + R @ self.hm.tip_local(self.side, f, self.prior[f])
                tgt, w = self.finger_target(lst, ptr[f], t, prior_tip, f)
                if w <= 0.0:
                    th = self.prior[f]
                else:
                    th = self.hm.solve(self.side, f, R.T @ (tgt - loc), self.prior[f], warm[f])
                    if w >= 0.999 and 0.0 <= t - self._cur.start <= 0.1:  # accuracy at the strike
                        got = loc + R @ self.hm.tip_local(self.side, f, th)
                        e = float(abs(got[0] - tgt[0]) + max(0.0, abs(got[1] - tgt[1]) - 0.02))  # sideways error, plus depth error beyond 2 cm
                        self.strike_err.append(e)
                        if e > miss:
                            miss, self.worst = e, (round(t, 2), f, [round(v * 1000) for v in tgt - loc])
                warm[f] = th
                angles[f].append([round(float(v), 4) for v in th])
        return {"wrist_loc": wrist_loc, "wrist_quat": wrist_q, "elbow": elbow,
                "fingers": {str(f): angles[f] for f in angles}, "max_miss_mm": round(miss * 1000, 2),
                "p95_miss_mm": round(float(np.percentile(self.strike_err, 95)) * 1000 if self.strike_err else 0.0, 2)}

    def finger_target(self, lst, i, t, prior_tip, f):
        """Return (world target, engagement weight) for one finger at time t."""
        best = None
        for n in lst[max(0, i - 1): i + 2]:
            a = n.start - 0.20
            r = self.vis_end[id(n)] + 0.12
            if a <= t <= r:
                best = n
                break
        if best is None:
            return prior_tip, 0.0
        n = best
        self._cur = n
        end = self.vis_end[id(n)]
        key = KEYS[n.pitch]
        ky = self.y_on_key(key, prior_tip[1], f)
        top = key.z_top + CONTACT
        vel = n.velocity / 127
        strike = 0.075 - 0.03 * vel
        lift = 0.006 + 0.010 * vel
        if t < n.start - strike:  # approach and lift
            u = smoothstep((t - (n.start - 0.20)) / max(0.01, 0.20 - strike))
            xy = prior_tip[:2] + u * (np.array([key.x, ky]) - prior_tip[:2])
            zz = prior_tip[2] + u * (top + lift - prior_tip[2])
            return np.array([xy[0], xy[1], zz]), max(u, 1e-3)
        if t < end:  # strike down, then hold the key at the bottom of its travel
            depth = key_depth(n, t)
            if t < n.start:
                u = (t - (n.start - strike)) / strike
                zz = top + lift * (1 - u * u)
            else:
                zz = top - KEY_TRAVEL * depth
            return np.array([key.x, ky, zz]), 1.0
        u = smoothstep((t - end) / 0.12)  # release
        p = np.array([key.x, ky, top - KEY_TRAVEL * key_depth(n, t) * (1 - u)])
        return p + u * (prior_tip - p), max(1.0 - u, 1e-3)


def key_depth(n: Note, t: float) -> float:
    if t < n.start - 0.012:
        return 0.0
    if t < n.start + 0.012:
        return smoothstep((t - n.start + 0.012) / 0.024)
    if t < n.end:
        return 1.0
    return 1.0 - smoothstep((t - n.end) / 0.06)


def key_keyframes(notes: list[Note]) -> dict[str, list[list[float]]]:
    per: dict[int, list[Note]] = {}
    for n in notes:
        per.setdefault(n.pitch, []).append(n)
    out = {}
    for p, ns in per.items():
        ns.sort(key=lambda n: n.start)
        kf = []
        for i, n in enumerate(ns):
            end = min(n.end, ns[i + 1].start - 0.03) if i + 1 < len(ns) else n.end
            end = max(end, n.start + 0.03)
            kf += [[n.start - 0.012, 0.0], [n.start + 0.012, 1.0], [end, 1.0], [end + 0.06, 0.0]]
        out[str(p)] = [[round(a, 4), b] for a, b in kf]
    return out


def build_plan(notes: list[Note], fps: int, duration: float, hm: HandModel | None = None) -> dict:
    hm = hm or HandModel()
    body_x = KEYS[60].x
    n_frames = int(math.ceil(duration * fps))
    hands = {}
    for side in ("L", "R"):
        hp = HandPlanner(hm, side, notes, fps, n_frames, body_x)
        fingering.assign(notes, side, hp.dx)
        hands[side] = hp.plan()
    return {
        "fps": fps, "n_frames": n_frames, "duration": duration,
        "notes": [{"start": round(n.start, 4), "end": round(n.end, 4), "pitch": n.pitch, "velocity": n.velocity,
                   "hand": n.hand, "finger": n.finger} for n in notes],
        "keys": key_keyframes(notes),
        "hands": hands,
    }
