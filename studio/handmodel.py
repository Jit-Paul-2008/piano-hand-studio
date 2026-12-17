"""Forward kinematics + damped least-squares finger solver that mirrors Blender's pose evaluation.

Angles are (spread, flex1, flex2) per finger, in radians, relative to the rest pose of assets/piano_hands.blend:
  spread -> local Z of segment 1, flex1 -> local X of segment 1, flex2 -> local X of segment 2,
  segment 3 gets DIP_COUPLING * flex2 (the DIP joint follows the PIP joint in real hands).
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ROOT

DIP_COUPLING = 0.7
# Limits relative to rest (rest is strongly curled, so most motion is opening = negative flex).
# per-finger (spread, flex1, flex2) ranges in degrees, relative to the rig's rest pose
LIMITS = {
    1: np.radians([[-40, 50], [-40, 60], [-60, 45]]),  # thumb: +spread swings the tip forward
    2: np.radians([[-22, 22], [-55, 25], [-70, 20]]),
    3: np.radians([[-15, 15], [-55, 25], [-70, 20]]),
    4: np.radians([[-18, 18], [-55, 25], [-70, 20]]),
    5: np.radians([[-30, 30], [-55, 25], [-70, 20]]),
}


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def joint_mats(angles) -> list[np.ndarray]:
    spread, f1, f2 = angles
    return [rot_z(spread) @ rot_x(f1), rot_x(f2), rot_x(DIP_COUPLING * f2)]


class HandModel:
    def __init__(self, rig_json: Path = ROOT / "assets" / "hand_rig.json"):
        d = json.loads(Path(rig_json).read_text())
        self.sides = {}
        for side, sd in d["sides"].items():
            bones = {n: (np.array(b["matrix_local"]), b["length"]) for n, b in sd["bones"].items()}
            wrist_L, _ = bones[f"wrist.{side}"]
            fingers = {}
            for f, chain in sd["chains"].items():
                segs = chain[-3:]
                offs = []
                prev = wrist_L
                for n in segs:
                    L, _ = bones[n]
                    offs.append(np.linalg.inv(prev) @ L)
                    prev = L
                fingers[int(f)] = {"offs": offs, "tip": np.array([0, bones[segs[-1]][1], 0, 1.0]), "names": segs}
            self.sides[side] = {"wrist_rest": wrist_L, "fingers": fingers}

    def tip_local(self, side: str, f: int, angles) -> np.ndarray:
        """Fingertip position in the wrist bone's local frame."""
        fd = self.sides[side]["fingers"][f]
        m = np.eye(4)
        for off, r in zip(fd["offs"], joint_mats(angles)):
            m = m @ off @ r
        return (m @ fd["tip"])[:3]

    def solve(self, side, f, target_local, prior, warm=None, w_prior=0.0015, iters=10):
        """Damped least squares toward target_local with a pull toward the prior pose and hard limits."""
        lim = LIMITS[f]
        th = np.array(warm if warm is not None else prior, dtype=float)
        prior = np.asarray(prior, dtype=float)
        tgt = np.asarray(target_local)
        eps = 1e-4
        for _ in range(iters):
            p = self.tip_local(side, f, th)
            err = tgt - p
            if err @ err < 1e-8:
                break
            J = np.empty((3, 3))
            for j in range(3):
                d = th.copy()
                d[j] += eps
                J[:, j] = (self.tip_local(side, f, d) - p) / eps
            A = J.T @ J + w_prior * np.eye(3)
            b = J.T @ err + w_prior * (prior - th)
            th = np.clip(th + np.linalg.solve(A, b), lim[:, 0], lim[:, 1])
        return th
