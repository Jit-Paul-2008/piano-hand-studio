"""Dynamic-programming piano fingering (Viterbi over chord fingerings).

Costs follow common pianist rules: keep the hand still, avoid big stretches inside a chord, thumb and pinky
prefer white keys, the thumb may pass under 2/3/4 but other fingers do not cross, fast repeats of one finger
on different keys are bad, and a finger that is still holding a key cannot be reused.
"""
from itertools import combinations

from .keyboard import KEYS
from .midi_io import Note, onset_groups

# Comfortable and maximum spread between finger pairs (metres, at the fingertips)
COMFORT = {(1, 2): 0.045, (1, 3): 0.075, (1, 4): 0.095, (1, 5): 0.115, (2, 3): 0.025, (2, 4): 0.05,
           (2, 5): 0.07, (3, 4): 0.025, (3, 5): 0.048, (4, 5): 0.024}
MAXSPAN = {(1, 2): 0.10, (1, 3): 0.13, (1, 4): 0.155, (1, 5): 0.19, (2, 3): 0.055, (2, 4): 0.085,
           (2, 5): 0.115, (3, 4): 0.045, (3, 5): 0.075, (4, 5): 0.05}


def finger_dx(hand: str, f: int, dx: dict[int, float]) -> float:
    return dx[f]


def assign(notes: list[Note], hand: str, rest_dx: dict[int, float]) -> None:
    """rest_dx: this hand's fingertip x offset from the wrist at the relaxed pose."""
    groups = onset_groups([n for n in notes if n.hand == hand])
    if not groups:
        return
    states_per_group = []
    for g in groups:
        g.sort(key=lambda n: n.pitch)
        k = min(len(g), 5)
        played = g[:k] if hand == "R" else g[-k:]  # extra notes beyond 5: drop the inner/top ones
        combos = [list(c) if hand == "R" else list(c)[::-1] for c in combinations(range(1, 6), k)]
        # combos are fingers for `played` ordered by pitch ascending
        states = []
        for c in combos:
            xs = [KEYS[n.pitch].x for n in played]
            centre = sum(x - finger_dx(hand, f, rest_dx) for x, f in zip(xs, c)) / k
            cost = 0.0
            for i in range(k):
                for j in range(i + 1, k):
                    a, b = sorted((c[i], c[j]))
                    gap = abs(xs[j] - xs[i])
                    if gap > MAXSPAN[(a, b)]:
                        cost += 50 + 200 * (gap - MAXSPAN[(a, b)])
                    cost += 30 * max(0.0, gap - COMFORT[(a, b)]) ** 1.5 * 10
            for n, f in zip(played, c):
                if KEYS[n.pitch].is_black:
                    cost += {1: 2.0, 5: 1.0}.get(f, 0.0)
            states.append((c, played, centre, cost))
        states_per_group.append(states)

    INF = float("inf")
    best = [[INF] * len(s) for s in states_per_group]
    back = [[-1] * len(s) for s in states_per_group]
    for i, st in enumerate(states_per_group[0]):
        best[0][i] = st[3]
    for gi in range(1, len(groups)):
        dt = max(0.03, groups[gi][0].start - groups[gi - 1][0].start)
        for j, (c, played, centre, cost) in enumerate(states_per_group[gi]):
            for i, (pc, pplayed, pcentre, _) in enumerate(states_per_group[gi - 1]):
                if best[gi - 1][i] == INF:
                    continue
                t = best[gi - 1][i] + cost + transition(hand, pc, pplayed, pcentre, c, played, centre, dt)
                if t < best[gi][j]:
                    best[gi][j], back[gi][j] = t, i
    j = min(range(len(best[-1])), key=lambda i: best[-1][i])
    for gi in range(len(groups) - 1, -1, -1):
        c, played, _, _ = states_per_group[gi][j]
        for n, f in zip(played, c):
            n.finger = f
        j = back[gi][j]


def transition(hand, pc, pplayed, pcentre, c, played, centre, dt) -> float:
    move = abs(centre - pcentre)
    cost = 8.0 * move / (dt ** 0.5)
    # same finger on a different key soon after: hand must jump
    for pf, pn in zip(pc, pplayed):
        for f, n in zip(c, played):
            if f == pf:
                if n.pitch != pn.pitch:
                    cost += 1.5 / max(dt, 0.08)
                elif pn.end > n.start - 0.02:
                    cost += 3.0
            # finger still holding a key that is still down
            if f == pf and pn.end > n.start + 0.05 and n.pitch != pn.pitch:
                cost += 8.0
    # crossings between consecutive single notes
    if len(pc) == 1 and len(c) == 1:
        pf, f = pc[0], c[0]
        up = KEYS[played[0].pitch].x - KEYS[pplayed[0].pitch].x
        direction = 1 if hand == "R" else -1  # moving away from the thumb
        if up * direction > 0 and f < pf and f != 1:
            cost += 6.0  # finger crossing over toward pinky side without the thumb
        if up * direction < 0 and f > pf and pf != 1:
            cost += 6.0 if not (pf == 1) else 0.0
        if f == 1 and pf in (2, 3, 4) and up * direction > 0:
            cost += 0.8  # thumb under: fine
        if pf == 1 and f in (2, 3, 4) and up * direction < 0:
            cost += 0.8  # cross over thumb: fine
    return cost
