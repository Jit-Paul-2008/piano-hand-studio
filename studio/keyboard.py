"""88-key keyboard geometry in metres. X is centred on the keyboard, Y=0 is the key front, Y grows toward
the fallboard, Z=0 is the white key top surface."""
from dataclasses import dataclass

MIDI_MIN, MIDI_MAX = 21, 108
WHITE_KEY_PITCH = 0.0235
WHITE_KEY_WIDTH = 0.0222
WHITE_KEY_LEN = 0.150
BLACK_KEY_WIDTH = 0.0124
BLACK_KEY_LEN = 0.095
BLACK_KEY_HEIGHT = 0.012
KEY_TRAVEL = 0.0095
BLACK_PC = {1, 3, 6, 8, 10}
BLACK_OFFSET_RATIO = {1: 0.56, 3: 0.72, 6: 0.54, 8: 0.65, 10: 0.76}


@dataclass(frozen=True)
class Key:
    pitch: int
    is_black: bool
    x: float
    width: float
    length: float
    z_top: float
    y_front: float  # front edge of the playable top surface

    @property
    def y_hit(self) -> float:
        """Where a fingertip naturally lands on this key."""
        return 0.115 if self.is_black else 0.040


def _build() -> dict[int, Key]:
    whites = [p for p in range(MIDI_MIN, MIDI_MAX + 1) if p % 12 not in BLACK_PC]
    x0 = -len(whites) * WHITE_KEY_PITCH / 2 + WHITE_KEY_PITCH / 2
    keys: dict[int, Key] = {}
    wx = {}
    for i, p in enumerate(whites):
        wx[p] = x0 + i * WHITE_KEY_PITCH
        keys[p] = Key(p, False, wx[p], WHITE_KEY_WIDTH, WHITE_KEY_LEN, 0.0, 0.0)
    for p in range(MIDI_MIN, MIDI_MAX + 1):
        if p % 12 in BLACK_PC:
            x = wx[p - 1] + BLACK_OFFSET_RATIO[p % 12] * WHITE_KEY_PITCH
            keys[p] = Key(p, True, x, BLACK_KEY_WIDTH, BLACK_KEY_LEN, BLACK_KEY_HEIGHT, WHITE_KEY_LEN - BLACK_KEY_LEN)
    return keys


KEYS = _build()
KEYBOARD_WIDTH = sum(1 for k in KEYS.values() if not k.is_black) * WHITE_KEY_PITCH
