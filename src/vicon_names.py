"""Vicon file name -> phase of the measurement day (26 Nov), for the later loader of the Vicon data.

The lab names one file per movement and attempt: ``<subject>_<movement>_<attempt>``, e.g.
``Sub2_ReducedKneeFlex_Right_01``. ``vicon_block`` matches on the **movement part only** (``ReducedKneeFlex_Right``),
case-insensitive and tolerant of the subject prefix (``sub1_``, ``Sub_``, ``Sub1_`` for subject 2: typos of the lab's
list), of separators (``_``, ``-``, space, none) and of a file extension (``.c3d``). The subject is NOT read from the
name: it comes from the folder / session, because the prefix is not reliable.

The attempt number is a hint, not the key. Vicon and the IMU recorder can count repeats differently (a trial
repeated in one system only); the recorder stores every attempt it made (``vicon_attempts`` in ``_meta.json``) and
the loader must check the pairing against the order of the blocks and the alignment of the knee curves, never rely
on the suffix alone.
"""
import re
from pathlib import Path
from typing import NamedTuple, Optional

# normalised movement part (lower case, letters only) -> phase of notebook 01, in protocol order (00 .. 09)
MOVEMENTS = {
    "static": "static_pose",
    "squatnormalpre": "sit_to_stand_normal_pre",
    "weightshiftleft": "sit_to_stand_shift_L",
    "weightshiftright": "sit_to_stand_shift_R",
    "pelvicdrop": "sit_to_stand_pelvic_drop",
    "reducedkneeflexleft": "sit_to_stand_reduced_flex_L",
    "reducedkneeflexright": "sit_to_stand_reduced_flex_R",
    "kneevalgusleft": "sit_to_stand_valgus_L",
    "kneevalgusright": "sit_to_stand_valgus_R",
    "squatnormalpost": "sit_to_stand_normal_post",
}
PROTOCOL_ORDER = list(MOVEMENTS.values())

_EXTENSION = re.compile(r"\.[A-Za-z][A-Za-z0-9]*$")
_ATTEMPT = re.compile(r"^(.*?)[\s_\-.]*(\d+)\s*$")
_SUBJECT = re.compile(r"^\s*sub(?:ject)?[\s_\-]*\d*[\s_\-]*", re.IGNORECASE)


class ViconMatch(NamedTuple):
    phase: str                  # phase of notebook 01, e.g. "sit_to_stand_reduced_flex_R"
    attempt: Optional[int]      # number at the end of the name (01 -> 1); None if the name has none
    movement: str               # the normalised movement part that matched, e.g. "reducedkneeflexright"


def movement_key(name):
    """'Sub_ReducedKneeFlex_Right_01.c3d' -> ('reducedkneeflexright', 1): movement part (lower case, letters only)
    and attempt number (None without one)."""
    stem = _EXTENSION.sub("", Path(str(name)).name.strip())
    m = _ATTEMPT.match(stem)
    body, attempt = (m[1], int(m[2])) if m else (stem, None)
    return re.sub(r"[^a-z]", "", _SUBJECT.sub("", body).lower()), attempt


def vicon_block(name):
    """The phase of notebook 01 that a Vicon file belongs to, with its attempt number: ``ViconMatch`` or None if the
    movement part is not one of the protocol. Example: 'Sub_ReducedKneeFlex_Right_02' -> ('sit_to_stand_reduced_flex_R',
    2, 'reducedkneeflexright')."""
    key, attempt = movement_key(name)
    phase = MOVEMENTS.get(key)
    return None if phase is None else ViconMatch(phase, attempt, key)
