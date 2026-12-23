"""Leakage checks over complete user rosters.

Pass every requested user of every split, including users that will later be
excluded for missing labels or content. Error messages contain counts and split
names only, never identifiers.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

SPLITS: tuple[str, ...] = ("train", "validation", "test")


class SplitError(ValueError):
    """The split rosters are invalid."""


def validate_split_rosters(
    rosters: Mapping[str, Iterable[object]], *, required: Sequence[str] = SPLITS
) -> None:
    """Reject unknown splits, missing or duplicate IDs, overlap and empty required splits.

    IDs are compared after trimming and case folding, so the same account
    written two ways cannot sit in two splits.
    """
    unknown = sorted(set(rosters) - set(SPLITS))
    if unknown:
        raise SplitError(f"{len(unknown)} unknown split names; allowed: {', '.join(SPLITS)}")
    seen: dict[str, set[str]] = {}
    for name in SPLITS:
        if name not in rosters:
            continue
        ids = list(rosters[name])
        missing = sum(1 for i in ids if not isinstance(i, str) or not i.strip())
        if missing:
            raise SplitError(f"split {name!r}: {missing} missing user identifiers")
        normalized = [i.strip().casefold() for i in ids]
        duplicates = len(normalized) - len(set(normalized))
        if duplicates:
            raise SplitError(f"split {name!r}: {duplicates} duplicate user identifiers")
        seen[name] = set(normalized)
    empty = [name for name in required if not seen.get(name)]
    if empty:
        raise SplitError(f"required splits are missing or empty: {', '.join(empty)}")
    names = list(seen)
    for position, first in enumerate(names):
        for second in names[position + 1:]:
            shared = len(seen[first] & seen[second])
            if shared:
                raise SplitError(f"{shared} users are in both {first!r} and {second!r}")
