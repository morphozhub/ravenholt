"""Last steps for a module that the other line of work has finished: a look back at its late versions, then short passes."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from . import chooser, compare, picker
from .pipeline import (_flagged, APIConnectionError, CallFailed, ExchangePending, FRONT_JUDGE, Pipeline, RenderRejected, RenderUnavailable,
                       WitnessError, judge_shots)
from .versions import ABOVE_PLANS

PASSES = ABOVE_PLANS["lpkcf"]
BACK_LEAST, CLOSE_CALL, MOST_BACK, BACK_ROOM = 0.10, 1e-3, 6, 24
_FIT, _END = "\nfunction __bake404(", "export default"


def split(source: str) -> tuple[str, str]:
    at = source.find(_FIT) if _FIT in source else source.rfind(_END)
    return source[:at], source[at:]


def earlier(source: str, late: Sequence[tuple[str, str]]) -> list[str]:
    """The late versions of the chain in the pose of the finished module, newest first, each once."""
    body, end = split(source)
    found: list[str] = []
    for parent, child in reversed(late):
        for version in (child, parent):
            own = split(version)[0].rstrip("\n") + "\n\n"
            if own != body and own + end not in found:
                found.append(own + end)
    return found[:MOST_BACK]


def closer_one(numbers: Sequence[tuple[float, ...] | None]) -> tuple[int, bool]:
    """Index of the version that no view rates below the finished module (index 0) and that leads by more than BACK_LEAST on average;
    the flag tells that a decision was too close for single precision."""
    first = numbers[0]
    if first is None:
        return 0, False
    gaps = {k: [b - a for a, b in zip(first, one, strict=True)] for k, one in enumerate(numbers) if k and one is not None}
    means = {k: sum(gap) / 4 for k, gap in gaps.items()}
    unsure = any(abs(min(gap)) < CLOSE_CALL or abs(means[k] - BACK_LEAST) < CLOSE_CALL for k, gap in gaps.items())
    good = sorted((k for k, gap in gaps.items() if min(gap) >= 0 and means[k] > BACK_LEAST), key=lambda k: -means[k])
    if len(good) > 1 and means[good[0]] - means[good[1]] < CLOSE_CALL:
        unsure = True
        if means[good[0]] == means[good[1]]:
            return 0, unsure
    return (good[0] if good else 0), unsure


def looked_back(line: Pipeline, source: str, late: Sequence[tuple[str, str]]) -> str:
    versions = [source]
    fronts = [line.renderer.render(source, FRONT_JUDGE)]
    for version in earlier(source, late):
        if line.renderer.over(BACK_ROOM) or _flagged(version) or not line.runs_fast(version):
            continue
        try:
            fronts.append(line.renderer.render(version, FRONT_JUDGE))
        except RenderRejected:
            continue
        versions.append(version)
    if len(versions) < 2:
        return source
    views = [[picker.view_cells(shot) for shot in judge_shots(front)] for front in fronts]
    net, photo = picker.loaded()[0], picker.photo_cells(line.image)

    def picked(kind: type) -> tuple[int, bool]:
        reader = picker.Picker(net, photo, kind)
        return closer_one([reader.each(one) for one in views])

    with compare.AT_ONCE:
        best, unsure = picked(np.float32)
        if unsure:
            best, _ = picked(np.float64)
    return versions[best]


def finish(before: Any, source: str | None, image: bytes, seed: int, calls: Any, renderer: Any, library: str) -> str | None:
    """Goes on from the finished module with the credits, calls and previews that `before` has left."""
    if before is None or not source:
        return source
    best = source
    try:
        line = Pipeline(image, seed, calls, renderer)
        line.plan, line.library = PASSES, library
        line.closeup, line.instructions, line.square, line.background = before.closeup, before.instructions, before.square, before.background
        line.budget.calls, line.budget.credits = before.budget.calls, before.budget.credits
        line.renderer.cap, line.renderer.rendered = before.renderer.cap, set(before.renderer.rendered)
        if line.unwrapped(source) is None:
            return source
        best = looked_back(line, source, before.late_versions)
        front = line.shown(best)
        if front is None:
            return best
        versions = [(best, front), *line.fan(best, len(PASSES.fan))]
        shots = lru_cache(maxsize=32)(judge_shots)
        with compare.AT_ONCE:
            best = chooser.better(versions, lambda kind, one, other, least: line.rated_above(kind, shots(one), shots(other), least),
                                  lambda sheet: line.with_rater(lambda rater: rater.glance(shots(sheet))), line.runs_fast)[0]
        return best
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable, compare.RaterFailed):
        raise
    except Exception:
        return best
