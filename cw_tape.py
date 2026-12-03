"""Align replay inputs by fixture ply and verify the live features."""
import json
from pathlib import Path

from ctflab.learning import targets as T

ply = 1
tape = {}
maximum_difference = 0.0
layout = None
observations = []


def load():
    tape.update(json.loads(Path("torch-scores.json").read_bytes()))
    if not tape:
        raise ValueError("empty torch tape")


def difference(live, expected):
    if isinstance(live, (tuple, list)) and isinstance(expected, (tuple, list)):
        if len(live) != len(expected):
            raise ValueError("replay feature shape differs")
        return max((difference(left, right) for left, right in zip(live, expected)), default=0.0)
    if type(live) is float and type(expected) is float:
        return abs(live - expected)
    if type(live) is not type(expected) or live != expected:
        raise ValueError("discrete replay input differs")
    return 0.0


def verify(at_ply, inputs):
    global maximum_difference
    expected, scores, key = tape[str(at_ply)]
    delta = difference(inputs, expected)
    if delta > 1e-8:
        raise ValueError(f"recorded replay feature differs by {delta:.9g} at ply {at_ply}")
    maximum_difference = max(maximum_difference, delta)
    return scores, key


def scores(inputs):
    values, key = verify(ply, inputs)
    with Path("torch-used.txt").open("a") as stream:
        stream.write(key + "\n")
    return values


def recorded_set(_policy, _situation, _generated):
    """Feed both runtimes the actual candidate inputs captured in the fixture."""
    source = tape[str(ply)][0]

    def key(raw):
        return T.Key(raw[0], tuple(raw[1]), raw[2])

    ctx, mate, candidates, mask, masked = source
    return T.CandidateSet(tuple(ctx), tuple(mate),
                          tuple(T.Candidate(key(candidate), tuple(features)) for candidate, features in candidates),
                          tuple(mask), tuple((key(candidate), reason) for candidate, reason in masked))
