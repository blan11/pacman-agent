"""Plain-Python inference for small fully connected networks (standard library, Python 3.8).

A `Network` is a list of layers `(weights, biases)`; every layer but the last is followed by ReLU. The
weights come from an exported model module (`ctflab.learning.models.<name>`, written by the exporter of
the training side): plain tuples of floats, no pickle, nothing executed but literals.

Cost: one multiply-add per weight, about 22 ns each on the reference machine (docs/benchmarks.md).
"""

from __future__ import annotations

from operator import mul
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.learning.schema import ASSIGNMENTS, Mask, Schema, get_schema

Layer = Tuple[Tuple[Tuple[float, ...], ...], Tuple[float, ...]]  # (rows of weights, biases)
MODEL_FORMAT = 1


class ModelError(ValueError):
    pass


class Network(NamedTuple):
    layers: Tuple[Layer, ...]

    @property
    def inputs(self) -> int:
        return len(self.layers[0][0][0])

    @property
    def outputs(self) -> int:
        return len(self.layers[-1][1])

    @property
    def parameters(self) -> int:
        return sum(len(rows) * len(rows[0]) + len(biases) for rows, biases in self.layers)

    def forward(self, values: Sequence[float]) -> List[float]:
        """The output scores (logits) for one input vector."""
        if len(values) != self.inputs:
            raise ModelError(f"the network reads {self.inputs} inputs, got {len(values)}")
        last = len(self.layers) - 1
        current: Sequence[float] = values
        for number, (rows, biases) in enumerate(self.layers):
            out = [sum(map(mul, row, current)) + bias for row, bias in zip(rows, biases)]
            current = out if number == last else [v if v > 0.0 else 0.0 for v in out]
        return list(current)


def masked_argmax(scores: Sequence[float], mask: Sequence[bool]) -> Optional[int]:
    """The legal choice with the highest score (the first of equals); None when nothing is legal."""
    if len(scores) != len(mask):
        raise ModelError(f"{len(scores)} scores for a mask of {len(mask)}")
    best: Optional[int] = None
    for index, (score, legal) in enumerate(zip(scores, mask)):
        if legal and score == score and (best is None or score > scores[best]):  # NaN is never chosen
            best = index
    return best


def check_network(layers: Sequence[Any]) -> Network:
    """Validate the shapes of raw layers and return them as a `Network`."""
    if not layers:
        raise ModelError("a network needs at least one layer")
    checked: List[Layer] = []
    width: Optional[int] = None
    for number, layer in enumerate(layers):
        rows, biases = layer
        if not rows or len(rows) != len(biases):
            raise ModelError(f"layer {number}: {len(rows)} rows of weights for {len(biases)} biases")
        if any(len(row) != len(rows[0]) for row in rows) or (width is not None and len(rows[0]) != width):
            raise ModelError(f"layer {number}: the rows do not fit the layer before")
        width = len(rows)
        checked.append((tuple(tuple(float(v) for v in row) for row in rows), tuple(float(b) for b in biases)))
    return Network(tuple(checked))


class Strategist(NamedTuple):
    """An exported strategist: the network, the schema it reads and the assignments it may choose."""

    name: str
    schema: Schema
    network: Network
    mask: Mask
    # when the model is asked, as it was trained: commit, limit, events, urgent
    # (`ctflab.agents.skills.learned.Decision`); the default is every move
    decision: Tuple[int, int, bool, bool] = (1, 1, False, True)

    def scores(self, source: Sequence[float]) -> List[float]:
        return self.network.forward(self.schema.normalise(source))

    def choose(self, source: Sequence[float], mask: Optional[Sequence[bool]] = None) -> Optional[int]:
        """The assignment for the source features; `mask` narrows the model's own mask further."""
        legal = self.mask if mask is None else tuple(a and b for a, b in zip(self.mask, mask))
        return masked_argmax(self.scores(source), legal)


def strategist_from(module: Any) -> Strategist:
    """Build a strategist from an exported model module, checking it against the current schema."""
    if getattr(module, "FORMAT", None) != MODEL_FORMAT:
        raise ModelError(f"{module.__name__}: unknown model format")
    schema = get_schema(module.SCHEMA)
    if schema.digest() != module.SCHEMA_DIGEST:
        raise ModelError(f"{module.__name__} was trained with another version of schema {schema.name!r}")
    network = check_network(module.LAYERS)
    mask = tuple(bool(v) for v in module.MASK)
    if network.inputs != schema.size or network.outputs != len(ASSIGNMENTS) or len(mask) != len(ASSIGNMENTS):
        raise ModelError(f"{module.__name__}: the network does not fit the schema or the assignments")
    if not any(mask):
        raise ModelError(f"{module.__name__}: the mask allows no assignment")
    structure = tuple(getattr(module, "INFO", {}).get("decision", (1, 1, False, True)))
    if len(structure) != 4:
        raise ModelError(f"{module.__name__}: the decision structure must have four entries")
    commit, limit, events, urgent = structure
    return Strategist(
        str(module.NAME), schema, network, mask, (int(commit), int(limit), bool(events), bool(urgent))
    )


def load_strategist(name: str) -> Strategist:
    """The exported model registered under `name` in `ctflab.learning.models`."""
    from ctflab.learning import models  # here: the weights are only loaded by a team that uses them

    module = models.MODELS.get(name)
    if module is None:
        raise ModelError(f"no exported model named {name!r}; available: {sorted(models.MODELS)}")
    return strategist_from(module)
