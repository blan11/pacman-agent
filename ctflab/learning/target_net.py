"""Plain-Python inference for the target-selection networks (TS1; standard library, Python 3.8).

Two architectures read the same `CandidateSet` (`ctflab.learning.targets`) and give one score per candidate:

- `mlp` (baseline, §14.1): every candidate scored independently by one MLP over
  [candidate features, context, teammate]; candidates never see each other.
- `attention` (primary): context, teammate and candidate encoders; L blocks in which candidates attend to
  each other plus a context token and a teammate token (`induced = 0`), or, linear in the number of
  candidates, to `induced` learned summary tokens that first attend to all candidates (the induced set
  attention block of Set Transformer, Lee et al. 2019; `induced = m > 0`); a per-candidate score head.
  Post-norm residual blocks: H = LN(Q + MHA(Q, KV)); out = LN(H + FFN(H)). No positional input exists, so
  scores are permutation-equivariant; `targets.canonical` additionally fixes the summation order.

Shared weights between teammates: one network object serves both agents. Weights are named arrays (nested
tuples of floats) written by the exporter of the training-side PyTorch twin (`target_torch`) or created
here by `init_weights` (seeded, for untrained models in tests and benchmarks).
"""

from __future__ import annotations

import math
import random
from operator import mul
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from ctflab.learning import targets
from ctflab.learning.targets import CandidateSet

MODEL_FORMAT = 1
LN_EPS = 1e-5
Vector = List[float]
Matrix = Tuple[Tuple[float, ...], ...]


class TargetModelError(ValueError):
    pass


class Config(NamedTuple):
    kind: str  # "mlp" | "attention"
    width: int = 32  # attention: token width d; mlp: unused
    heads: int = 4
    layers: int = 2
    ffn: int = 64
    hidden: Tuple[int, ...] = (32,)  # score head (attention) or the whole MLP (mlp)
    induced: int = 0  # attention: 0 = full self-attention, m > 0 = m induced summary tokens

    schema_version: int = 1
    hold: int = 1
    events: bool = True

    @staticmethod
    def of(raw: Mapping[str, Any]) -> Config:
        values = dict(raw)
        unknown = set(values) - set(Config._fields)
        if unknown:
            raise TargetModelError(f"unknown configuration keys {sorted(unknown)}")
        values["hidden"] = tuple(int(h) for h in values.get("hidden", (32,)))
        if not values["hidden"]:
            raise TargetModelError("at least one hidden layer is required (the score layer has no ReLU)")
        config = Config(**values)
        targets.columns(config.schema_version)
        if config.hold < 1:
            raise TargetModelError("hold must be positive")
        if config.kind not in ("mlp", "attention"):
            raise TargetModelError(f"unknown architecture {config.kind!r}")
        if config.kind == "attention" and config.width % config.heads:
            raise TargetModelError("the width must be a multiple of the number of heads")
        return config

    def as_dict(self) -> Dict[str, Any]:
        out = self._asdict()
        out["hidden"] = list(self.hidden)
        if self.hold == 1:
            out.pop("hold")
        if self.events:
            out.pop("events")
        if self.schema_version == 1:
            out.pop("schema_version")
        return out


SIZES = (len(targets.CANDIDATE), len(targets.CONTEXT), len(targets.TEAMMATE))


def shapes(config: Config) -> Dict[str, Tuple[int, ...]]:
    """Name -> shape of every weight array (linear: (out, in) weights and (out,) biases)."""
    k, c, t = (len(x) for x in targets.columns(config.schema_version))
    out: Dict[str, Tuple[int, ...]] = {}

    def linear(name: str, n_in: int, n_out: int, bias: bool = True) -> None:
        out[name + ".w"] = (n_out, n_in)
        if bias:
            out[name + ".b"] = (n_out,)

    def mlp(prefix: str, n_in: int, hidden: Sequence[int], n_out: int) -> None:
        sizes = [n_in, *hidden, n_out]
        for i in range(len(sizes) - 1):
            linear(f"{prefix}.{i}", sizes[i], sizes[i + 1])

    if config.kind == "mlp":
        mlp("mlp", k + c + t, config.hidden, 1)
        return out
    d = config.width
    mlp("ctx", c, (d,), d)
    mlp("mate", t, (d,), d)
    mlp("cand", k, (d,), d)
    linear("inject", d, d, bias=False)

    def mab(prefix: str) -> None:
        for part in ("q", "k", "v", "o"):
            linear(f"{prefix}.{part}", d, d)
        out[prefix + ".ln1.g"], out[prefix + ".ln1.b"] = (d,), (d,)
        linear(prefix + ".f1", d, config.ffn)
        linear(prefix + ".f2", config.ffn, d)
        out[prefix + ".ln2.g"], out[prefix + ".ln2.b"] = (d,), (d,)

    for layer in range(config.layers):
        if config.induced:
            out[f"b{layer}.ind"] = (config.induced, d)
            mab(f"b{layer}.a")  # summaries attend to the candidates
            mab(f"b{layer}.s")  # candidates attend to the summaries
        else:
            mab(f"b{layer}")
    mlp("head", d, config.hidden, 1)
    return out


def parameter_count(config: Config) -> int:
    return sum(math.prod(s) for s in shapes(config).values())


def init_weights(config: Config, seed: int) -> Dict[str, Any]:
    """Seeded Xavier-uniform weights, zero biases, unit layer norms (an untrained model)."""
    rng = random.Random(seed)
    weights: Dict[str, Any] = {}
    for name, shape in shapes(config).items():
        if name.endswith(".g"):
            weights[name] = tuple(1.0 for _ in range(shape[0]))
        elif len(shape) == 1:
            weights[name] = tuple(0.0 for _ in range(shape[0]))
        else:
            bound = math.sqrt(6.0 / (shape[0] + shape[1]))
            weights[name] = tuple(
                tuple(rng.uniform(-bound, bound) for _ in range(shape[1])) for _ in range(shape[0])
            )
    return weights


# --- primitives -----------------------------------------------------------------------------------


def _linear(w: Matrix, b: Optional[Sequence[float]], x: Sequence[float]) -> Vector:
    if b is None:
        return [sum(map(mul, row, x)) for row in w]
    return [sum(map(mul, row, x)) + bias for row, bias in zip(w, b)]


def _relu(x: Vector) -> Vector:
    return [v if v > 0.0 else 0.0 for v in x]


def _layer_norm(x: Sequence[float], g: Sequence[float], b: Sequence[float]) -> Vector:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + LN_EPS)
    return [(v - mean) * inv * gi + bi for v, gi, bi in zip(x, g, b)]


class _Mab:
    """Multi-head attention block H = LN(Q + MHA(Q, KV)); out = LN(H + FFN(H))."""

    def __init__(self, w: Mapping[str, Any], prefix: str, heads: int) -> None:
        def get(name: str) -> Any:
            return w[f"{prefix}.{name}"]

        self.q, self.qb, self.k, self.kb = get("q.w"), get("q.b"), get("k.w"), get("k.b")
        self.v, self.vb, self.o, self.ob = get("v.w"), get("v.b"), get("o.w"), get("o.b")
        self.g1, self.b1, self.g2, self.b2 = get("ln1.g"), get("ln1.b"), get("ln2.g"), get("ln2.b")
        self.f1, self.f1b, self.f2, self.f2b = get("f1.w"), get("f1.b"), get("f2.w"), get("f2.b")
        self.heads = heads
        self.dh = len(self.qb) // heads
        self.scale = 1.0 / math.sqrt(self.dh)
        # fused key/value projection: one pass over each key token gives both
        self.kv = tuple(self.k) + tuple(self.v)
        self.kvb = tuple(self.kb) + tuple(self.vb)
        self.width = len(self.kb)

    def __call__(self, queries: Sequence[Vector], kv: Sequence[Vector]) -> List[Vector]:
        dh, heads = self.dh, self.heads
        d = self.width
        projected = [_linear(self.kv, self.kvb, x) for x in kv]
        keys = [p[:d] for p in projected]
        values = [p[d:] for p in projected]
        # per head: key slices (one tuple per key) and value columns (one tuple per output component), so
        # the inner products run as C-level sum(map(mul, ...)) instead of Python loops
        head_keys = [[k[h * dh : h * dh + dh] for k in keys] for h in range(heads)]
        head_cols = [list(zip(*(v[h * dh : h * dh + dh] for v in values))) for h in range(heads)]
        scale = self.scale
        exp = math.exp
        out: List[Vector] = []
        for query in queries:
            q = [v * scale for v in _linear(self.q, self.qb, query)]
            mixed: Vector = []
            for h in range(heads):
                qh = q[h * dh : h * dh + dh]
                logits = [sum(map(mul, qh, k)) for k in head_keys[h]]
                top = max(logits)
                exps = [exp(v - top) for v in logits]
                inv = 1.0 / sum(exps)
                probs = [e * inv for e in exps]
                mixed.extend(sum(map(mul, probs, col)) for col in head_cols[h])
            attended = _linear(self.o, self.ob, mixed)
            hidden = _layer_norm([a + b for a, b in zip(query, attended)], self.g1, self.b1)
            ffn = _linear(self.f2, self.f2b, _relu(_linear(self.f1, self.f1b, hidden)))
            out.append(_layer_norm([a + b for a, b in zip(hidden, ffn)], self.g2, self.b2))
        return out


def _mlp(w: Mapping[str, Any], prefix: str, depth: int, x: Sequence[float]) -> Vector:
    current: Vector = list(x)
    for i in range(depth):
        current = _linear(w[f"{prefix}.{i}.w"], w[f"{prefix}.{i}.b"], current)
        if i < depth - 1:
            current = _relu(current)
    return current


# --- networks -------------------------------------------------------------------------------------


class TargetNet:
    """A loaded network: `scores(cset)` is one float per candidate, in the set's order."""

    def __init__(self, name: str, config: Config, weights: Mapping[str, Any]) -> None:
        expected = shapes(config)
        for key, shape in expected.items():
            if key not in weights:
                raise TargetModelError(f"{name}: weight {key!r} is missing")
            if _shape(weights[key]) != shape:
                raise TargetModelError(
                    f"{name}: weight {key!r} has shape {_shape(weights[key])}, not {shape}"
                )
        extra = set(weights) - set(expected)
        if extra:
            raise TargetModelError(f"{name}: unknown weights {sorted(extra)}")
        self.name = name
        self.config = config
        self.weights = dict(weights)
        self.parameters = parameter_count(config)
        self._blocks: List[Tuple[Any, _Mab, Optional[_Mab]]] = []
        if config.kind == "attention":
            if config.induced:
                self._blocks = [
                    (
                        weights[f"b{i}.ind"],
                        _Mab(weights, f"b{i}.a", config.heads),
                        _Mab(weights, f"b{i}.s", config.heads),
                    )
                    for i in range(config.layers)
                ]
            else:
                self._blocks = [
                    (None, _Mab(weights, f"b{i}", config.heads), None) for i in range(config.layers)
                ]
        else:
            k = len(targets.columns(config.schema_version)[0])
            first = weights["mlp.0.w"]
            self._cand_w = tuple(row[:k] for row in first)
            self._rest_w = tuple(row[k:] for row in first)

    def scores(self, cset: CandidateSet) -> List[float]:
        if not cset.candidates:
            return []
        if self.config.kind == "mlp":
            return self._mlp_scores(cset)
        return self._attention_scores(cset)

    def _mlp_scores(self, cset: CandidateSet) -> List[float]:
        w = self.weights
        depth = len(self.config.hidden) + 1
        shared = _linear(self._rest_w, w["mlp.0.b"], (*cset.context, *cset.teammate))
        out: List[float] = []
        for cand in cset.candidates:
            current = _relu([a + b for a, b in zip(_linear(self._cand_w, None, cand.features), shared)])
            for i in range(1, depth):
                current = _linear(w[f"mlp.{i}.w"], w[f"mlp.{i}.b"], current)
                if i < depth - 1:
                    current = _relu(current)
            out.append(current[0])
        return out

    def _attention_scores(self, cset: CandidateSet) -> List[float]:
        w = self.weights
        ctx = _mlp(w, "ctx", 2, cset.context)
        mate = _mlp(w, "mate", 2, cset.teammate)
        inject = _linear(w["inject.w"], None, ctx)
        tokens = [[a + b for a, b in zip(_mlp(w, "cand", 2, c.features), inject)] for c in cset.candidates]
        extra = [ctx, mate]
        for inducing, first, second in self._blocks:
            if inducing is None:
                tokens = first(tokens, tokens + extra)
            else:
                assert second is not None
                summary = first([list(r) for r in inducing], tokens + extra)
                tokens = second(tokens, summary + extra)
        depth = len(self.config.hidden) + 1
        return [_mlp(w, "head", depth, t)[0] for t in tokens]

    def choose(self, cset: CandidateSet) -> Tuple[Optional[int], List[float]]:
        """(index of the chosen candidate in `cset`, scores); the set should be canonical."""
        scores = self.scores(cset)
        return targets.select(scores, cset.mask, cset.keys()), scores


def _shape(value: Any) -> Tuple[int, ...]:
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], (tuple, list)):
        widths = {len(row) for row in value}
        if len(widths) != 1:
            raise TargetModelError("ragged weight rows")
        return (len(value), widths.pop())
    return (len(value),)


def net_from(module: Any) -> TargetNet:
    """Build a network from an exported model module, refusing another schema version."""
    if getattr(module, "FORMAT", None) != MODEL_FORMAT or getattr(
        module, "SCHEMA", None
    ) != "targets-v" + str(Config.of(module.CONFIG).schema_version):
        raise TargetModelError(f"{getattr(module, '__name__', module)}: not a target-selection model")
    if targets.schema_digest(Config.of(module.CONFIG).schema_version) != module.SCHEMA_DIGEST:
        raise TargetModelError(
            f"{module.NAME} was trained with another version of schema {targets.SCHEMA_NAME}"
        )
    weights = module.WEIGHTS
    for value in weights.values():
        rows = value if value and isinstance(value[0], tuple) else (value,)
        if not all(math.isfinite(v) for row in rows for v in row):
            raise TargetModelError(f"{module.NAME}: weights that are not finite numbers")
    return TargetNet(str(module.NAME), Config.of(module.CONFIG), weights)


def untrained(config: Config, seed: int = 0, name: str = "") -> TargetNet:
    return TargetNet(name or f"untrained_{config.kind}_{seed}", config, init_weights(config, seed))


# Configurations (TS1, B-121). Full self-attention is quadratic in the number of candidates (up to about
# 213 on jumboCapture, all food safe): it misses the p99 <= 60 ms design limit beyond about 110 candidates
# even at width 16, so the deployable primary model uses induced set attention (linear in candidates,
# no candidate truncation). The full models stay available for research and offline teachers.
ATTENTION = Config("attention", width=16, heads=2, layers=1, ffn=32, hidden=(16,), induced=8)
ATTENTION_FULL = Config("attention", width=32, heads=4, layers=2, ffn=64, hidden=(32,), induced=0)
ATTENTION_FULL_SMALL = Config("attention", width=16, heads=2, layers=1, ffn=32, hidden=(16,), induced=0)
MLP = Config("mlp", hidden=(64, 64))
MLP_SMALL = Config("mlp", hidden=(32, 32))
CONFIGS: Dict[str, Config] = {
    "attention": ATTENTION,
    "attention_full": ATTENTION_FULL,
    "attention_full_small": ATTENTION_FULL_SMALL,
    "mlp": MLP,
    "mlp_small": MLP_SMALL,
}
