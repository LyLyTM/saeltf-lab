"""Toy model of executable SAE-feature annotations vs natural-language
descriptions (arXiv:2612.29416, "Executable annotations of SAE features").

An SAE feature fires rarely (prevalence ~1e-4).  In this toy the feature is a
known Boolean *concept* over (offset, token) literals of a token context:
a conjunction / disjunction / threshold of literals, possibly non-monotone
(negations, XOR) or polysemantic (OR of two concepts).  Background tokens are
drawn i.i.d. from a Zipf vocabulary; when the concept is present (controlled
prevalence) each of its literals is realised with probability q, so literals
are evidence rather than a definition -- the Bayes-optimal detector is then
exactly an LTF with log-likelihood-ratio weights.  Optional label noise
models an imperfect feature.

Detectors compared, all scored per token on held-out text at *natural*
prevalence and, separately, with balanced accuracy:

* ``oracle`` -- the true rule (ceiling).
* ``description`` -- an LLM-style description modelled as a *broadened* rule:
  literals dropped or tokens generalised to a category.  It reads well and
  scores high balanced accuracy, but names a concept far more prevalent than
  the feature, so its natural-prevalence F1 collapses.
* ``ltf`` -- a monotone linear threshold function over (offset, token)
  literals, learned from labelled contexts by projected logistic SGD
  (weights clipped to >= 0), the paper's executable annotation.
* ``ltf_free`` -- the same without the monotonicity constraint.
* ``single`` -- the best single literal, chosen on training data.

The questions: how F1 scales with prevalence for each detector, how many
positive examples the LTF needs, what monotonicity costs when the concept is
not monotone, what label noise / superposition / a too-narrow context window
do to the ceiling, and how threshold choice on balanced data transfers to
natural prevalence.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------- vocabulary

@dataclass
class Vocab:
    """Zipf token frequencies over ``size`` tokens (token 0 most frequent)."""

    size: int = 512
    zipf: float = 1.0
    _cum: list = field(default=None, repr=False)
    _freq: list = field(default=None, repr=False)

    def __post_init__(self):
        w = [1.0 / (i + 1) ** self.zipf for i in range(self.size)]
        tot = sum(w)
        self._freq = [x / tot for x in w]
        cum, s = [], 0.0
        for f in self._freq:
            s += f
            cum.append(s)
        cum[-1] = 1.0
        self._cum = cum

    def freq(self, tok: int) -> float:
        return self._freq[tok]

    def boosted(self, tokens, factor: float) -> "Vocab":
        """Copy with the given tokens' frequencies multiplied (topic-
        correlated background / distribution shift), renormalised."""
        v = Vocab.__new__(Vocab)
        v.size, v.zipf = self.size, self.zipf
        w = list(self._freq)
        for t in tokens:
            w[t] *= factor
        tot = sum(w)
        v._freq = [x / tot for x in w]
        cum, s = [], 0.0
        for f in v._freq:
            s += f
            cum.append(s)
        cum[-1] = 1.0
        v._cum = cum
        return v

    def sample(self, rng: random.Random) -> int:
        x = rng.random()
        lo, hi = 0, self.size - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._cum[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def sample_many(self, rng: random.Random, n: int) -> list:
        return rng.choices(range(self.size), cum_weights=self._cum, k=n)


# ------------------------------------------------------------------- concept

# A literal is (offset, token, polarity): polarity +1 means "token present at
# offset", -1 means "token absent at offset".  Offsets are relative to the
# scored position; a context is a tuple of tokens for offsets -W..W.
Literal = tuple  # (offset:int, token:int, polarity:int)


@dataclass
class Concept:
    """Boolean concept over literals.

    kind: 'and' | 'or' | 'threshold' (at least ``k`` literals true) |
          'xor' (exactly one of two groups...) -- xor uses two literal
          groups: fires iff exactly one group (a conjunction) holds.
    ``groups`` is used for polysemantic concepts: OR of conjunctions.
    """

    literals: list
    kind: str = "and"
    k: int = 1
    groups: list = None  # list[list[Literal]] -> OR of ANDs (overrides kind)
    category: int = 1    # >1: positive literal matches any token in the
                         # category block of this size containing its token

    def holds(self, ctx: tuple, width: int) -> bool:
        if self.groups is not None:
            return any(all(self._lit(l, ctx, width) for l in g)
                       for g in self.groups)
        vals = [self._lit(l, ctx, width) for l in self.literals]
        if self.kind == "and":
            return all(vals)
        if self.kind == "or":
            return any(vals)
        if self.kind == "threshold":
            return sum(vals) >= self.k
        if self.kind == "xor":
            return sum(vals) == 1
        raise ValueError(self.kind)

    def _lit(self, lit, ctx, width):
        off, tok, pol = lit
        seen = ctx[off + width]
        if pol > 0 and self.category > 1:
            present = seen // self.category == tok // self.category
        else:
            present = seen == tok
        return present if pol > 0 else not present

    def positive_literals(self):
        if self.groups is not None:
            return [l for g in self.groups for l in g if l[2] > 0]
        return [l for l in self.literals if l[2] > 0]

    def background_prevalence(self, vocab: Vocab) -> float:
        """Exact prevalence under i.i.d. background (independent offsets;
        literals sharing an offset are handled by enumeration over the
        tokens named at that offset plus 'other')."""
        # Group literals by offset; enumerate assignments of named tokens.
        groups = self.groups if self.groups is not None else [self.literals]
        # Only exact for a single conjunction / threshold / or / xor over
        # literals; for OR-of-ANDs use inclusion via enumeration of the
        # union of named (offset, token) pairs when small.
        lits = [l for g in groups for l in g]
        offsets = sorted({l[0] for l in lits})
        # options per offset: each named token, plus OTHER
        per_offset = []
        for off in offsets:
            toks = sorted({l[1] for l in lits if l[0] == off})
            def mass(t):
                if self.category > 1:
                    base = (t // self.category) * self.category
                    return sum(vocab.freq(m) for m in
                               range(base, min(base + self.category,
                                               vocab.size)))
                return vocab.freq(t)
            opts = [(t, mass(t)) for t in toks]
            opts.append((-1, 1.0 - sum(mass(t) for t in toks)))
            per_offset.append((off, opts))
        total = 0.0

        def rec(i, prob, assign):
            nonlocal total
            if i == len(per_offset):
                # build a fake context: only named offsets matter
                width = max(abs(o) for o in offsets) if offsets else 0
                ctx = [-2] * (2 * width + 1)
                for off, tok in assign.items():
                    ctx[off + width] = tok
                if self.holds(tuple(ctx), width):
                    total += prob
                return
            off, opts = per_offset[i]
            for tok, p in opts:
                if p <= 0:
                    continue
                assign[off] = tok
                rec(i + 1, prob * p, assign)
                del assign[off]

        rec(0, 1.0, {})
        return total


def broaden(concept: Concept, keep: int = None, category: int = 1) -> Concept:
    """LLM-description model: keep only ``keep`` positive literals (the
    salient part of the concept) and/or generalise each token to its
    category of ``category`` consecutive tokens.  Category generalisation is
    expressed as an OR-of-ANDs over the category members."""
    lits = concept.positive_literals()
    if keep is not None:
        lits = lits[:keep]
    return Concept(literals=lits, kind="and", category=category)


# ---------------------------------------------------------------- generation

@dataclass
class Dataset:
    contexts: list   # list[tuple[int, ...]]
    labels: list     # list[int]
    width: int


def _plant(ctx: list, concept: Concept, width: int, rng: random.Random,
           q: float = 0.7):
    """Concept present: each of its literals is realised with probability
    ``q`` (otherwise the background token stays).  The label is concept
    presence, not the rule holding -- literals are evidence, as tokens are
    for a semantic SAE feature.  For OR-of-ANDs pick a random group; for
    threshold pick k literals; xor plants one side and suppresses the
    other."""
    if concept.groups is not None:
        lits = rng.choice(concept.groups)
    elif concept.kind == "or":
        lits = [rng.choice(concept.literals)]
    elif concept.kind == "threshold":
        lits = rng.sample(concept.literals, concept.k)
    elif concept.kind == "xor":
        lits = [rng.choice(concept.literals)]
        other = concept.literals[1] if lits[0] is concept.literals[0] \
            else concept.literals[0]
        off, tok, pol = other
        if pol > 0 and ctx[off + width] == tok:
            ctx[off + width] = tok + 1
    else:
        lits = concept.literals
    for off, tok, pol in lits:
        if rng.random() >= q:
            continue
        if pol > 0:
            ctx[off + width] = tok
        elif ctx[off + width] == tok:
            ctx[off + width] = tok + 1


def generate(vocab: Vocab, concept: Concept, width: int, n: int,
             prevalence: float, rng: random.Random,
             noise: float = 0.0, q: float = 0.7) -> Dataset:
    """Natural stream: concept present with prob. ``prevalence``; flip
    labels with prob. ``noise``."""
    span = 2 * width + 1
    flat = vocab.sample_many(rng, span * n)
    contexts, labels = [], []
    for i in range(n):
        ctx = flat[i * span:(i + 1) * span]
        y = 1 if rng.random() < prevalence else 0
        if y:
            _plant(ctx, concept, width, rng, q)
        if noise and rng.random() < noise:
            y = 1 - y
        contexts.append(tuple(ctx))
        labels.append(y)
    return Dataset(contexts, labels, width)


def generate_balanced(vocab: Vocab, concept: Concept, width: int,
                      n_pos: int, n_neg: int, rng: random.Random,
                      noise: float = 0.0, q: float = 0.7) -> Dataset:
    """Training/eval set with a controlled number of positives (concept
    planted) and negatives (pure background)."""
    span = 2 * width + 1
    flat = vocab.sample_many(rng, span * (n_pos + n_neg))
    contexts, labels = [], []
    for i in range(n_pos):
        ctx = flat[i * span:(i + 1) * span]
        _plant(ctx, concept, width, rng, q)
        y = 0 if (noise and rng.random() < noise) else 1
        contexts.append(tuple(ctx))
        labels.append(y)
    for i in range(n_pos, n_pos + n_neg):
        ctx = tuple(flat[i * span:(i + 1) * span])
        y = 1 if (noise and rng.random() < noise) else 0
        contexts.append(ctx)
        labels.append(y)
    order = list(range(len(contexts)))
    rng.shuffle(order)
    return Dataset([contexts[i] for i in order],
                   [labels[i] for i in order], width)


# ------------------------------------------------------------------- metrics

def confusion(pred: list, labels: list):
    tp = fp = fn = tn = 0
    for p, y in zip(pred, labels):
        if p and y:
            tp += 1
        elif p:
            fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def balanced_accuracy(tp, fp, fn, tn):
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return 0.5 * (tpr + tnr)


def f1_from_rates(recall: float, fpr: float, prevalence: float) -> float:
    """Exact natural-prevalence F1 of a detector with given recall/FPR."""
    tp = recall * prevalence
    fp = fpr * (1 - prevalence)
    fn = (1 - recall) * prevalence
    return prf(tp, fp, fn)[2]


def score_detector(pred_fn, data: Dataset) -> dict:
    pred = [1 if pred_fn(c) else 0 for c in data.contexts]
    tp, fp, fn, tn = confusion(pred, data.labels)
    prec, rec, f1 = prf(tp, fp, fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec,
                f1=f1, balanced_acc=balanced_accuracy(tp, fp, fn, tn),
                pred_prevalence=(tp + fp) / max(1, len(data.labels)),
                prevalence=sum(data.labels) / max(1, len(data.labels)))


# ------------------------------------------------------------------------ LTF

class LTF:
    """Linear threshold function over (offset, token) literals, learned by
    logistic SGD.  ``monotone=True`` projects weights to >= 0 after each
    update (the paper's constraint).  Only literals inside ``width`` are
    visible; a narrower width than the concept's reach caps the ceiling."""

    def __init__(self, vocab_size: int, width: int, monotone: bool = True):
        self.vocab_size = vocab_size
        self.width = width
        self.monotone = monotone
        self.w = [0.0] * ((2 * width + 1) * vocab_size)
        self.bias = 0.0
        self.threshold = 0.0

    def _lids(self, ctx: tuple, ctx_width: int):
        # literal ids for the offsets this LTF can see
        base = ctx_width - self.width
        V = self.vocab_size
        return [i * V + ctx[base + i] for i in range(2 * self.width + 1)]

    def score(self, ctx: tuple, ctx_width: int) -> float:
        s = self.bias
        w = self.w
        for lid in self._lids(ctx, ctx_width):
            s += w[lid]
        return s

    def predict(self, ctx: tuple, ctx_width: int) -> bool:
        return self.score(ctx, ctx_width) >= self.threshold

    def fit(self, data: Dataset, epochs: int = 6, lr: float = 0.5,
            l2: float = 1e-4, pos_weight: float = 1.0,
            rng: random.Random = None):
        rng = rng or random.Random(0)
        idx = list(range(len(data.contexts)))
        w = self.w
        for ep in range(epochs):
            rng.shuffle(idx)
            step = lr / (1.0 + ep)
            for i in idx:
                ctx, y = data.contexts[i], data.labels[i]
                lids = self._lids(ctx, data.width)
                s = self.bias + sum(w[l] for l in lids)
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s))))
                g = (p - y) * (pos_weight if y else 1.0)
                for l in lids:
                    w[l] -= step * (g + l2 * w[l])
                    if self.monotone and w[l] < 0.0:
                        w[l] = 0.0
                self.bias -= step * g
        return self

    def tune_threshold(self, data: Dataset, objective: str = "f1"):
        """Pick the threshold maximising F1 (natural) or balanced accuracy
        on ``data`` -- the choice the paper argues about."""
        scored = sorted(((self.score(c, data.width), y)
                         for c, y in zip(data.contexts, data.labels)),
                        reverse=True)
        P = sum(data.labels)
        N = len(data.labels) - P
        best_thr, best_val = float("inf"), -1.0
        tp = fp = 0
        i = 0
        while i < len(scored):
            thr = scored[i][0]
            while i < len(scored) and scored[i][0] == thr:
                if scored[i][1]:
                    tp += 1
                else:
                    fp += 1
                i += 1
            fn, tn = P - tp, N - fp
            if objective == "f1":
                val = prf(tp, fp, fn)[2]
            else:
                val = balanced_accuracy(tp, fp, fn, tn)
            if val > best_val:
                best_val, best_thr = val, thr
        self.threshold = best_thr
        return best_val

    def top_literals(self, k: int = 10):
        V = self.vocab_size
        order = sorted(range(len(self.w)), key=lambda l: -self.w[l])[:k]
        return [((l // V) - self.width, l % V, self.w[l]) for l in order
                if self.w[l] > 0]


def best_single_literal(train: Dataset, vocab_size: int):
    """Literal with the best training F1 (a one-word 'description')."""
    width = train.width
    pos = {}
    neg = {}
    P = sum(train.labels)
    for ctx, y in zip(train.contexts, train.labels):
        for i, tok in enumerate(ctx):
            key = (i - width, tok)
            if y:
                pos[key] = pos.get(key, 0) + 1
            else:
                neg[key] = neg.get(key, 0) + 1
    best, best_f1 = None, -1.0
    for key, tp in pos.items():
        fp = neg.get(key, 0)
        f1 = prf(tp, fp, P - tp)[2]
        if f1 > best_f1:
            best, best_f1 = key, f1
    off, tok = best
    return lambda ctx: ctx[off + width] == tok


def bayes_detector(vocab: Vocab, concept: Concept, width: int,
                   q: float = 0.7, prevalence: float = 1e-4):
    """Bayes-optimal detector under the generative model (single
    conjunction): log-likelihood-ratio score, threshold at the prior odds.
    Its functional form is exactly an LTF -- present literals add
    log(q/f), absent concept literals subtract log((1-f)/(1-q))."""
    lits = concept.literals
    thr = math.log((1 - prevalence) / prevalence)

    def fn(ctx):
        s = 0.0
        for off, tok, pol in lits:
            f = vocab.freq(tok)
            present = ctx[off + width] == tok
            if pol > 0:
                s += math.log(q / f) if present else math.log((1 - q) / (1 - f))
            else:
                s += math.log((1 - q) / (1 - f)) if present else math.log(q / f)
        return s >= thr

    return fn


# ------------------------------------------------------------- default setup

def default_concept() -> Concept:
    """Three-literal conjunction of fairly common tokens: 'token 10 two
    positions back AND token 25 here AND token 60 next'.  Each literal alone
    is ~50-130x more prevalent than a 1e-4 feature, as in the paper."""
    return Concept(literals=[(-2, 10, 1), (0, 25, 1), (1, 60, 1)],
                   kind="and")
