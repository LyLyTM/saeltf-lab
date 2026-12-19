"""Benchmarks for saeltf-lab: executable LTF annotations vs broadened
'natural-language description' detectors at natural prevalence.

Run: python3 benchmarks/bench_saeltf.py
Rates (recall/FPR) are estimated on large balanced held-out sets and turned
into exact natural-prevalence F1 with f1_from_rates, except table 1 which
also checks an empirical natural stream.  All seeds fixed.
"""

import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from saeltf_lab.core import (Vocab, Concept, LTF, broaden, default_concept,
                             generate, generate_balanced, score_detector,
                             f1_from_rates, best_single_literal, bayes_detector)

W = 4
P = 1e-4  # natural prevalence, as in the paper


_EVAL_CACHE = {}


def rates(pred_fn, vocab, concept, width=W, n=4000, seed=99, noise=0.0):
    # many negatives: FPR must be resolved well below prevalence 1e-4;
    # eval set cached per (vocab, concept, width, noise)
    key = (hash(tuple(vocab._freq)),
           repr((concept.literals, concept.groups, concept.kind,
                 concept.k, concept.category)), width, noise)
    if key not in _EVAL_CACHE:
        rng = random.Random(seed)
        _EVAL_CACHE[key] = generate_balanced(vocab, concept, width, n,
                                             100000, rng, noise=noise)
    data = _EVAL_CACHE[key]
    s = score_detector(pred_fn, data)
    fpr = s["fp"] / max(1, s["fp"] + s["tn"])
    return s["recall"], fpr, s["balanced_acc"]


def f1_at(pred_fn, vocab, concept, p=P, **kw):
    rec, fpr, ba = rates(pred_fn, vocab, concept, **kw)
    return f1_from_rates(rec, fpr, p), rec, fpr, ba


def tune_natural(ltf, vocab, concept, width=W, seed=123, noise=0.0):
    """Threshold maximising F1 at natural prevalence P, estimated from a
    balanced validation set via recall/FPR (not balanced F1)."""
    rng = random.Random(seed)
    val = generate_balanced(vocab, concept, width, 4000, 50000, rng,
                            noise=noise)
    scored = sorted(((ltf.score(c, width), y)
                     for c, y in zip(val.contexts, val.labels)),
                    reverse=True)
    best_thr, best = float("inf"), -1.0
    tp = fp = 0
    Ptot = sum(val.labels)
    Ntot = len(val.labels) - Ptot
    i = 0
    while i < len(scored):
        thr = scored[i][0]
        while i < len(scored) and scored[i][0] == thr:
            if scored[i][1]:
                tp += 1
            else:
                fp += 1
            i += 1
        val_f1 = f1_from_rates(tp / Ptot, fp / Ntot, P)
        if val_f1 > best:
            best, best_thr = val_f1, thr
    ltf.threshold = best_thr
    return ltf


def train_ltf(vocab, concept, n_pos=2000, n_neg=20000, width=W, seed=7,
              monotone=True, noise=0.0, pos_weight=1.0, l2=1e-4, epochs=6):
    rng = random.Random(seed)
    train = generate_balanced(vocab, concept, width, n_pos, n_neg, rng,
                              noise=noise)
    ltf = LTF(vocab.size, width, monotone=monotone).fit(
        train, epochs=epochs, l2=l2, pos_weight=pos_weight, rng=rng)
    return tune_natural(ltf, vocab, concept, width, noise=noise)


def main():
    v = Vocab()
    c = default_concept()
    rng = random.Random(1)

    print("== 1. Prevalence sweep: balanced accuracy hides the collapse ==")
    ltf = train_ltf(v, c)
    dets = [("ltf", lambda x: ltf.predict(x, W)),
            ("desc keep1", lambda x: broaden(c, keep=1).holds(x, W)),
            ("desc keep2", lambda x: broaden(c, keep=2).holds(x, W)),
            ("desc cat16", lambda x: broaden(c, category=16).holds(x, W))]
    print(f"{'detector':12s} {'bal.acc':>8s} " +
          " ".join(f"F1@{p:g}" for p in (1e-2, 1e-3, 1e-4, 1e-5)))
    # bayes oracle re-thresholded at each prevalence (true ceiling per p)
    row = []
    for p in (1e-2, 1e-3, 1e-4, 1e-5):
        rec, fpr, ba = rates(bayes_detector(v, c, W, prevalence=p), v, c)
        row.append(f1_from_rates(rec, fpr, p))
    print(f"{'bayes-oracle':12s} {'-':>8s} " +
          " ".join(f"{x:7.4f}" for x in row))
    for name, fn in dets:
        rec, fpr, ba = rates(fn, v, c)
        print(f"{name:12s} {ba:8.4f} " +
              " ".join(f"{f1_from_rates(rec, fpr, p):7.4f}"
                       for p in (1e-2, 1e-3, 1e-4, 1e-5)))
    stream = generate(v, c, W, 300000, P, rng)
    s = score_detector(dets[1][1], stream)
    print(f"empirical natural stream desc keep1: F1={s['f1']:.4f} "
          f"pred/feature prevalence={s['pred_prevalence']/s['prevalence']:.0f}x")

    print("\n== 2. Description breadth (keep k literals / category size) ==")
    print(f"{'description':14s} {'bal.acc':>8s} {'prev.ratio':>10s} {'F1@1e-4':>8s}")
    for keep in (1, 2, 3):
        d = broaden(c, keep=keep)
        f1, rec, fpr, ba = f1_at(lambda x, d=d: d.holds(x, W), v, c)
        print(f"keep{keep:<10d} {ba:8.4f} "
              f"{d.background_prevalence(v)/P:10.1f} {f1:8.4f}")
    for cat in (2, 4, 8, 16, 32):
        d = broaden(c, category=cat)
        f1, rec, fpr, ba = f1_at(lambda x, d=d: d.holds(x, W), v, c)
        print(f"cat{cat:<11d} {ba:8.4f} "
              f"{d.background_prevalence(v)/P:10.1f} {f1:8.4f}")

    print("\n== 3. LTF sample complexity (positives / negatives) ==")
    for n_pos in (5, 10, 25, 50, 100, 250, 500, 1000, 2000):
        m = train_ltf(v, c, n_pos=n_pos, n_neg=20000)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, c)
        print(f"n_pos={n_pos:5d} n_neg=20000  F1@1e-4={f1:.4f} "
              f"recall={rec:.3f} fpr={fpr:.2e}")
    for n_neg in (100, 500, 2000, 10000, 50000):
        m = train_ltf(v, c, n_pos=250, n_neg=n_neg)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, c)
        print(f"n_pos=  250 n_neg={n_neg:5d}  F1@1e-4={f1:.4f} "
              f"recall={rec:.3f} fpr={fpr:.2e}")

    print("\n== 4. Threshold objective: balanced vs natural F1 ==")
    rng4 = random.Random(7)
    train = generate_balanced(v, c, W, 250, 20000, rng4)
    m = LTF(v.size, W).fit(train, rng=rng4)
    val = generate_balanced(v, c, W, 4000, 4000, rng4)
    for obj in ("balanced-acc", "balanced-f1"):
        m.tune_threshold(val, objective="balanced" if obj == "balanced-acc"
                         else "f1")
        f1, rec, fpr, ba = f1_at(lambda x: m.predict(x, W), v, c)
        print(f"tune={obj:12s} thr={m.threshold:7.3f} F1@1e-4={f1:.4f} "
              f"recall={rec:.3f} fpr={fpr:.2e} bal.acc={ba:.4f}")
    tune_natural(m, v, c)
    f1, rec, fpr, ba = f1_at(lambda x: m.predict(x, W), v, c)
    print(f"tune={'natural-f1':12s} thr={m.threshold:7.3f} F1@1e-4={f1:.4f} "
          f"recall={rec:.3f} fpr={fpr:.2e} bal.acc={ba:.4f}")
    m.threshold = 0.0
    f1, rec, fpr, ba = f1_at(lambda x: m.predict(x, W), v, c)
    print(f"tune={'default-0':12s} thr=  0.000 F1@1e-4={f1:.4f} recall={rec:.3f} "
          f"fpr={fpr:.2e} bal.acc={ba:.4f}")

    print("\n== 5. Label noise (imperfect feature) ==")
    for eta in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3):
        m = train_ltf(v, c, noise=eta)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, c)
        f1o, _, _, _ = f1_at(bayes_detector(v, c, W), v, c)
        print(f"noise={eta:.2f}  ltf F1@1e-4={f1:.4f}  bayes={f1o:.4f}")

    print("\n== 6. Non-monotone concepts: monotone vs free LTF ==")
    concepts = [
        ("A and not B", Concept(literals=[(0, 60, 1), (1, 25, -1)])),
        ("A xor B", Concept(literals=[(0, 60, 1), (1, 90, 1)], kind="xor")),
        ("A and B and not C",
         Concept(literals=[(-2, 10, 1), (0, 25, 1), (1, 60, -1)])),
    ]
    for name, cc in concepts:
        for mono in (True, False):
            m = train_ltf(v, cc, monotone=mono)
            f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, cc)
            print(f"{name:18s} {'monotone' if mono else 'free    '} "
                  f"F1@1e-4={f1:.4f} recall={rec:.3f} fpr={fpr:.2e}")

    print("\n== 7. Superposition: OR of conjunctions (polysemantic) ==")
    for ngroups in (1, 2, 3, 4):
        groups = [[(-2, 10 + 37 * g, 1), (0, 25 + 41 * g, 1),
                   (1, 60 + 43 * g, 1)] for g in range(ngroups)]
        cc = Concept(literals=[], groups=groups)
        m = train_ltf(v, cc)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, cc)
        desc = Concept(literals=groups[0], kind="and")
        f1d, recd, fprd, bad = f1_at(lambda x, d=desc: d.holds(x, W), v, cc)
        print(f"groups={ngroups}  ltf F1={f1:.4f} recall={rec:.3f}   "
              f"desc(group1) F1={f1d:.4f} recall={recd:.3f}")

    print("\n== 8. Context window narrower than the concept ==")
    cc = Concept(literals=[(-6, 10, 1), (0, 25, 1), (1, 60, 1)])
    for width in (1, 2, 4, 6, 8):
        rng8 = random.Random(7)
        train = generate_balanced(v, cc, 8, 2000, 20000, rng8)
        m = LTF(v.size, width).fit(train, rng=rng8)
        tune_natural(m, v, cc, width=8)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, 8), v, cc,
                                 width=8)
        print(f"ltf width=+-{width}  F1@1e-4={f1:.4f} recall={rec:.3f} "
              f"fpr={fpr:.2e}")

    print("\n== 9. Multilingual concept: any of 3 tokens + context ==")
    cc = Concept(literals=[], groups=[[(0, t, 1), (1, 60, 1)]
                                      for t in (25, 26, 27)])
    m = train_ltf(v, cc)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, cc)
    desc = Concept(literals=[(0, 25, 1)], kind="and")
    f1d, recd, fprd, bad = f1_at(lambda x, d=desc: d.holds(x, W), v, cc)
    print(f"ltf F1={f1:.4f} recall={rec:.3f}   desc(one language) "
          f"F1={f1d:.4f} recall={recd:.3f} bal.acc={bad:.4f}")

    print("\n== 10. Concept shape: k-of-n threshold / long boilerplate ==")
    cc = Concept(literals=[(-2, 10, 1), (-1, 25, 1), (0, 60, 1),
                           (1, 90, 1)], kind="threshold", k=2)
    m = train_ltf(v, cc)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, cc)
    print(f"2-of-4 threshold: ltf F1={f1:.4f} recall={rec:.3f} fpr={fpr:.2e}")
    cc = Concept(literals=[(o, t, 1) for o, t in
                           zip(range(-4, 4), (10, 25, 60, 90, 130, 180,
                                               240, 300))])
    m = train_ltf(v, cc)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, cc)
    d = broaden(cc, keep=2)
    f1d, recd, fprd, bad = f1_at(lambda x, d=d: d.holds(x, W), v, cc)
    print(f"8-literal boilerplate: ltf F1={f1:.4f} recall={rec:.3f}   "
          f"desc keep2 F1={f1d:.4f} bal.acc={bad:.4f}")

    print("\n== 11. Topic-correlated background (literals co-occur) ==")
    toks = [t for _, t, _ in c.literals]
    m = train_ltf(v, c)
    for boost in (1, 3, 10, 30, 100):
        vb = v.boosted(toks, boost)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), vb, c)
        print(f"boost={boost:4d}x  ltf(clean-trained) F1@1e-4={f1:.4f} "
              f"recall={rec:.3f} fpr={fpr:.2e}  "
              f"bg concept rate={c.background_prevalence(vb):.2e}")

    print("\n== 12. Distribution shift: retrain vs recalibrate threshold ==")
    vb = v.boosted(toks, 30)
    m = train_ltf(v, c)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), vb, c)
    print(f"shifted eval, clean model:        F1={f1:.4f} fpr={fpr:.2e}")
    tune_natural(m, vb, c)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), vb, c)
    print(f"shifted eval, threshold recal.:   F1={f1:.4f} fpr={fpr:.2e}")
    m2 = train_ltf(vb, c)
    f1, rec, fpr, ba = f1_at(lambda x, m=m2: m.predict(x, W), vb, c)
    print(f"shifted eval, retrained on shift: F1={f1:.4f} fpr={fpr:.2e}")

    print("\n== 13. Measuring F1 at 1e-4: eval-stream size vs noise ==")
    # desc keep1 rates; simulate tp/fp counts (Poisson approx via binomial)
    rec, fpr, ba = rates(lambda x: broaden(c, keep=1).holds(x, W), v, c)
    rng13 = random.Random(5)
    import math
    for n in (100000, 1000000, 10000000):
        vals = []
        for _ in range(400):
            npos = n * P
            tp = rng13.gauss(npos * rec, math.sqrt(npos * rec * (1 - rec)))
            fp = rng13.gauss(n * fpr, math.sqrt(n * fpr * (1 - fpr)))
            fn = npos - tp
            vals.append(2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))
        print(f"stream n={n:9d}  expected positives={n*P:7.0f}  "
              f"F1={mean:.4f} +- {sd:.4f} (rel. {sd/mean:.1%})")

    print("\n== 14. Vocabulary size / spurious literals (n_pos=50) ==")
    for vsize in (128, 512, 2048, 8192):
        vv = Vocab(size=vsize)
        m = train_ltf(vv, c, n_pos=50, n_neg=20000)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), vv, c)
        nz = sum(1 for w in m.w if w > 0.1)
        print(f"vocab={vsize:5d} literals={(2*W+1)*vsize:6d}  F1={f1:.4f} "
              f"recall={rec:.3f} fpr={fpr:.2e} weights>0.1: {nz}")

    print("\n== 15. Training at natural prevalence vs oversampling ==")
    rng15 = random.Random(11)
    stream = generate(v, c, W, 200000, 1e-3, rng15)  # ~200 positives
    npos = sum(stream.labels)
    for pw in (1.0, 10.0, 100.0, 1000.0):
        m = LTF(v.size, W).fit(stream, pos_weight=pw, rng=rng15)
        tune_natural(m, v, c)
        f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, c)
        print(f"natural stream ({npos} pos) pos_weight={pw:6.0f}  "
              f"F1@1e-4={f1:.4f} recall={rec:.3f} fpr={fpr:.2e}")
    m = train_ltf(v, c, n_pos=npos, n_neg=20000)
    f1, rec, fpr, ba = f1_at(lambda x, m=m: m.predict(x, W), v, c)
    print(f"oversampled same {npos} positives:      F1@1e-4={f1:.4f} "
          f"recall={rec:.3f} fpr={fpr:.2e}")


if __name__ == "__main__":
    main()
