import random
import unittest

from saeltf_lab.core import (Vocab, Concept, LTF, broaden, default_concept,
                             generate, generate_balanced, score_detector,
                             f1_from_rates, bayes_detector,
                             best_single_literal, prf, balanced_accuracy)

W = 4


class TestVocabConcept(unittest.TestCase):
    def setUp(self):
        self.v = Vocab()
        self.c = default_concept()

    def test_freq_sums_to_one_and_decreases(self):
        self.assertAlmostEqual(sum(self.v._freq), 1.0, places=9)
        self.assertGreater(self.v.freq(0), self.v.freq(100))

    def test_background_prevalence_conjunction(self):
        expect = 1.0
        for _, tok, _ in self.c.literals:
            expect *= self.v.freq(tok)
        self.assertAlmostEqual(self.c.background_prevalence(self.v), expect,
                               places=12)

    def test_broaden_keep1_far_more_prevalent(self):
        ratio = (broaden(self.c, keep=1).background_prevalence(self.v)
                 / 1e-4)
        self.assertGreater(ratio, 40)   # paper: descriptions 40-200x
        self.assertLess(ratio, 400)

    def test_broaden_category_monotone(self):
        prevs = [broaden(self.c, category=k).background_prevalence(self.v)
                 for k in (1, 2, 4, 16, 64)]
        self.assertEqual(prevs, sorted(prevs))

    def test_boosted_renormalises(self):
        vb = self.v.boosted([10, 25], 30)
        self.assertAlmostEqual(sum(vb._freq), 1.0, places=9)
        self.assertGreater(vb.freq(10), self.v.freq(10))


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.v = Vocab()
        self.c = default_concept()

    def test_natural_prevalence(self):
        rng = random.Random(0)
        data = generate(self.v, self.c, W, 50000, 0.01, rng)
        self.assertAlmostEqual(sum(data.labels) / len(data.labels), 0.01,
                               delta=0.002)

    def test_positives_carry_literals(self):
        rng = random.Random(0)
        data = generate_balanced(self.v, self.c, W, 4000, 4000, rng)
        pos = [c for c, y in zip(data.contexts, data.labels) if y]
        neg = [c for c, y in zip(data.contexts, data.labels) if not y]
        off, tok, _ = self.c.literals[0]
        self.assertGreater(
            sum(c[off + W] == tok for c in pos) / len(pos), 0.6)  # q=0.7
        self.assertLess(
            sum(c[off + W] == tok for c in neg) / len(neg), 0.05)

    def test_deterministic_seed(self):
        a = generate_balanced(self.v, self.c, W, 50, 50, random.Random(3))
        b = generate_balanced(self.v, self.c, W, 50, 50, random.Random(3))
        self.assertEqual(a.contexts, b.contexts)
        self.assertEqual(a.labels, b.labels)


class TestMetrics(unittest.TestCase):
    def test_f1_from_rates_collapses_with_prevalence(self):
        # recall 0.7, fpr 0.013 (a broad description): fine balanced,
        # collapsed at 1e-4
        self.assertGreater(f1_from_rates(0.7, 0.013, 0.5), 0.8)
        self.assertLess(f1_from_rates(0.7, 0.013, 1e-4), 0.02)

    def test_prf_and_balanced_accuracy(self):
        prec, rec, f1 = prf(50, 50, 50)
        self.assertAlmostEqual(prec, 0.5)
        self.assertAlmostEqual(f1, 0.5)
        self.assertAlmostEqual(balanced_accuracy(50, 50, 50, 50), 0.5)


class TestLTF(unittest.TestCase):
    def setUp(self):
        self.v = Vocab()
        self.c = default_concept()
        rng = random.Random(7)
        train = generate_balanced(self.v, self.c, W, 1000, 20000, rng)
        self.ltf = LTF(self.v.size, W).fit(train, rng=rng)
        val = generate_balanced(self.v, self.c, W, 4000, 50000, rng)
        # threshold for natural-prevalence F1 via recall/FPR
        scored = sorted(((self.ltf.score(c, W), y)
                         for c, y in zip(val.contexts, val.labels)),
                        reverse=True)
        best, best_thr, tp, fp = -1.0, 0.0, 0, 0
        Ptot, Ntot = sum(val.labels), len(val.labels) - sum(val.labels)
        i = 0
        while i < len(scored):
            thr = scored[i][0]
            while i < len(scored) and scored[i][0] == thr:
                tp, fp = tp + scored[i][1], fp + (1 - scored[i][1])
                i += 1
            val_f1 = f1_from_rates(tp / Ptot, fp / Ntot, 1e-4)
            if val_f1 > best:
                best, best_thr = val_f1, thr
        self.ltf.threshold = best_thr

    def test_monotone_weights_nonnegative(self):
        self.assertTrue(all(w >= 0 for w in self.ltf.w))

    def test_top_literals_are_concept(self):
        top = {(off, tok) for off, tok, _ in self.ltf.top_literals(3)}
        self.assertEqual(top, {(o, t) for o, t, _ in self.c.literals})

    def test_ltf_beats_description_at_natural_prevalence(self):
        rng = random.Random(99)
        data = generate_balanced(self.v, self.c, W, 4000, 100000, rng)

        def f1(fn):
            s = score_detector(fn, data)
            fpr = s["fp"] / (s["fp"] + s["tn"])
            return f1_from_rates(s["recall"], fpr, 1e-4), s["balanced_acc"]

        f1_ltf, ba_ltf = f1(lambda x: self.ltf.predict(x, W))
        f1_desc, ba_desc = f1(lambda x: broaden(self.c, keep=1).holds(x, W))
        self.assertGreater(f1_ltf, 20 * f1_desc)
        # yet balanced accuracy ranks the description comparably
        self.assertGreater(ba_desc, 0.8)

    def test_ltf_near_bayes(self):
        rng = random.Random(99)
        data = generate_balanced(self.v, self.c, W, 4000, 100000, rng)

        def f1(fn):
            s = score_detector(fn, data)
            fpr = s["fp"] / (s["fp"] + s["tn"])
            return f1_from_rates(s["recall"], fpr, 1e-4)

        self.assertGreater(f1(lambda x: self.ltf.predict(x, W)),
                           0.8 * f1(bayes_detector(self.v, self.c, W)))

    def test_balanced_threshold_collapses(self):
        rng = random.Random(5)
        val = generate_balanced(self.v, self.c, W, 4000, 4000, rng)
        self.ltf.tune_threshold(val, objective="balanced")
        data = generate_balanced(self.v, self.c, W, 4000, 100000,
                                 random.Random(99))
        s = score_detector(lambda x: self.ltf.predict(x, W), data)
        fpr = s["fp"] / (s["fp"] + s["tn"])
        self.assertLess(f1_from_rates(s["recall"], fpr, 1e-4), 0.05)
        self.assertGreater(s["balanced_acc"], 0.9)

    def test_best_single_literal_is_concept_literal(self):
        rng = random.Random(1)
        train = generate_balanced(self.v, self.c, W, 2000, 20000, rng)
        fn = best_single_literal(train, self.v.size)
        hits = [fn(tuple(tok if i == off + W else 0
                         for i in range(2 * W + 1)))
                for off, tok, _ in self.c.literals]
        self.assertTrue(any(hits))


class TestShapes(unittest.TestCase):
    def setUp(self):
        self.v = Vocab()

    def test_superposition_ltf_recovers_all_groups(self):
        groups = [[(-2, 10 + 37 * g, 1), (0, 25 + 41 * g, 1),
                   (1, 60 + 43 * g, 1)] for g in range(3)]
        cc = Concept(literals=[], groups=groups)
        rng = random.Random(7)
        train = generate_balanced(self.v, cc, W, 2000, 20000, rng)
        ltf = LTF(self.v.size, W).fit(train, rng=rng)
        ltf.threshold = 2.0
        data = generate_balanced(self.v, cc, W, 6000, 6000, rng)
        s = score_detector(lambda x: ltf.predict(x, W), data)
        desc = Concept(literals=groups[0], kind="and")
        sd = score_detector(lambda x: desc.holds(x, W), data)
        self.assertGreater(s["recall"], 2 * sd["recall"])

    def test_label_noise_hurts(self):
        c = default_concept()
        f1s = []
        for eta in (0.0, 0.2):
            rng = random.Random(7)
            train = generate_balanced(self.v, c, W, 1000, 20000, rng,
                                      noise=eta)
            ltf = LTF(self.v.size, W).fit(train, rng=rng)
            ltf.threshold = 2.0
            data = generate_balanced(self.v, c, W, 4000, 50000,
                                     random.Random(99))
            s = score_detector(lambda x: ltf.predict(x, W), data)
            fpr = s["fp"] / (s["fp"] + s["tn"])
            f1s.append(f1_from_rates(s["recall"], fpr, 1e-4))
        self.assertGreater(f1s[0], 3 * f1s[1])


if __name__ == "__main__":
    unittest.main()
