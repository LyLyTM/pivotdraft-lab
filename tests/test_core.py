import unittest

from pivotdraft_lab import (Policy, World, evaluate, implied_cost_per_round,
                            round_cost, run_episode, run_round, softmax)


class TestWorld(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        self.assertAlmostEqual(sum(softmax([1.0, 2.0, -3.0])), 1.0)

    def test_proxy_exact_when_sigma_zero(self):
        w = World(seed=1, sigma_proxy=0.0)
        for ctx in [(0, 8), (16, 24), (32, 40)]:
            self.assertEqual(w.proxy_argmax(ctx), w.argmax(ctx))

    def test_noise_direction_fixed_across_sigma(self):
        # Cùng hướng nhiễu: độ lệch log-prob so với sigma=0 tăng theo sigma.
        import math
        def dev(sigma):
            w = World(seed=1, sigma_proxy=sigma)
            w0 = World(seed=1, sigma_proxy=0.0)
            r, r0 = w.r((3, 17)), w0.r((3, 17))
            diffs = [math.log(a) - math.log(b) for a, b in zip(r, r0)]
            mean = sum(diffs) / len(diffs)
            return math.sqrt(sum((d - mean) ** 2 for d in diffs) / len(diffs))
        self.assertLess(dev(0.1), dev(0.5))
        self.assertLess(dev(0.5), dev(1.5))

    def test_deterministic_across_worlds(self):
        a = evaluate(seeds=(0,), policy=Policy("pivot"))
        b = evaluate(seeds=(0,), policy=Policy("pivot"))
        self.assertEqual(a["accepted_per_round"], b["accepted_per_round"])


class TestExactness(unittest.TestCase):
    def test_all_modes_exact(self):
        for mode in ("direct", "chain", "prune", "pivot", "pivot_noshare"):
            r = evaluate(seeds=(0, 1), policy=Policy(mode),
                         sigma_proxy=1.5)  # proxy rất tệ vẫn exact
            self.assertEqual(r["token_match"], 1.0, mode)

    def test_episode_matches_greedy_oracle(self):
        w = World(seed=2, sigma_proxy=2.0, sigma_draft=2.0)
        out = run_episode(w, (5, 9), 16, Policy("pivot"))
        self.assertEqual(out["tokens"],
                         w.greedy_rollout((5, 9), len(out["tokens"])))


class TestMechanism(unittest.TestCase):
    def test_budget_respected(self):
        w = World(seed=0)
        for mode in ("direct", "pivot", "pivot_noshare", "chain"):
            _, info = run_round(w, (0, 8), 32, Policy(mode))
            self.assertLessEqual(info["verify_nodes"], 32, mode)

    def test_oracle_proxy_never_wastes_continuation(self):
        r = evaluate(seeds=(0, 1), policy=Policy("pivot"), sigma_proxy=0.0)
        self.assertEqual(r["wasted_fraction"], 0.0)
        self.assertEqual(r["endpoint_reached_rate"], 1.0)

    def test_bad_proxy_wastes_almost_everything(self):
        r = evaluate(seeds=(0, 1), policy=Policy("pivot"), sigma_proxy=2.0)
        self.assertGreater(r["wasted_fraction"], 0.9)

    def test_pivot_beats_direct_with_good_proxy(self):
        d = evaluate(policy=Policy("direct"))
        p = evaluate(policy=Policy("pivot", split=0.375), sigma_proxy=0.15)
        self.assertGreater(p["accepted_per_round"],
                           d["accepted_per_round"] * 1.05)

    def test_noshare_costs_duplicate_nodes(self):
        w = World(seed=0)
        _, info = run_round(w, (0, 8), 32, Policy("pivot_noshare"))
        self.assertGreater(info["duplicate_nodes"], 0)
        _, info2 = run_round(w, (0, 8), 32, Policy("pivot"))
        self.assertEqual(info2["duplicate_nodes"], 0)

    def test_prune_cannot_exceed_direct_length_much(self):
        # Pruning chỉ cắt: acceptance không vượt direct đáng kể, nhưng
        # verify ít node hơn.
        d = evaluate(policy=Policy("direct"))
        p = evaluate(policy=Policy("prune"))
        self.assertLess(p["verify_nodes_per_round"],
                        d["verify_nodes_per_round"])
        self.assertLessEqual(p["accepted_per_round"],
                             d["accepted_per_round"] * 1.02)

    def test_chain_is_deep_but_brittle(self):
        d = evaluate(policy=Policy("direct"))
        c = evaluate(policy=Policy("chain"))
        self.assertLess(c["accepted_per_round"], d["accepted_per_round"])

    def test_split_extremes_worse_than_middle(self):
        mid = evaluate(policy=Policy("pivot", split=0.375), sigma_proxy=0.15)
        lo = evaluate(policy=Policy("pivot", split=0.05), sigma_proxy=0.15)
        self.assertGreater(mid["accepted_per_round"],
                           lo["accepted_per_round"])


class TestCost(unittest.TestCase):
    def test_cost_increases_with_preview_price(self):
        info = {"verify_nodes": 32, "preview_steps": 3,
                "duplicate_nodes": 0}
        self.assertLess(round_cost(info, c_proxy=0.0),
                        round_cost(info, c_proxy=0.5))

    def test_implied_cost_per_round(self):
        self.assertAlmostEqual(implied_cost_per_round(19.57, 13.07),
                               19.57 / 13.07)
        # Khoảng bài báo: chi phí/vòng giữa ~1,28 và ~2,60 forward target.
        self.assertGreater(implied_cost_per_round(16.75, 13.07), 1.2)
        self.assertLess(implied_cost_per_round(19.57, 7.54), 2.7)


if __name__ == "__main__":
    unittest.main()
