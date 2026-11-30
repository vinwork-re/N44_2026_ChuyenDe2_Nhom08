"""Kiểm thử đơn vị cho bộ giải VRPTW.  Chạy:  python -m unittest discover -s tests -v"""
import os, random, sys, tempfile, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import vrptw_solver as vs

SAMPLE1 = os.path.join(ROOT, "testcases", "vrptw_sample1.txt")
SOLOMON = os.path.join(ROOT, "examples", "solomon_mini.txt")


def tiny(q=10.0, k=3, d=(5, 5), ready=(0, 0), due=(100, 100), service=(2, 2)):
    """Kho (0,0); khách 1 (3,4); khách 2 (6,8). d(0,1)=5, d(1,2)=5, d(2,0)=10."""
    rows = [[0, 0, 0, 0, 1000, 0],
            [3, 4, d[0], ready[0], due[0], service[0]],
            [6, 8, d[1], ready[1], due[1], service[1]]]
    return vs._build_instance(rows, k, q, "tiny")


def write_tmp(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    f.write(text); f.close()
    return f.name


class TestInput(unittest.TestCase):
    def test_load_sample1(self):
        inst = vs.load_input(SAMPLE1)
        self.assertEqual((inst.N, inst.K, inst.Q), (12, 5, 50.0))
        self.assertTrue(np.allclose(inst.dist, inst.dist.T))
        self.assertTrue(np.allclose(np.diag(inst.dist), 0))
        self.assertAlmostEqual(inst.dist[0, 1], np.hypot(15, 45))

    def test_empty_file(self):
        with self.assertRaises(ValueError):
            vs.load_input(write_tmp("  \n"))

    def test_wrong_number_count(self):
        with self.assertRaises(ValueError) as cm:
            vs.load_input(write_tmp("2 1 50\n0 0 0 0 100 0\n1 1 5 0 50 1\n"))
        self.assertIn("thiếu", str(cm.exception))

    def test_non_numeric(self):
        with self.assertRaises(ValueError):
            vs.load_input(write_tmp("1 1 50\n0 0 0 0 100 0\n1 x 5 0 50 1\n"))

    def test_demand_exceeds_capacity(self):
        with self.assertRaises(ValueError) as cm:
            vs.load_input(write_tmp("1 1 10\n0 0 0 0 100 0\n3 4 99 0 50 1\n"))
        self.assertIn("nhu cầu", str(cm.exception))

    def test_ready_after_due(self):
        with self.assertRaises(ValueError):
            vs.load_input(write_tmp("1 1 10\n0 0 0 0 100 0\n3 4 5 80 50 1\n"))

    def test_warning_for_unreachable_customer(self):
        inst = vs.load_input(write_tmp("1 1 10\n0 0 0 0 100 0\n3 4 5 0 2 1\n"))   # đến lúc 5 > l = 2
        self.assertEqual(len(inst.warnings), 1)

    def test_solomon_format(self):
        inst = vs.load_input(SOLOMON)               # tự nhận dạng
        self.assertEqual((inst.N, inst.K, inst.Q), (10, 4, 100.0))
        small = vs.load_input(SOLOMON, limit=4)
        self.assertEqual(small.N, 4)


class TestOperators(unittest.TestCase):
    def test_ox_and_mutation_return_permutations(self):
        rnd = random.Random(1)
        for _ in range(500):
            n = rnd.randint(4, 30)
            p1 = rnd.sample(range(1, n + 1), n); p2 = rnd.sample(range(1, n + 1), n)
            self.assertEqual(sorted(vs._ox(p1, p2)), list(range(1, n + 1)))
            self.assertEqual(sorted(vs._mutate(p1)), list(range(1, n + 1)))

    def test_ox_worked_example_from_report(self):
        p1 = [1, 2, 3, 4, 5, 6, 7, 8]; p2 = [3, 7, 5, 1, 6, 8, 2, 4]
        self.assertEqual(vs._ox(p1, p2, cut=(3, 5)), [7, 1, 8, 4, 5, 6, 2, 3])

    def test_swap_sequence_worked_example(self):
        x, a = [1, 2, 3, 4], [2, 1, 4, 3]
        seq = vs.swap_sequence(x, a)
        self.assertEqual(seq, [(0, 1), (2, 3)])
        self.assertEqual(vs.apply_swaps(x, seq), a)

    def test_swap_sequence_roundtrip_random(self):
        rnd = random.Random(2)
        for _ in range(500):
            n = rnd.randint(4, 30)
            x = rnd.sample(range(1, n + 1), n); a = rnd.sample(range(1, n + 1), n)
            self.assertEqual(vs.apply_swaps(x, vs.swap_sequence(x, a)), a)
        self.assertEqual(vs.swap_sequence([1, 2, 3], [1, 2, 3]), [])

    def test_scale_seq(self):
        seq = [(0, 1), (2, 3), (4, 5), (1, 2)]
        self.assertEqual(vs.scale_seq(seq, 0.0), [])
        self.assertEqual(vs.scale_seq(seq, 5.0), seq)          # hệ số >= 1 giữ tất cả
        random.seed(3)
        sub = vs.scale_seq(seq, 0.5)
        it = iter(seq)
        self.assertTrue(all(s in it for s in sub))             # là dãy con, giữ nguyên thứ tự


class TestDecoderAndFitness(unittest.TestCase):
    def test_greedy_split_partition_and_capacity(self):
        for n in (1, 2, 3, 4):
            inst = vs.load_input(os.path.join(ROOT, "testcases", f"vrptw_sample{n}.txt"))
            rnd = random.Random(n)
            for _ in range(300):
                perm = rnd.sample(range(1, inst.N + 1), inst.N)
                routes = vs.greedy_split(perm, inst)
                self.assertEqual(sorted(c for r in routes for c in r), list(range(1, inst.N + 1)))
                for r in routes:
                    self.assertLessEqual(sum(inst.demand[c] for c in r), inst.Q)
                res = vs.evaluate(perm, inst)
                self.assertEqual((res["late_count"], res["cap_excess"]), (0, 0))

    def test_distance_by_hand(self):
        one = vs.evaluate([1, 2], tiny(q=10))
        self.assertAlmostEqual(one["distance"], 20.0); self.assertEqual(one["n_vehicles"], 1)
        two = vs.evaluate([1, 2], tiny(q=5))                      # mỗi xe một khách: 10 + 20
        self.assertAlmostEqual(two["distance"], 30.0); self.assertEqual(two["n_vehicles"], 2)

    def test_waiting_when_early(self):
        # đến khách 1 lúc 5 < e = 20 -> chờ; vẫn hợp lệ, không phạt
        r = vs.evaluate([1, 2], tiny(q=10, ready=(20, 0), due=(100, 100)))
        self.assertEqual(r["late_count"], 0)

    def test_late_penalty_exact(self):
        inst = tiny(q=10, due=(3, 100))                           # đến 5, l = 3 -> trễ 2 đơn vị
        r = vs.evaluate([1, 2], inst, decoder="capacity")         # bộ giải mã yếu để lộ vi phạm
        self.assertEqual(r["late_count"], 1); self.assertAlmostEqual(r["late_sum"], 2.0)
        self.assertAlmostEqual(r["fitness"], 20.0 + vs.P_TIME * 2.0)

    def test_capacity_penalty_exact(self):
        inst = tiny(q=10, d=(8, 8))                               # hai khách 16 > 10 trên cùng 1 xe
        routes = [[1, 2]]
        # tự tính: dùng đánh giá trực tiếp bằng decoder tạm
        vs.DECODERS["_one"] = lambda p, i: routes
        try:
            r = vs.evaluate([1, 2], inst, decoder="_one")
        finally:
            del vs.DECODERS["_one"]
        self.assertAlmostEqual(r["cap_excess"], 6.0)
        self.assertAlmostEqual(r["fitness"], 20.0 + vs.P_CAP * 6.0)

    def test_fleet_penalty(self):
        r = vs.evaluate([1, 2], tiny(q=5, k=1))                   # cần 2 xe, chỉ có 1
        self.assertAlmostEqual(r["fitness"], 30.0 + vs.P_FLEET * 1)

    def test_impossible_customer_greedy_still_penalised(self):
        inst = vs.load_input(SAMPLE1); inst.ready[12] = 20.0; inst.due[12] = 50.0   # khách 12 cách kho 53.9 > 50 -> không thể kịp
        r = vs.evaluate(list(range(1, 13)), inst)
        self.assertEqual(r["late_count"], 1)
        self.assertAlmostEqual(r["late_sum"], inst.dist[0, 12] - 50.0, places=6)     # trễ tối thiểu, không hơn
        extra = max(0, r["n_vehicles"] - inst.K)
        self.assertAlmostEqual(r["fitness"], r["distance"] + vs.P_TIME * r["late_sum"] + vs.P_FLEET * extra)

    def test_capacity_decoder_respects_Q_but_may_violate_time(self):
        inst = vs.load_input(SAMPLE1); rnd = random.Random(5); late = 0
        for _ in range(300):
            perm = rnd.sample(range(1, 13), 12)
            routes = vs.capacity_split(perm, inst)
            for r in routes:
                self.assertLessEqual(sum(inst.demand[c] for c in r), inst.Q)
            late += vs.evaluate(perm, inst, "capacity")["late_count"] > 0
        self.assertGreater(late, 0)


class TestAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst = vs.load_input(SAMPLE1)

    def test_determinism(self):
        a = vs.solve_ga(self.inst, 20, 15, seed=7); b = vs.solve_ga(self.inst, 20, 15, seed=7)
        self.assertEqual(a["history"], b["history"])
        c = vs.solve_dpso(self.inst, 20, 15, seed=7); d = vs.solve_dpso(self.inst, 20, 15, seed=7)
        self.assertEqual(c["history"], d["history"])

    def test_history_non_increasing_and_consistent(self):
        for res in (vs.solve_ga(self.inst, 20, 20, seed=1), vs.solve_dpso(self.inst, 20, 20, seed=1)):
            h = res["history"]
            self.assertEqual(len(h), 21)
            self.assertTrue(all(h[i + 1] <= h[i] + 1e-9 for i in range(len(h) - 1)))
            self.assertAlmostEqual(h[-1], res["fitness"])

    def test_same_seed_same_initial_population(self):
        ga = vs.solve_ga(self.inst, 20, 1, seed=3); ps = vs.solve_dpso(self.inst, 20, 1, seed=3)
        self.assertAlmostEqual(ga["history"][0], ps["history"][0])

    def test_solution_visits_everyone_once(self):
        res = vs.solve_ga(self.inst, 20, 10, seed=2)
        self.assertEqual(sorted(c for r in res["routes"] for c in r), list(range(1, 13)))

    def test_known_best_on_sample1(self):
        res = vs.solve_ga(self.inst, 60, 100, seed=42)           # kết quả đã công bố trong báo cáo (Mục 6.5)
        self.assertAlmostEqual(res["distance"], 475.29, places=2)
        self.assertEqual(res["n_vehicles"], 4)


class TestBenchmarks(unittest.TestCase):
    """6 bài toán tự sinh theo phong cách Solomon (benchmarks/S*.txt)."""
    NAMES = ["SR25", "SC25", "SRC25", "SR50", "SC50", "SRC50"]

    def test_all_files_load_in_solomon_format(self):
        import json
        for name in self.NAMES:
            path = os.path.join(ROOT, "benchmarks", name + ".txt")
            inst = vs.load_input(path)
            ref = json.load(open(os.path.join(ROOT, "benchmarks", name + ".ref.json")))
            self.assertEqual((inst.N, inst.K, inst.Q), (ref["N"], ref["K"], float(ref["Q"])))
            self.assertEqual(inst.warnings, [])                 # mọi khách đều có thể đến kịp

    def test_reference_plan_is_feasible_and_distance_matches(self):
        import json
        for name in self.NAMES:
            inst = vs.load_input(os.path.join(ROOT, "benchmarks", name + ".txt"))
            ref = json.load(open(os.path.join(ROOT, "benchmarks", name + ".ref.json")))
            routes = ref["ref_routes"]
            vs.DECODERS["_ref"] = lambda p, i, routes=routes: routes
            try:
                r = vs.evaluate([c for rt in routes for c in rt], inst, decoder="_ref")
            finally:
                del vs.DECODERS["_ref"]
            self.assertEqual((r["late_count"], r["cap_excess"]), (0, 0))
            self.assertAlmostEqual(r["distance"], ref["ref_distance"], places=4)


if __name__ == "__main__":
    unittest.main()
