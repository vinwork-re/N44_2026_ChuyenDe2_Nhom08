"""Bộ thực nghiệm phục vụ báo cáo: baseline, nhiều lần chạy, kiểm định thống kê, độ nhạy tham số, khả năng mở rộng."""
import glob, json, math, os, random, time
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import vrptw_solver as vs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GENS, POP, RUNS = 100, 60, 30
EVALS = POP * (GENS + 1)          # ngân sách đánh giá tương đương


def nearest_neighbor(inst):
    """Baseline 1: heuristic láng giềng gần nhất có kiểm tra tải trọng & time window (tất định)."""
    un = set(range(1, inst.N + 1)); perm = []
    while un:
        t, prev, load = 0.0, 0, 0.0
        moved = True
        while un and moved:
            moved = False
            best, bd = None, 1e18
            for c in un:
                arr = max(t + inst.dist[prev, c], inst.ready[c])
                if load + inst.demand[c] <= inst.Q and arr <= inst.due[c] and arr + inst.service[c] + inst.dist[c, 0] <= inst.due[0]:
                    if inst.dist[prev, c] < bd:
                        best, bd = c, inst.dist[prev, c]
            if best is not None:
                c = best; t = max(t + inst.dist[prev, c], inst.ready[c]) + inst.service[c]
                load += inst.demand[c]; prev = c; perm.append(c); un.discard(c); moved = True
        if un and not moved and prev == 0:       # khách không thể phục vụ khả thi -> ép thêm
            c = min(un); perm.append(c); un.discard(c)
    return vs.evaluate(perm, inst)


def random_search(inst, seed):
    """Baseline 2: tìm kiếm ngẫu nhiên với cùng ngân sách số lần đánh giá."""
    random.seed(seed); t0 = time.perf_counter()
    custs = list(range(1, inst.N + 1)); best = None; hist = []
    for _ in range(EVALS):
        p = random.sample(custs, len(custs)); r = vs.evaluate(p, inst)
        if best is None or r["fitness"] < best["fitness"]:
            best = r
        hist.append(best["fitness"])
    best["time_ms"] = (time.perf_counter() - t0) * 1000
    best["history"] = hist[::POP][:GENS + 1]
    return best


def gen_instance(n, seed):
    rnd = random.Random(seed); Q = 50 + (n // 15) * 10; dem = []
    coords = [(50, 50)] + [(rnd.randint(5, 95), rnd.randint(5, 95)) for _ in range(n)]
    d = [0] + [rnd.randint(5, 20) for _ in range(n)]
    K = max(3, math.ceil(sum(d) / Q) + 2)
    e, l = [0], [600]
    for i in range(1, n + 1):
        dist = math.hypot(coords[i][0]-50, coords[i][1]-50)
        ee = int(dist + rnd.randint(0, 150)); e.append(ee); l.append(ee + rnd.randint(40, 70))
    a = np.array([[*coords[i], d[i], e[i], l[i], 0 if i == 0 else 10] for i in range(n + 1)], float)
    return vs.Instance(a[:, 0:2], a[:, 2], a[:, 3], a[:, 4], a[:, 5], K, float(Q))


def summarize(rs):
    f = np.array([r["fitness"] for r in rs]); d = np.array([r["distance"] for r in rs])
    return dict(mean=f.mean(), std=f.std(), best=f.min(), worst=f.max(), median=float(np.median(f)),
                dist_mean=d.mean(), veh=float(np.mean([r["n_vehicles"] for r in rs])),
                viol=int(sum(r["late_count"] for r in rs)), feas=float(np.mean([r["late_count"] == 0 and r["cap_excess"] == 0 and r["n_vehicles"] <= 99 for r in rs])),
                time=float(np.mean([r["time_ms"] for r in rs])))


def main():
    res = {"E1": {}, "E2": {}, "E3": {}, "E4": {}}
    files = sorted(glob.glob(os.path.join(HERE, "testcases", "vrptw_sample*.txt")))
    # ---------- E1: so sánh 4 phương pháp ----------
    for fp in files:
        name = os.path.basename(fp).replace(".txt", ""); inst = vs.load_input(fp)
        t0 = time.perf_counter(); nn = nearest_neighbor(inst); nn["time_ms"] = (time.perf_counter() - t0) * 1000
        rnd_r = [random_search(inst, s) for s in range(RUNS)]
        ga_r = [vs.solve_ga(inst, POP, GENS, seed=s) for s in range(RUNS)]
        ps_r = [vs.solve_dpso(inst, POP, GENS, seed=s) for s in range(RUNS)]
        S = {"NN": summarize([nn]), "Random": summarize(rnd_r), "GA": summarize(ga_r), "DPSO": summarize(ps_r)}
        fg = [r["fitness"] for r in ga_r]; fp_ = [r["fitness"] for r in ps_r]; fr = [r["fitness"] for r in rnd_r]
        def wil(a, b):
            try: return float(stats.wilcoxon(a, b).pvalue)
            except ValueError: return 1.0
        S["p_GA_vs_DPSO"] = wil(fg, fp_); S["p_GA_vs_Random"] = wil(fg, fr); S["p_DPSO_vs_Random"] = wil(fp_, fr)
        gh = np.array([r["history"] for r in ga_r]); ph = np.array([r["history"] for r in ps_r]); rh = np.array([r["history"] for r in rnd_r])
        S["hist"] = {"GA": gh.mean(0).tolist(), "DPSO": ph.mean(0).tolist(), "Random": rh.mean(0).tolist()}
        S["finals"] = {"GA": fg, "DPSO": fp_, "Random": fr}
        S["N"], S["K"], S["Q"] = inst.N, inst.K, inst.Q
        res["E1"][name] = S
        print(name, {k: (round(v["mean"], 2), round(v["std"], 2), round(v["best"], 2), round(v["time"], 1)) for k, v in S.items() if k in ("NN", "Random", "GA", "DPSO")}, "p:", round(S["p_GA_vs_DPSO"], 4), flush=True)

    # ---------- E2: độ nhạy tham số (sample4) ----------
    inst = vs.load_input(os.path.join(HERE, "testcases", "vrptw_sample4.txt")); R = 15
    def ga_with(**kw): return [vs.solve_ga(inst, seed=s, **kw)["fitness"] for s in range(R)]
    def ps_with(**kw): return [vs.solve_dpso(inst, seed=s, **kw)["fitness"] for s in range(R)]
    E2 = {"GA_pop": {}, "GA_pm": {}, "GA_pc": {}, "DPSO_pop": {}, "DPSO_w": {}, "DPSO_c": {}}
    for p in (20, 40, 60, 100): E2["GA_pop"][p] = ga_with(pop_size=p, generations=100)
    for pm in (0.05, 0.1, 0.2, 0.4): E2["GA_pm"][pm] = ga_with(pm=pm)
    for pc in (0.6, 0.8, 0.9, 1.0): E2["GA_pc"][pc] = ga_with(pc=pc)
    for p in (20, 40, 60, 100): E2["DPSO_pop"][p] = ps_with(n_particles=p)
    for w in (0.2, 0.4, 0.5, 0.7, 0.9): E2["DPSO_w"][w] = ps_with(w=w)
    for c in ((0.4, 0.4), (0.8, 0.9), (1.2, 1.2), (1.6, 1.6)): E2["DPSO_c"][f"{c[0]}/{c[1]}"] = ps_with(c1=c[0], c2=c[1])
    res["E2"] = {k: {str(a): [float(np.mean(v)), float(np.std(v))] for a, v in d.items()} for k, d in E2.items()}
    for k, d in res["E2"].items(): print("E2", k, {a: round(m[0], 1) for a, m in d.items()}, flush=True)

    # ---------- E3: khả năng mở rộng ----------
    R = 8
    for n in (10, 20, 30, 40, 50):
        inst = gen_instance(n, seed=n)
        g = [vs.solve_ga(inst, POP, GENS, seed=s) for s in range(R)]; p = [vs.solve_dpso(inst, POP, GENS, seed=s) for s in range(R)]
        nn = nearest_neighbor(inst)
        res["E3"][n] = {"GA": summarize(g), "DPSO": summarize(p), "NN": summarize([dict(nn, time_ms=0)]), "K": inst.K, "Q": inst.Q}
        print("E3", n, round(res["E3"][n]["GA"]["mean"], 1), round(res["E3"][n]["DPSO"]["mean"], 1), round(res["E3"][n]["NN"]["mean"], 1),
              round(res["E3"][n]["GA"]["time"]), round(res["E3"][n]["DPSO"]["time"]), flush=True)

    # ---------- E4: tăng số vòng lặp (sample4) ----------
    inst = vs.load_input(os.path.join(HERE, "testcases", "vrptw_sample4.txt")); R = 10
    for g in (50, 100, 200, 400):
        ga = [vs.solve_ga(inst, POP, g, seed=s) for s in range(R)]; ps = [vs.solve_dpso(inst, POP, g, seed=s) for s in range(R)]
        res["E4"][g] = {"GA": summarize(ga), "DPSO": summarize(ps)}
        print("E4", g, round(res["E4"][g]["GA"]["mean"], 1), round(res["E4"][g]["DPSO"]["mean"], 1), flush=True)

    json.dump(res, open(os.path.join(OUT, "experiments.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
