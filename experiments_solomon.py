"""K7 - Đánh giá trên 6 bài toán sinh theo phong cách Solomon (benchmarks/S*.txt): NN, Random Search, GA, DPSO."""
import glob, json, os, random, time
import numpy as np
from scipy import stats
import vrptw_solver as vs
from experiments import nearest_neighbor

HERE = os.path.dirname(os.path.abspath(__file__))
POP, GENS, RUNS = 100, 200, 15
EVALS = POP * (GENS + 1)


def random_search(inst, seed):
    random.seed(seed); t0 = time.perf_counter(); custs = list(range(1, inst.N + 1)); best = None
    for _ in range(EVALS):
        r = vs.evaluate(random.sample(custs, len(custs)), inst)
        if best is None or r["fitness"] < best["fitness"]:
            best = r
    best["time_ms"] = (time.perf_counter() - t0) * 1000
    return best


def summ(rs):
    f = np.array([r["fitness"] for r in rs]); b = rs[int(np.argmin(f))]
    return dict(mean=float(f.mean()), std=float(f.std()), best=float(f.min()), worst=float(f.max()),
                best_dist=float(b["distance"]), best_veh=int(b["n_vehicles"]), best_viol=int(b["late_count"]),
                dist_mean=float(np.mean([r["distance"] for r in rs])), veh_mean=float(np.mean([r["n_vehicles"] for r in rs])),
                viol_total=int(sum(r["late_count"] for r in rs)), time=float(np.mean([r["time_ms"] for r in rs])),
                finals=f.tolist())


def main():
    out = {}
    for fp in sorted(glob.glob(os.path.join(HERE, "benchmarks", "S*.txt")), key=lambda p: (len(os.path.basename(p)), p)):
        name = os.path.basename(fp)[:-4]; inst = vs.load_input(fp); ref = json.load(open(fp[:-4] + ".ref.json"))
        t0 = time.perf_counter(); nn = nearest_neighbor(inst); nn["time_ms"] = (time.perf_counter() - t0) * 1000
        S = {"N": inst.N, "K": inst.K, "Q": inst.Q, "ref_dist": ref["ref_distance"], "ref_veh": len(ref["ref_routes"]),
             "min_veh": int(-(-inst.demand.sum() // inst.Q)), "NN": summ([nn])}
        S["Random"] = summ([random_search(inst, s) for s in range(RUNS)])
        S["GA"] = summ([vs.solve_ga(inst, POP, GENS, seed=s) for s in range(RUNS)])
        S["DPSO"] = summ([vs.solve_dpso(inst, POP, GENS, seed=s) for s in range(RUNS)])
        def wil(a, b):
            try: return float(stats.wilcoxon(a, b).pvalue)
            except ValueError: return 1.0
        S["p_GA_DPSO"] = wil(S["GA"]["finals"], S["DPSO"]["finals"]); S["p_GA_Random"] = wil(S["GA"]["finals"], S["Random"]["finals"])
        out[name] = S
        print(name, {m: (round(S[m]["mean"], 1), round(S[m]["best"], 1), S[m]["best_veh"]) for m in ("NN", "Random", "GA", "DPSO")},
              "ref", round(S["ref_dist"], 1), S["ref_veh"], "p", round(S["p_GA_DPSO"], 4), flush=True)
        json.dump(out, open(os.path.join(HERE, "results", "solomon_style_experiment.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
