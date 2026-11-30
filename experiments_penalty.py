"""K6 - Kiểm chứng hàm phạt: (A) bài toán có khách không thể đến kịp; (B) so sánh bộ giải mã greedy và capacity."""
import json, os, numpy as np
import vrptw_solver as vs

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, GENS, POP = 30, 100, 60


def stats(rs):
    f = np.array([r["fitness"] for r in rs])
    return dict(mean=float(f.mean()), std=float(f.std()), best=float(f.min()), worst=float(f.max()),
                dist=float(np.mean([r["distance"] for r in rs])), veh=float(np.mean([r["n_vehicles"] for r in rs])),
                late_cnt=float(np.mean([r["late_count"] for r in rs])), late_sum=float(np.mean([r["late_sum"] for r in rs])),
                cap=float(np.mean([r["cap_excess"] for r in rs])),
                zero_viol=float(np.mean([(r["late_count"] == 0 and r["cap_excess"] == 0) for r in rs])),
                time=float(np.mean([r["time_ms"] for r in rs])),
                hist=np.mean([r["history"] for r in rs], axis=0).tolist())


def main():
    out = {"A": {}, "B": {}}
    # ---- A: khách 12 có khung giờ [20, 50] nhưng đi thẳng từ kho mất 53.85 -> trễ tối thiểu 3.85 ----
    inst = vs.load_input(os.path.join(HERE, "testcases", "vrptw_sample1.txt")); inst.ready[12] = 20.0; inst.due[12] = 50.0
    out["A"]["min_unavoidable_late"] = float(inst.dist[0, 12] - 50.0)
    for name, fn in (("GA", vs.solve_ga), ("DPSO", vs.solve_dpso)):
        rs = [fn(inst, POP, GENS, seed=s) for s in range(RUNS)]
        out["A"][name] = stats(rs)
        print("A", name, {k: round(v, 2) for k, v in out["A"][name].items() if k != "hist"}, flush=True)
    # ---- B: bộ giải mã greedy (kiểm tra khung giờ) và capacity (chỉ cắt theo tải) ----
    for sid in (1, 3, 4):
        inst = vs.load_input(os.path.join(HERE, "testcases", f"vrptw_sample{sid}.txt"))
        out["B"][f"sample{sid}"] = {}
        for dec in ("greedy", "capacity"):
            for name, fn in (("GA", vs.solve_ga), ("DPSO", vs.solve_dpso)):
                rs = [fn(inst, POP, GENS, seed=s, decoder=dec) for s in range(RUNS)]
                out["B"][f"sample{sid}"][f"{name}_{dec}"] = stats(rs)
                st = out["B"][f"sample{sid}"][f"{name}_{dec}"]
                print("B", sid, name, dec, {k: round(v, 2) for k, v in st.items() if k != "hist"}, flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "penalty_experiment.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
