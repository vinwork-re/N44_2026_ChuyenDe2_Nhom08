"""
VRPTW - Định tuyến xe giao hàng có ràng buộc tải trọng & khung thời gian.
So sánh 2 thuật toán tiến hóa:
  1. Genetic Algorithm (GA): Tournament + OX + Swap/Inversion + Greedy Split
  2. Discrete PSO (DPSO)   : vận tốc = Swap Sequence

Chạy:
    python vrptw_solver.py testcases/vrptw_sample1.txt [--gens 100] [--pop 60] [--seed 42] [--runs 10] [--plot]
"""
import argparse
import os
import random
import sys
import time
from dataclasses import dataclass

import numpy as np

# ---------------- Tham số hàm mục tiêu ----------------
P_CAP = 100.0     # phạt / đơn vị hàng vượt tải
P_TIME = 50.0     # phạt / đơn vị thời gian trễ
P_FLEET = 200.0   # phạt / xe vượt quá K


@dataclass
class Instance:
    coords: np.ndarray
    demand: np.ndarray
    ready: np.ndarray
    due: np.ndarray
    service: np.ndarray
    K: int
    Q: float

    def __post_init__(self):
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(axis=2))   # vận tốc = 1 => thời gian đi = khoảng cách
        self.N = len(self.coords) - 1


# ======================= ĐỌC INPUT =======================
def _build_instance(rows, K, Q, source):
    """rows: mảng (N+1, 6) = x y demand ready due service (dòng 0 là kho). Kiểm tra hợp lệ rồi tạo Instance."""
    a = np.array(rows, dtype=float)
    N = len(a) - 1
    if N < 1:
        raise ValueError(f"{source}: cần ít nhất 1 khách hàng.")
    if K < 1:
        raise ValueError(f"{source}: số xe K phải >= 1 (đang là {K}).")
    if Q <= 0:
        raise ValueError(f"{source}: tải trọng Q phải > 0 (đang là {Q}).")
    if (a[:, 2] < 0).any() or (a[:, 5] < 0).any():
        raise ValueError(f"{source}: nhu cầu và thời gian phục vụ không được âm.")
    bad = np.where(a[:, 3] > a[:, 4])[0]
    if len(bad):
        raise ValueError(f"{source}: điểm {int(bad[0])} có giờ mở e > giờ đóng l.")
    over = np.where(a[1:, 2] > Q)[0]
    if len(over):
        i = int(over[0]) + 1
        raise ValueError(f"{source}: khách {i} có nhu cầu {a[i, 2]:.0f} > tải trọng Q = {Q:.0f}, không xe nào phục vụ được.")
    inst = Instance(a[:, 0:2], a[:, 2], a[:, 3], a[:, 4], a[:, 5], int(K), float(Q))
    # cảnh báo (không phải lỗi): khách không thể đến kịp ngay cả khi đi thẳng từ kho
    inst.warnings = []
    for i in range(1, N + 1):
        if inst.dist[0, i] > inst.due[i]:
            inst.warnings.append(f"khách {i}: đi thẳng từ kho cũng đến lúc {inst.dist[0, i]:.1f} > l = {inst.due[i]:.0f} (chắc chắn trễ giờ)")
    return inst


def load_solomon(filepath, limit=None):
    """Đọc file benchmark định dạng Solomon (R101, C101, RC101...). `limit` = chỉ lấy N khách đầu tiên."""
    with open(filepath, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    K = Q = None
    rows = []
    for i, ln in enumerate(lines):
        up = ln.upper()
        if up.startswith("NUMBER") and "CAPACITY" in up and i + 1 < len(lines):
            p = lines[i + 1].split()
            K, Q = int(float(p[0])), float(p[1])
        else:
            p = ln.split()
            if len(p) == 7:
                try:
                    v = [float(x) for x in p]
                except ValueError:
                    continue
                rows.append(v)       # id x y demand ready due service
    if K is None or not rows:
        raise ValueError(f"{filepath}: không đúng định dạng Solomon (thiếu dòng VEHICLE hoặc CUSTOMER).")
    rows.sort(key=lambda v: v[0])
    if int(rows[0][0]) != 0:
        raise ValueError(f"{filepath}: dòng đầu của CUSTOMER phải là kho (CUST NO. = 0).")
    data = [[v[1], v[2], v[3], v[4], v[5], v[6]] for v in rows]
    if limit is not None:
        data = data[: limit + 1]
    return _build_instance(data, K, Q, filepath)


def load_input(filepath, limit=None):
    """Dòng 1: N K Q. Sau đó N+1 dòng (kho trước): x y demand ready due service.
    Tự nhận dạng file Solomon nếu có từ khóa CUSTOMER. Ném ValueError với thông báo tiếng Việt nếu dữ liệu sai."""
    with open(filepath, "r") as f:
        text = f.read()
    if not text.strip():
        raise ValueError(f"{filepath}: file rỗng.")
    if "CUSTOMER" in text.upper():
        return load_solomon(filepath, limit)
    tokens = text.split()
    try:
        vals = [float(t) for t in tokens]
    except ValueError as e:
        raise ValueError(f"{filepath}: có giá trị không phải số ({e}).")
    if len(vals) < 3:
        raise ValueError(f"{filepath}: thiếu dòng đầu 'N K Q'.")
    n, K, Q = int(vals[0]), int(vals[1]), vals[2]
    need = 3 + 6 * (n + 1)
    if len(vals) != need:
        raise ValueError(f"{filepath}: khai báo N={n} cần {need} số, nhưng file có {len(vals)} số "
                         f"({'thiếu' if len(vals) < need else 'thừa'} {abs(need - len(vals))}).")
    rows = np.array(vals[3:]).reshape(n + 1, 6)
    if limit is not None:
        rows = rows[: limit + 1]
    return _build_instance(rows, K, Q, filepath)


# ======================= DECODER & FITNESS =======================
def greedy_split(perm, inst):
    routes, cur = [], []
    load, t, prev = 0.0, 0.0, 0
    for c in perm:
        arrive = max(t + inst.dist[prev, c], inst.ready[c])
        back = arrive + inst.service[c] + inst.dist[c, 0]
        ok = (load + inst.demand[c] <= inst.Q and arrive <= inst.due[c]
              and back <= inst.due[0])
        if ok or not cur:
            cur.append(c)
            load += inst.demand[c]
            t = arrive + inst.service[c]
            prev = c
        else:
            routes.append(cur)
            cur = [c]
            load = inst.demand[c]
            t = max(inst.dist[0, c], inst.ready[c]) + inst.service[c]
            prev = c
    if cur:
        routes.append(cur)
    return routes


def capacity_split(perm, inst):
    """Bộ giải mã "yếu": chỉ cắt tuyến theo tải trọng Q, KHÔNG kiểm tra khung giờ.
    Dùng để kiểm chứng hàm phạt: khung giờ phải được thuật toán tìm kiếm tự xử lý qua P_time."""
    routes, cur, load = [], [], 0.0
    for c in perm:
        if cur and load + inst.demand[c] > inst.Q:
            routes.append(cur); cur, load = [], 0.0
        cur.append(c); load += inst.demand[c]
    if cur:
        routes.append(cur)
    return routes


DECODERS = {"greedy": greedy_split, "capacity": capacity_split}


def evaluate(perm, inst, decoder="greedy"):
    routes = DECODERS[decoder](perm, inst)
    dist = cap_ex = late_sum = 0.0
    late_cnt = 0
    for r in routes:
        t, prev, load = 0.0, 0, 0.0
        for c in r:
            dist += inst.dist[prev, c]
            t = max(t + inst.dist[prev, c], inst.ready[c])
            if t > inst.due[c]:
                late_cnt += 1
                late_sum += t - inst.due[c]
            t += inst.service[c]
            load += inst.demand[c]
            prev = c
        dist += inst.dist[prev, 0]
        t += inst.dist[prev, 0]
        if t > inst.due[0]:
            late_cnt += 1
            late_sum += t - inst.due[0]
        cap_ex += max(0.0, load - inst.Q)
    extra = max(0, len(routes) - inst.K)
    fitness = dist + P_CAP * cap_ex + P_TIME * late_sum + P_FLEET * extra
    return dict(fitness=fitness, distance=dist, routes=routes, n_vehicles=len(routes),
                late_count=late_cnt, late_sum=late_sum, cap_excess=cap_ex)


def fit(perm, inst, decoder="greedy"):
    return evaluate(perm, inst, decoder)["fitness"]


# ======================= GENETIC ALGORITHM =======================
def _tournament(pop, fits, k=3):
    idx = random.sample(range(len(pop)), k)
    return pop[min(idx, key=lambda i: fits[i])][:]


def _ox(p1, p2, cut=None):
    n = len(p1)
    a, b = sorted(cut) if cut else sorted(random.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1])
    fill = [g for g in p2[b + 1:] + p2[:b + 1] if g not in used]
    pos = (b + 1) % n
    for g in fill:
        child[pos] = g
        pos = (pos + 1) % n
    return child


def _mutate(ind):
    ind = ind[:]
    i, j = sorted(random.sample(range(len(ind)), 2))
    if random.random() < 0.5:
        ind[i], ind[j] = ind[j], ind[i]
    else:
        ind[i:j + 1] = reversed(ind[i:j + 1])
    return ind


def solve_ga(inst, pop_size=60, generations=100, pc=0.9, pm=0.2, elite=2, seed=42, decoder="greedy"):
    random.seed(seed)
    t0 = time.perf_counter()
    custs = list(range(1, inst.N + 1))
    pop = [random.sample(custs, len(custs)) for _ in range(pop_size)]
    fits = [fit(p, inst, decoder) for p in pop]
    i = int(np.argmin(fits))
    best, best_f = pop[i][:], fits[i]
    hist = [best_f]
    for _ in range(generations):
        order = np.argsort(fits)
        new = [pop[k][:] for k in order[:elite]]
        while len(new) < pop_size:
            p1, p2 = _tournament(pop, fits), _tournament(pop, fits)
            ch = _ox(p1, p2) if random.random() < pc else p1[:]
            if random.random() < pm:
                ch = _mutate(ch)
            new.append(ch)
        pop = new
        fits = [fit(p, inst, decoder) for p in pop]
        i = int(np.argmin(fits))
        if fits[i] < best_f:
            best, best_f = pop[i][:], fits[i]
        hist.append(best_f)
    res = evaluate(best, inst, decoder)
    res["time_ms"] = (time.perf_counter() - t0) * 1000
    res["history"] = hist
    return res


# ======================= DISCRETE PSO =======================
def swap_sequence(src, dst):
    """Dãy hoán đổi biến src thành dst (dst ⊖ src)."""
    s = src[:]
    pos = {v: i for i, v in enumerate(s)}
    seq = []
    for i in range(len(s)):
        if s[i] != dst[i]:
            j = pos[dst[i]]
            seq.append((i, j))
            pos[s[i]], pos[s[j]] = j, i
            s[i], s[j] = s[j], s[i]
    return seq


def apply_swaps(x, seq):
    x = x[:]
    for i, j in seq:
        x[i], x[j] = x[j], x[i]
    return x


def scale_seq(seq, coef):
    p = min(1.0, coef)
    return [s for s in seq if random.random() < p]


def solve_dpso(inst, n_particles=60, iterations=100, w=0.5, c1=0.8, c2=0.9, seed=42, decoder="greedy"):
    random.seed(seed)
    t0 = time.perf_counter()
    n = inst.N
    custs = list(range(1, n + 1))
    X = [random.sample(custs, n) for _ in range(n_particles)]
    V = [[(random.randrange(n), random.randrange(n)) for _ in range(random.randint(1, 3))]
         for _ in range(n_particles)]
    f = [fit(x, inst, decoder) for x in X]
    pbest, pbest_f = [x[:] for x in X], f[:]
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g][:], pbest_f[g]
    hist = [gbest_f]
    for _ in range(iterations):
        for k in range(n_particles):
            r1, r2 = random.random(), random.random()
            v = (scale_seq(V[k], w)
                 + scale_seq(swap_sequence(X[k], pbest[k]), c1 * r1)
                 + scale_seq(swap_sequence(X[k], gbest), c2 * r2))
            if len(v) > n:
                v = random.sample(v, n)
            V[k] = v
            X[k] = apply_swaps(X[k], v)
            if not v and random.random() < 0.3:
                i, j = random.sample(range(n), 2)
                X[k][i], X[k][j] = X[k][j], X[k][i]
            fk = fit(X[k], inst, decoder)
            if fk < pbest_f[k]:
                pbest[k], pbest_f[k] = X[k][:], fk
                if fk < gbest_f:
                    gbest, gbest_f = X[k][:], fk
        hist.append(gbest_f)
    res = evaluate(gbest, inst, decoder)
    res["time_ms"] = (time.perf_counter() - t0) * 1000
    res["history"] = hist
    return res


# ======================= IN KẾT QUẢ & VẼ =======================
def route_detail(inst, res):
    out = []
    for k, r in enumerate(res["routes"], 1):
        t, prev, load, parts = 0.0, 0, 0.0, []
        for c in r:
            t += inst.dist[prev, c]
            wait = max(0.0, inst.ready[c] - t)
            t = max(t, inst.ready[c])
            late = " !LATE" if t > inst.due[c] else ""
            parts.append(f"{c}(đến {t:.1f}{', chờ %.1f' % wait if wait else ''}{late})")
            t += inst.service[c]
            load += inst.demand[c]
            prev = c
        t += inst.dist[prev, 0]
        out.append(f"  Xe {k}: Depot -> " + " -> ".join(parts) +
                   f" -> Depot (về {t:.1f}) | tải {load:.0f}/{inst.Q:.0f}")
    return "\n".join(out)


def plot_results(inst, ga, ps, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 11))
    ax0 = fig.add_subplot(2, 2, (1, 2))
    ax0.plot(ga["history"], lw=2, label="GA")
    ax0.plot(ps["history"], lw=2, label="DPSO")
    ax0.set(title="Đường cong hội tụ", xlabel="Thế hệ / Vòng lặp", ylabel="Best fitness F")
    ax0.legend(); ax0.grid(alpha=0.3)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for pos, (name, res) in zip((3, 4), (("GA", ga), ("DPSO", ps))):
        ax = fig.add_subplot(2, 2, pos)
        for idx, r in enumerate(res["routes"]):
            path = [0] + r + [0]
            xy = inst.coords[path]
            col = colors[idx % 10]
            ax.plot(xy[:, 0], xy[:, 1], "-o", color=col, lw=2, ms=5,
                    label=f"Xe {idx+1} (tải {sum(inst.demand[c] for c in r):.0f})")
            for a, b in zip(path[:-1], path[1:]):
                ax.annotate("", xy=inst.coords[b], xytext=inst.coords[a],
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
        for i in range(1, inst.N + 1):
            ax.text(inst.coords[i, 0] + 1, inst.coords[i, 1] + 1,
                    f"{i}\n[{inst.ready[i]:.0f},{inst.due[i]:.0f}]", fontsize=7)
        ax.scatter(*inst.coords[0], marker="s", s=140, c="k", zorder=5, label="Depot")
        ax.set_title(f"Lộ trình {name} | Dist={res['distance']:.2f} | Xe={res['n_vehicles']} "
                     f"| Vi phạm TW={res['late_count']}")
        ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def run_multi(inst, runs, gens, pop, base_seed=0):
    """Chạy độc lập `runs` lần (seed khác nhau) cho cả GA và DPSO; trả về ma trận lịch sử hội tụ."""
    ga_h, ps_h = [], []
    for k in range(runs):
        ga_h.append(solve_ga(inst, pop, gens, seed=base_seed + k)["history"])
        ps_h.append(solve_dpso(inst, pop, gens, seed=base_seed + k)["history"])
    return np.array(ga_h), np.array(ps_h)


def plot_avg_convergence(ga_h, ps_h, title, out_png):
    """Biểu đồ trung bình ± độ lệch chuẩn qua nhiều lần chạy + boxplot fitness cuối."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, steps = ga_h.shape
    x = np.arange(steps)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    for h, name, col in ((ga_h, "GA", "tab:blue"), (ps_h, "DPSO", "tab:orange")):
        m, sd = h.mean(axis=0), h.std(axis=0)
        ax1.plot(x, m, lw=2.2, color=col, label=f"{name} (trung bình {runs} lần)")
        ax1.fill_between(x, m - sd, m + sd, color=col, alpha=0.2)
        ax1.plot(x, h.min(axis=0), "--", lw=1, color=col, alpha=0.7, label=f"{name} (tốt nhất)")
    ax1.set(title=f"Hội tụ trung bình ± độ lệch chuẩn - {title}",
            xlabel="Thế hệ / Vòng lặp", ylabel="Best fitness F")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.boxplot([ga_h[:, -1], ps_h[:, -1]], showmeans=True)
    ax2.set_xticklabels(["GA", "DPSO"])
    ax2.set(title="Phân bố fitness cuối cùng", ylabel="Fitness F")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def convergence_report(name, h):
    """Đánh giá hội tụ: mức giảm tổng, thế hệ đạt 95% mức giảm, mức cải thiện ở 10% cuối."""
    m = h.mean(axis=0)
    total = m[0] - m[-1]
    gen95 = int(np.argmax((m[0] - m) >= 0.95 * total)) if total > 0 else 0
    tail = m[int(0.9 * len(m))] - m[-1]
    print(f"[{name}] Fitness TB: {m[0]:.1f} -> {m[-1]:.1f} | đạt 95% mức giảm ở thế hệ {gen95} | "
          f"cải thiện 10% cuối: {tail:.2f} | cuối cùng: TB={h[:, -1].mean():.2f}, "
          f"std={h[:, -1].std():.2f}, best={h[:, -1].min():.2f}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("testfile", nargs="?", default=os.path.join(here, "testcases", "vrptw_sample1.txt"))
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=10, help="số lần chạy độc lập để vẽ hội tụ trung bình")
    ap.add_argument("--decoder", choices=sorted(DECODERS), default="greedy", help="greedy (mặc định) hoặc capacity (chỉ cắt theo tải)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N khách đầu tiên (hữu ích với file Solomon 100 khách)")
    ap.add_argument("--plot", action="store_true", help="vẽ hội tụ + lộ trình, lưu vào results/")
    args = ap.parse_args()

    print(f"=== ĐANG CHẠY TEST: {args.testfile} ===")
    try:
        inst = load_input(args.testfile, args.limit)
    except (ValueError, OSError) as e:
        sys.exit(f"LỖI DỮ LIỆU: {e}")
    for w in getattr(inst, "warnings", []):
        print("Cảnh báo:", w)
    print(f"N={inst.N} khách | K={inst.K} xe | Q={inst.Q:.0f} | "
          f"{args.gens} thế hệ | quần thể {args.pop} | seed {args.seed} | decoder {args.decoder}")

    ga = solve_ga(inst, args.pop, args.gens, seed=args.seed, decoder=args.decoder)
    ps = solve_dpso(inst, args.pop, args.gens, seed=args.seed, decoder=args.decoder)

    for name, r in (("GA  (Giải thuật di truyền)", ga), ("DPSO (Tối ưu bầy đàn rời rạc)", ps)):
        print(f"[{name}] Distance: {r['distance']:.2f} | Số xe: {r['n_vehicles']} | "
              f"Vi phạm TW: {r['late_count']} | Fitness: {r['fitness']:.2f} | "
              f"Thời gian: {r['time_ms']:.2f} ms")
    print("Lộ trình GA:")
    print(route_detail(inst, ga))
    print("Lộ trình DPSO:")
    print(route_detail(inst, ps))

    if args.plot:
        os.makedirs(os.path.join(here, "results"), exist_ok=True)
        base = os.path.splitext(os.path.basename(args.testfile))[0]
        png = os.path.join(here, "results", f"{base}.png")
        plot_results(inst, ga, ps, png)
        print(f"Đã lưu biểu đồ: {os.path.relpath(png, here)}")

        print(f"Chạy {args.runs} lần độc lập để đánh giá hội tụ trung bình...")
        ga_h, ps_h = run_multi(inst, args.runs, args.gens, args.pop)
        convergence_report("GA  ", ga_h)
        convergence_report("DPSO", ps_h)
        png2 = os.path.join(here, "results", f"{base}_avg_convergence.png")
        plot_avg_convergence(ga_h, ps_h, base, png2)
        print(f"Đã lưu biểu đồ hội tụ trung bình: {os.path.relpath(png2, here)}")
