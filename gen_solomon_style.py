"""Sinh bài toán VRPTW "theo phong cách Solomon" (KHÔNG phải benchmark Solomon thật).

Ba kiểu phân bố khách như Solomon: R (ngẫu nhiên đều), C (tụ thành cụm), RC (một nửa mỗi loại).
Khung giờ được dựng quanh một kế hoạch tham chiếu khả thi (quét theo góc quanh kho, cắt theo tải Q),
nên mỗi bài toán chắc chắn có nghiệm khả thi; quãng đường của kế hoạch này là một cận trên của nghiệm tối ưu.
File xuất ra theo đúng định dạng Solomon (khối VEHICLE và CUSTOMER) kèm file .ref.json chứa kế hoạch tham chiếu.
Chạy:  python gen_solomon_style.py
"""
import json, math, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
Q, SERVICE, DEPOT = 200, 10, (50, 50)


def make(kind, n, seed):
    rnd = random.Random(seed)
    pts = []
    centers = [(rnd.randint(15, 85), rnd.randint(15, 85)) for _ in range(3 if n <= 25 else 5)]

    def clustered():
        cx, cy = rnd.choice(centers)
        return (min(100, max(0, int(rnd.gauss(cx, 7)))), min(100, max(0, int(rnd.gauss(cy, 7)))))

    def uniform():
        return (rnd.randint(0, 100), rnd.randint(0, 100))

    for i in range(n):
        if kind == "R":
            pts.append(uniform())
        elif kind == "C":
            pts.append(clustered())
        else:
            pts.append(uniform() if i % 2 == 0 else clustered())
    demand = [rnd.choice([10, 20, 30, 40, 50]) for _ in range(n)]
    # --- kế hoạch tham chiếu: quét theo góc, cắt theo tải ---
    order = sorted(range(n), key=lambda i: math.atan2(pts[i][1] - DEPOT[1], pts[i][0] - DEPOT[0]))
    routes, cur, load = [], [], 0
    for i in order:
        if cur and load + demand[i] > Q:
            routes.append(cur); cur, load = [], 0
        cur.append(i); load += demand[i]
    routes.append(cur)
    d = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    arrive, ref_dist, last_back = {}, 0.0, 0.0
    for r in routes:
        t, prev = 0.0, DEPOT
        for i in r:
            t += d(prev, pts[i]); arrive[i] = t; ref_dist += d(prev, pts[i]); t += SERVICE; prev = pts[i]
        t += d(prev, DEPOT); ref_dist += d(prev, DEPOT); last_back = max(last_back, t)
    rows = [(DEPOT[0], DEPOT[1], 0, 0, int(math.ceil(last_back + 30)), 0)]
    for i in range(n):
        e = max(0, int(math.floor(arrive[i] - rnd.randint(5, 25))))
        l = int(math.ceil(arrive[i] + rnd.randint(15, 45)))
        rows.append((pts[i][0], pts[i][1], demand[i], e, l, SERVICE))
    K = len(routes) + 2
    return rows, K, [[i + 1 for i in r] for r in routes], ref_dist


def write(name, kind, n, seed):
    rows, K, routes, ref = make(kind, n, seed)
    lines = [name, "", "VEHICLE", "NUMBER     CAPACITY", f"  {K:<9d} {Q}", "", "CUSTOMER",
             "CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE   TIME", ""]
    for i, (x, y, dm, e, l, s) in enumerate(rows):
        lines.append(f"{i:5d}   {x:7d}   {y:7d}   {dm:7d}   {e:9d}   {l:9d}   {s:9d}")
    open(os.path.join(HERE, "benchmarks", f"{name}.txt"), "w").write("\n".join(lines) + "\n")
    json.dump({"name": name, "kind": kind, "N": n, "K": K, "Q": Q, "ref_routes": routes, "ref_distance": ref},
              open(os.path.join(HERE, "benchmarks", f"{name}.ref.json"), "w"), indent=1)
    print(f"{name}: N={n} K={K} Q={Q} kế hoạch tham chiếu {len(routes)} xe, quãng đường {ref:.2f}")


if __name__ == "__main__":
    for kind, seed in (("R", 11), ("C", 12), ("RC", 13)):
        for n in (25, 50):
            write(f"S{kind}{n}", kind, n, seed + n)
