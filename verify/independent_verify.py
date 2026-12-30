"""
独立第二路径精确大整数/有理数复核器（Independent Exact Verifier）。

设计铁律（对标最高学术复核标准）：
1. 绝不导入 src/invariants.py，所有算法采用与主搜索器完全不同的数学路径独立实现：
   - 特征多项式：精确大整数 Faddeev-LeVerrier 算法（零浮点、零模素数近似，每步断言整除）
   - Harary 矩阵：整体乘以 M = lcm(1..diam) 化为纯整数矩阵，精确大整数校验 det(xI - M*H)
   - 匹配多项式：独立递归删边 + 连通分量分解 + 记忆化（与主程序轮廓线 DP 完全独立）
   - 图非同构证明：基于顶点距离多重集划分的精确回溯同构判定（100% 证明 G_A != G_B）
"""

from __future__ import annotations
import json
import math
import sys
from collections import Counter, deque
from typing import Dict, List, Sequence, Tuple


VERT_OFFSETS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def cells_to_graph_independent(cells: Sequence[Sequence[int]]):
    vmap = {}
    eset = set()
    for q, r in cells:
        cx, cy = q - r, q + 2 * r
        ring = []
        for dx, dy in VERT_OFFSETS:
            pt = (cx + dx, cy + dy)
            if pt not in vmap:
                vmap[pt] = len(vmap)
            ring.append(vmap[pt])
        for i in range(6):
            u, v = ring[i], ring[(i + 1) % 6]
            eset.add((u, v) if u < v else (v, u))
    verts = [None] * len(vmap)
    for pt, i in vmap.items():
        verts[i] = pt
    n = len(verts)
    adj = [set() for _ in range(n)]
    for u, v in eset:
        adj[u].add(v)
        adj[v].add(u)
    return verts, sorted(eset), adj


def bfs_dist_matrix(n: int, adj: Sequence[set]) -> List[List[int]]:
    dist = [[0] * n for _ in range(n)]
    for s in range(n):
        d = [-1] * n
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if d[v] == -1:
                    d[v] = d[u] + 1
                    q.append(v)
        dist[s] = d
    return dist


def are_graphs_isomorphic(n: int, adj1: Sequence[set], adj2: Sequence[set]) -> bool:
    """精确图同构判定（利用度与距离谱精细着色剪枝 + 完整回溯）。"""
    if len(adj1) != len(adj2):
        return False
    d1 = bfs_dist_matrix(n, adj1)
    d2 = bfs_dist_matrix(n, adj2)

    def vertex_sig(adj, dist):
        return [
            (len(adj[u]), tuple(sorted(dist[u])), tuple(sorted(len(adj[v]) for v in adj[u])))
            for u in range(n)
        ]

    s1 = vertex_sig(adj1, d1)
    s2 = vertex_sig(adj2, d2)
    if Counter(s1) != Counter(s2):
        return False

    # 按签名分组，优先映射候选最少的顶点
    buckets2: Dict[tuple, List[int]] = {}
    for v, sig in enumerate(s2):
        buckets2.setdefault(sig, []).append(v)

    order = sorted(range(n), key=lambda u: (len(buckets2[s1[u]]), -len(adj1[u])))
    mapping = [-1] * n
    used = [False] * n

    def backtrack(pos: int) -> bool:
        if pos == n:
            return True
        u = order[pos]
        for v in buckets2[s1[u]]:
            if used[v]:
                continue
            ok = True
            for prev_pos in range(pos):
                pu = order[prev_pos]
                pv = mapping[pu]
                if (pu in adj1[u]) != (pv in adj2[v]):
                    ok = False
                    break
            if ok:
                mapping[u] = v
                used[v] = True
                if backtrack(pos + 1):
                    return True
                mapping[u] = -1
                used[v] = False
        return False

    return backtrack(0)


def faddeev_leverrier_exact_int(M: List[List[int]]) -> List[int]:
    """
    精确大整数 Faddeev-LeVerrier 算法：计算整数矩阵 M 的特征多项式 det(xI - M)。
    返回 [c_0, c_1, ..., c_n]，其中 c_n = 1，每一步严格断言整除，0 浮点误差！
    """
    n = len(M)
    c = [0] * (n + 1)
    c[n] = 1
    # B_k = M_k + c_{n-k} I
    B = [[0] * n for _ in range(n)]
    for i in range(n):
        B[i][i] = 1  # B_0 = I

    for k in range(1, n + 1):
        # P = M * B_{k-1}
        P = [[0] * n for _ in range(n)]
        for i in range(n):
            Mi = M[i]
            Pi = P[i]
            for t in range(n):
                mit = Mi[t]
                if mit:
                    Bt = B[t]
                    for j in range(n):
                        if Bt[j]:
                            Pi[j] += mit * Bt[j]
        tr = sum(P[i][i] for i in range(n))
        assert tr % k == 0, f"Exactness violation at step {k}: tr={tr}"
        ck = -(tr // k)
        c[n - k] = ck
        if k < n:
            for i in range(n):
                P[i][i] += ck
            B = P
    return c


def exact_charpoly_all_five(n: int, edges: Sequence[Tuple[int, int]], dist: List[List[int]]) -> Dict[str, List[int]]:
    A = [[0] * n for _ in range(n)]
    deg = [0] * n
    for u, v in edges:
        A[u][v] = 1
        A[v][u] = 1
        deg[u] += 1
        deg[v] += 1
    L = [[-A[i][j] + (deg[i] if i == j else 0) for j in range(n)] for i in range(n)]
    Q = [[A[i][j] + (deg[i] if i == j else 0) for j in range(n)] for i in range(n)]

    # Harary 矩阵乘以统一最小公倍数 lcm(1..max_d) 化为纯整数矩阵
    max_d = max(max(row) for row in dist)
    lcm_val = 1
    for d in range(2, max_d + 1):
        lcm_val = math.lcm(lcm_val, d)
    H_scaled = [[0 if dist[i][j] == 0 else lcm_val // dist[i][j] for j in range(n)] for i in range(n)]

    return {
        "adj_char": faddeev_leverrier_exact_int(A),
        "lap_char": faddeev_leverrier_exact_int(L),
        "slap_char": faddeev_leverrier_exact_int(Q),
        "dist_char": faddeev_leverrier_exact_int(dist),
        "harary_lcm": [lcm_val],
        "harary_scaled_char": faddeev_leverrier_exact_int(H_scaled),
    }


def poly_mul(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                res[i + j] += ca * cb
    return tuple(res)


def poly_add_shift1(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    """返回 a(y) + y * b(y)。"""
    n = max(len(a), len(b) + 1)
    res = [0] * n
    for i, ca in enumerate(a):
        res[i] += ca
    for i, cb in enumerate(b):
        res[i + 1] += cb
    return tuple(res)


def exact_matching_poly_recursive(n: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, ...]:
    """
    独立递归删边 + 连通分量分解计算精确匹配数元组 (m_0, m_1, ...)。
    与主程序 Frontier DP 算法路线完全不同，用于交叉校验。
    """
    memo: Dict[Tuple[Tuple[int, int], ...], Tuple[int, ...]] = {}

    def solve(edge_tuple: Tuple[Tuple[int, int], ...]) -> Tuple[int, ...]:
        if not edge_tuple:
            return (1,)
        if len(edge_tuple) == 1:
            return (1, 1)
        if edge_tuple in memo:
            return memo[edge_tuple]

        # 拆连通分量并重新编号（按局部节点编号规范化以提升缓存命中）
        adj: Dict[int, List[int]] = {}
        for u, v in edge_tuple:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        visited = set()
        comps = []
        for start in adj:
            if start in visited:
                continue
            comp_nodes = []
            q = deque([start])
            visited.add(start)
            while q:
                x = q.popleft()
                comp_nodes.append(x)
                for y in adj[x]:
                    if y not in visited:
                        visited.add(y)
                        q.append(y)
            comps.append(set(comp_nodes))

        if len(comps) > 1:
            ans = (1,)
            for cset in comps:
                sub_e = tuple((u, v) for u, v in edge_tuple if u in cset)
                ans = poly_mul(ans, solve(sub_e))
            memo[edge_tuple] = ans
            return ans

        # 单连通分量：选度数最高的顶点关联的一条边，或者直接分支删边
        # 优先选两端度数之和最大的边以最快拆散图
        best_e = max(edge_tuple, key=lambda e: len(adj[e[0]]) + len(adj[e[1]]))
        u0, v0 = best_e
        e_without = tuple(e for e in edge_tuple if e != best_e)
        e_removed = tuple(e for e in edge_tuple if e[0] != u0 and e[1] != u0 and e[0] != v0 and e[1] != v0)
        ans = poly_add_shift1(solve(e_without), solve(e_removed))
        memo[edge_tuple] = ans
        return ans

    return solve(tuple(sorted(edges)))


def exact_distance_and_wl1_independent(n: int, edges: Sequence[Tuple[int, int]], adj: Sequence[set], dist: List[List[int]]):
    # 1. Wiener, VDS (P04), Vertex-Szeged, Edge-PI, Pair-PI
    wiener = Counter()
    vds = Counter()
    for i in range(n):
        vds[sum(dist[i])] += 1
        for j in range(i + 1, n):
            wiener[dist[i][j]] += 1

    sz_v = Counter()
    pi_e = Counter()
    for u, v in edges:
        nu = sum(1 for w in range(n) if dist[u][w] < dist[v][w])
        nv = sum(1 for w in range(n) if dist[v][w] < dist[u][w])
        sz_v[nu * nv] += 1
        neq_e = sum(
            1 for a, b in edges
            if min(dist[u][a], dist[u][b]) != min(dist[v][a], dist[v][b])
        )
        pi_e[neq_e] += 1

    pi_p = Counter()
    for i in range(n):
        for j in range(i + 1, n):
            neq = sum(1 for w in range(n) if dist[i][w] != dist[j][w])
            pi_p[neq] += 1

    # 2. Theta (qoc)
    m = len(edges)
    seen = [False] * m
    theta = Counter()
    for i in range(m):
        if seen[i]:
            continue
        comp = []
        q = deque([i])
        seen[i] = True
        while q:
            cur = q.popleft()
            comp.append(cur)
            u, v = edges[cur]
            for nxt in range(m):
                if not seen[nxt]:
                    a, b = edges[nxt]
                    if dist[u][a] + dist[v][b] != dist[u][b] + dist[v][a]:
                        seen[nxt] = True
                        q.append(nxt)
        theta[len(comp)] += len(comp)

    # 3. 精确无哈希 1-WL 颜色精化（直接比较规范颜色结构树，零哈希碰撞可能）
    def wl1_exact(adj_g):
        cols = [0] * n
        for _ in range(n + 1):
            sigs = [(cols[u], tuple(sorted(cols[v] for v in adj_g[u]))) for u in range(n)]
            uniq = sorted(set(sigs))
            mp = {s: idx for idx, s in enumerate(uniq)}
            new_cols = [mp[s] for s in sigs]
            if new_cols == cols:
                break
            cols = new_cols
        # 返回最终结构签名（精确元组，不哈希）
        return sorted((cols[u], tuple(sorted(cols[v] for v in adj_g[u]))) for u in range(n))

    return {
        "wiener_poly": sorted(wiener.items()),
        "vds_p04": sorted(vds.items()),
        "szeged_v": sorted(sz_v.items()),
        "pi_edge": sorted(pi_e.items()),
        "pi_pair": sorted(pi_p.items()),
        "theta_qoc": sorted(theta.items()),
        "wl1_exact": wl1_exact(adj),
    }


def verify_pair(cells_a: Sequence[Sequence[int]], cells_b: Sequence[Sequence[int]], check_matching: bool = True) -> Dict:
    va, ea, adja = cells_to_graph_independent(cells_a)
    vb, eb, adjb = cells_to_graph_independent(cells_b)
    assert len(va) == len(vb) and len(ea) == len(eb), "Vertex/edge count mismatch"
    n = len(va)

    # 1. 严格图非同构证明
    iso = are_graphs_isomorphic(n, adja, adjb)
    assert not iso, "ERROR: Graphs are actually isomorphic!"

    # 2. 五大精确大整数特征多项式
    da = bfs_dist_matrix(n, adja)
    db = bfs_dist_matrix(n, adjb)
    cpa = exact_charpoly_all_five(n, ea, da)
    cpb = exact_charpoly_all_five(n, eb, db)

    # 若 Harary 缩放系数不同，需按共同最小公倍数对齐后再比对
    lcm_a = cpa["harary_lcm"][0]
    lcm_b = cpb["harary_lcm"][0]
    if lcm_a == lcm_b:
        harary_eq = (cpa["harary_scaled_char"] == cpb["harary_scaled_char"])
    else:
        g_lcm = math.lcm(lcm_a, lcm_b)
        fa, fb = g_lcm // lcm_a, g_lcm // lcm_b
        pa = [cpa["harary_scaled_char"][k] * (fa ** (n - k)) for k in range(n + 1)]
        pb = [cpb["harary_scaled_char"][k] * (fb ** (n - k)) for k in range(n + 1)]
        harary_eq = (pa == pb)

    # 3. 距离多项式与精确 1-WL
    ex_a = exact_distance_and_wl1_independent(n, ea, adja, da)
    ex_b = exact_distance_and_wl1_independent(n, eb, adjb, db)

    # 4. 独立递归匹配多项式
    match_eq = None
    match_poly_a = None
    if check_matching:
        ma = exact_matching_poly_recursive(n, ea)
        mb = exact_matching_poly_recursive(n, eb)
        match_eq = (ma == mb)
        match_poly_a = list(ma)

    matches = {
        "adj_char": cpa["adj_char"] == cpb["adj_char"],
        "lap_char": cpa["lap_char"] == cpb["lap_char"],
        "slap_char": cpa["slap_char"] == cpb["slap_char"],
        "dist_char": cpa["dist_char"] == cpb["dist_char"],
        "harary_char": harary_eq,
        "matching": match_eq,
        "vds_p04": ex_a["vds_p04"] == ex_b["vds_p04"],
        "szeged_v": ex_a["szeged_v"] == ex_b["szeged_v"],
        "pi_edge": ex_a["pi_edge"] == ex_b["pi_edge"],
        "pi_pair": ex_a["pi_pair"] == ex_b["pi_pair"],
        "theta_qoc": ex_a["theta_qoc"] == ex_b["theta_qoc"],
        "wiener_poly": ex_a["wiener_poly"] == ex_b["wiener_poly"],
        "wl1": ex_a["wl1_exact"] == ex_b["wl1_exact"],
    }
    return {
        "n_vertices": n,
        "n_edges": len(ea),
        "non_isomorphic_proven": not iso,
        "matches": matches,
        "matched_invariants": [k for k, v in matches.items() if v is True],
        "matching_poly_a": match_poly_a,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python independent_verify.py <candidates.json>")
        sys.exit(0)
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        res = verify_pair(item["cells_a"], item["cells_b"], check_matching=item.get("check_matching", True))
        print(f"[{item.get('label', 'pair')}] n={res['n_vertices']}, m={res['n_edges']}, non_iso={res['non_isomorphic_proven']}")
        print(f"  Matched ({len(res['matched_invariants'])}): {res['matched_invariants']}")
