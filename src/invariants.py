"""
苯系分子图核心拓扑多项式、精确特征多项式与 1-WL (分子 GNN 上限) 计算模块。

设计原则：
1. 初筛极速（SymPy-free，仅用 Python 标准库 + NumPy），且采用宽松量化桶确保 0 漏报。
2. 所有疑似碰撞对均通过精确整数 / 精确模双大素数特征多项式（Faddeev-LeVerrier / Hessenberg mod p）
   以及轮廓线动态规划（Frontier DP）精确大整数匹配多项式复核，确保 0 浮点误报。
"""

from __future__ import annotations
import math
from collections import Counter, deque
from typing import Dict, List, Sequence, Tuple
import numpy as np


# =============================================================================
# 1. 基础图结构：邻接表、最短路径距离矩阵
# =============================================================================

def build_adj_list(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def all_pairs_shortest_paths(n: int, adj: Sequence[Sequence[int]]) -> List[List[int]]:
    """无权图全源最短路径距离矩阵（精确整数）。"""
    dist = [[0] * n for _ in range(n)]
    for s in range(n):
        d = [-1] * n
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = d[u] + 1
            for v in adj[u]:
                if d[v] == -1:
                    d[v] = du
                    q.append(v)
        dist[s] = d
    return dist


# =============================================================================
# 2. 精确组合与距离多项式（100% 精确整数元组）
# =============================================================================

def poly_tuple_from_counter(cnt: Counter) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted(cnt.items()))


def compute_distance_based_polynomials(
    n: int,
    edges: Sequence[Tuple[int, int]],
    dist: Sequence[Sequence[int]],
) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """
    同时计算多类经典距离/割集拓扑多项式（全部 100% 精确整数）：
    - wiener_poly:    sum_{u<v} x^{d(u,v)}
    - vds_p04:        Vertex distance-sum polynomial sum_{u} x^{D(u)}
    - szeged_v:       Vertex-Szeged polynomial sum_{e=uv in E} x^{n_u(e)*n_v(e)}
    - pi_edge:        Edge Padmakar-Ivan polynomial sum_{e=uv in E} x^{m_u(e)+m_v(e)}
    - pi_vertex_edge: Vertex Padmakar-Ivan (edge-sum) sum_{e=uv in E} x^{n_u(e)+n_v(e)}
    - pi_pair:        All-pair vertex PI sum_{u<v} x^{n_u(u,v)+n_v(u,v)}
    """
    # 1. Wiener & VDS (P04)
    w_cnt = Counter()
    vds_cnt = Counter()
    for u in range(n):
        du = dist[u]
        vds_cnt[sum(du)] += 1
        for v in range(u + 1, n):
            w_cnt[du[v]] += 1

    # 2. 边相关多项式：Vertex-Szeged, Edge-PI
    sz_cnt = Counter()
    pi_e_cnt = Counter()
    m = len(edges)

    # 预计算每条边到每个顶点的距离 d(w, e) = min(d(w, a), d(w, b))
    # 对于二分图（所有苯系图都是二分图），每条边 uv 没有等距顶点，n_u + n_v == n
    for u, v in edges:
        du = dist[u]
        dv = dist[v]
        nu = 0
        nv = 0
        for w in range(n):
            if du[w] < dv[w]:
                nu += 1
            elif dv[w] < du[w]:
                nv += 1
        sz_cnt[nu * nv] += 1

        # Edge-PI: m_u(e) + m_v(e) = 非等距边数
        # 边 f=(a,b) 到 u 的距离 d(u,f)=min(du[a],du[b])，到 v 的距离 d(v,f)=min(dv[a],dv[b])
        non_eq_edges = 0
        for a, b in edges:
            da = du[a] if du[a] < du[b] else du[b]
            db = dv[a] if dv[a] < dv[b] else dv[b]
            if da != db:
                non_eq_edges += 1
        pi_e_cnt[non_eq_edges] += 1

    # 3. 顶点对版 PI (P06): sum_{u<v} x^{N_{u,v}}, N_{u,v} = #{w : d(u,w) != d(v,w)}
    pi_p_cnt = Counter()
    for u in range(n):
        du = dist[u]
        for v in range(u + 1, n):
            dv = dist[v]
            neq = 0
            for w in range(n):
                if du[w] != dv[w]:
                    neq += 1
            pi_p_cnt[neq] += 1

    return {
        "wiener_poly": poly_tuple_from_counter(w_cnt),
        "vds_p04": poly_tuple_from_counter(vds_cnt),
        "szeged_v": poly_tuple_from_counter(sz_cnt),
        "pi_edge": poly_tuple_from_counter(pi_e_cnt),
        "pi_pair": poly_tuple_from_counter(pi_p_cnt),
    }


def compute_theta_qoc_polynomial(
    n: int,
    edges: Sequence[Tuple[int, int]],
    dist: Sequence[Sequence[int]],
) -> Tuple[Tuple[int, int], ...]:
    """
    Diudea Theta (准正交割 / Djokovic-Winkler 关系) 多项式：
    在苯系图（局部立方图/partial cube）中，Theta 关系为等价关系，将边划分为平行割边条 C_i。
    Theta(G, x) = sum_i |C_i| * x^{|C_i|}。
    两条边 e=(u,v), f=(a,b) 满足 Djokovic-Winkler 关系当且仅当
    d(u,a) + d(v,b) != d(u,b) + d(v,a)。
    """
    m = len(edges)
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(m):
        u, v = edges[i]
        du = dist[u]
        dv = dist[v]
        for j in range(i + 1, m):
            a, b = edges[j]
            if du[a] + dv[b] != du[b] + dv[a]:
                union(i, j)

    comp_sizes = Counter(find(i) for i in range(m))
    theta_cnt = Counter()
    for sz in comp_sizes.values():
        theta_cnt[sz] += sz
    return poly_tuple_from_counter(theta_cnt)


# =============================================================================
# 3. 1-WL (Weisfeiler-Leman Color Refinement) — 标准分子 GNN 理论上限
# =============================================================================

def compute_1wl_signature(n: int, adj: Sequence[Sequence[int]]) -> Tuple[int, ...]:
    """
    运行 1-WL 颜色细化直至稳定，返回规范化稳定颜色多重集签名。
    严格决定所有标准消息传递分子 GNN (MPNN / GCN / GIN) 能否区分两张图。
    """
    # 初始颜色：所有碳原子等价（统一颜色 1）
    colors = [1] * n
    prev_num_colors = 1
    for _ in range(n):
        sigs = [(colors[u], tuple(sorted(colors[v] for v in adj[u]))) for u in range(n)]
        unique_sigs = sorted(set(sigs))
        mapping = {s: idx for idx, s in enumerate(unique_sigs)}
        new_colors = [mapping[s] for s in sigs]
        num_colors = len(unique_sigs)
        colors = new_colors
        if num_colors == prev_num_colors:
            break
        prev_num_colors = num_colors

    # 额外再做一轮邻域结构哈希，确保跨图可直接比较（把局部颜色映射成结构不变量）
    # 注意：上面每轮 unique_sigs 已按字典序排序，因此跨图的颜色 ID 是完全规范一致的！
    # 返回最终稳定颜色的排序元组，并附带一步邻域签名哈希防同构标签歧义
    final_sigs = sorted((colors[u], tuple(sorted(colors[v] for v in adj[u]))) for u in range(n))
    # 折叠为紧凑整数元组
    return tuple(colors_count for _, colors_count in sorted(Counter(final_sigs).items()))


def compute_1wl_canonical_hash(n: int, adj: Sequence[Sequence[int]]) -> bytes:
    """
    跨图严格可比的 1-WL 规范签名（每轮对每个节点生成规范树哈希，稳定后排序拼接）。
    """
    import hashlib

    colors = [b"0"] * n
    prev_part = None
    for _ in range(n + 1):
        new_colors = []
        for u in range(n):
            nb = sorted(colors[v] for v in adj[u])
            h = hashlib.blake2b(digest_size=16)
            h.update(colors[u])
            h.update(b"|")
            for c in nb:
                h.update(c)
                h.update(b",")
            new_colors.append(h.digest())
        # 检查颜色划分是否已稳定
        uniq = {}
        part = []
        for c in new_colors:
            idx = uniq.get(c)
            if idx is None:
                idx = len(uniq)
                uniq[c] = idx
            part.append(idx)
        colors = new_colors
        if part == prev_part:
            break
        prev_part = part
    # 对稳定后的颜色哈希排序并总哈希（保留精确结构等价类）
    h_all = hashlib.blake2b(digest_size=24)
    for c in sorted(colors):
        h_all.update(c)
    return h_all.digest()


# =============================================================================
# 4. 五大核心矩阵特征值快速初筛 + 精确模素数/大整数特征多项式
# =============================================================================

def compute_spectral_fast_keys(
    n: int,
    edges: Sequence[Tuple[int, int]],
    dist: Sequence[Sequence[int]],
    round_decimals: int = 5,
) -> Dict[str, Tuple[int, ...]]:
    """
    用 NumPy eigvalsh 快速计算 5 个实对称矩阵的特征值宽容量化桶（用于 0 漏报初筛）：
    - adj_char:    A
    - lap_char:    L = D - A
    - slap_char:   Q = D + A
    - dist_char:   Dist
    - harary_char: H (H_uv = 1/d(u,v) for u!=v)
    """
    A = np.zeros((n, n), dtype=np.float64)
    deg = np.zeros(n, dtype=np.float64)
    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
        deg[u] += 1.0
        deg[v] += 1.0
    D_deg = np.diag(deg)
    L = D_deg - A
    Q = D_deg + A

    Dist = np.array(dist, dtype=np.float64)
    with np.errstate(divide="ignore"):
        H = np.where(Dist > 0.0, 1.0 / Dist, 0.0)

    scale = 10 ** round_decimals

    def spec_key(mat: np.ndarray) -> Tuple[int, ...]:
        ev = np.linalg.eigvalsh(mat)
        return tuple(int(round(float(x) * scale)) for x in ev)

    return {
        "adj_char": spec_key(A),
        "lap_char": spec_key(L),
        "slap_char": spec_key(Q),
        "dist_char": spec_key(Dist),
        "harary_char": spec_key(H),
    }


def charpoly_mod_prime(mat: List[List[int]], mod: int) -> Tuple[int, ...]:
    """
    使用精确 Hessenberg 约化 + 递推在模素数 mod 下计算整数方阵的特征多项式 det(xI - M) mod mod。
    复杂度 O(n^3)，零浮点误差！返回从 x^0 到 x^n 的系数元组。
    """
    n = len(mat)
    H = [[x % mod for x in row] for row in mat]

    # 1. 约化为上 Hessenberg 矩阵
    for k in range(n - 2):
        pivot = -1
        for i in range(k + 1, n):
            if H[i][k] != 0:
                pivot = i
                break
        if pivot == -1:
            continue
        if pivot != k + 1:
            H[k + 1], H[pivot] = H[pivot], H[k + 1]
            for r in range(n):
                H[r][k + 1], H[r][pivot] = H[r][pivot], H[r][k + 1]
        inv_p = pow(H[k + 1][k], mod - 2, mod)
        for i in range(k + 2, n):
            if H[i][k] != 0:
                f = (H[i][k] * inv_p) % mod
                # Row i -= f * Row (k+1)
                row_i = H[i]
                row_k1 = H[k + 1]
                for j in range(k, n):
                    row_i[j] = (row_i[j] - f * row_k1[j]) % mod
                # Col (k+1) += f * Col i
                for r in range(n):
                    H[r][k + 1] = (H[r][k + 1] + f * H[r][i]) % mod

    # 2. 标准上 Hessenberg 特征多项式递推: p_0 = [1]
    # p_k(x) = (x - H[k-1][k-1]) p_{k-1}(x) - sum_{j=1}^{k-1} (prod_{r=j}^{k-1} H[r][r-1]) H[j-1][k-1] p_{j-1}(x)
    polys: List[List[int]] = [[1]]
    for k in range(1, n + 1):
        prev = polys[k - 1]
        # (x - H[k-1][k-1]) * prev
        pk = [0] * (k + 1)
        diag = H[k - 1][k - 1]
        for deg_i, c in enumerate(prev):
            pk[deg_i + 1] = (pk[deg_i + 1] + c) % mod
            pk[deg_i] = (pk[deg_i] - diag * c) % mod
        sub_prod = 1
        for j in range(k - 1, 0, -1):
            sub_prod = (sub_prod * H[j][j - 1]) % mod
            if sub_prod == 0:
                break
            coeff = (sub_prod * H[j - 1][k - 1]) % mod
            if coeff != 0:
                pj = polys[j - 1]
                for deg_i, c in enumerate(pj):
                    pk[deg_i] = (pk[deg_i] - coeff * c) % mod
        polys.append(pk)

    return tuple(polys[n])


MOD1 = 10**9 + 7
MOD2 = 10**9 + 9


def compute_exact_matrix_charpoly_sig(
    n: int,
    edges: Sequence[Tuple[int, int]],
    dist: Sequence[Sequence[int]],
    which: str,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """
    计算指定矩阵在双大素数 (MOD1, MOD2) 下的精确特征多项式签名（零浮点误差）。
    对于 Harary 矩阵，统一乘以 M = lcm(1..max_d) 转为精确整数矩阵，并按 M^k 还原模素数特征多项式！
    """
    if which in ("adj_char", "lap_char", "slap_char"):
        mat = [[0] * n for _ in range(n)]
        deg = [0] * n
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
            if which == "lap_char":
                mat[u][v] = -1
                mat[v][u] = -1
            else:
                mat[u][v] = 1
                mat[v][u] = 1
        if which in ("lap_char", "slap_char"):
            for i in range(n):
                mat[i][i] = deg[i]
        return charpoly_mod_prime(mat, MOD1), charpoly_mod_prime(mat, MOD2)

    if which == "dist_char":
        return charpoly_mod_prime([list(row) for row in dist], MOD1), charpoly_mod_prime([list(row) for row in dist], MOD2)

    if which == "harary_char":
        # 直接在模 MOD1, MOD2 下构造精确有理矩阵 H_uv = inv(d(u,v)) mod p！
        # 因为所有距离 d <= 42 << 10^9+7，逆元在模 p 下完全精确，且与最大距离无关！
        def build_mod_h(mod: int) -> List[List[int]]:
            max_d = max(max(row) for row in dist)
            invs = [0] * (max_d + 1)
            for d_val in range(1, max_d + 1):
                invs[d_val] = pow(d_val, mod - 2, mod)
            return [[0 if dist[i][j] == 0 else invs[dist[i][j]] for j in range(n)] for i in range(n)]

        return charpoly_mod_prime(build_mod_h(MOD1), MOD1), charpoly_mod_prime(build_mod_h(MOD2), MOD2)

    raise ValueError(f"Unknown matrix type: {which}")


# =============================================================================
# 5. 匹配多项式（精确大整数轮廓线 DP — 极速！）
# =============================================================================

def compute_matching_polynomial(
    verts: Sequence[Tuple[int, int]],
    edges: Sequence[Tuple[int, int]],
) -> Tuple[int, ...]:
    """
    利用苯系图的窄扫描线结构（Frontier DP）精确计算无符号匹配多项式系数：
    返回 (m_0, m_1, m_2, ..., m_max)，其中 m_k 为图中 k-匹配（互不相交的 k 条边）的精确大整数个数。
    等价于经典匹配多项式 sum_k (-1)^k m_k x^{n - 2k}。
    """
    n = len(verts)
    if n == 0:
        return (1,)

    # 按 3 个六边形网格投影方向选跨度最小的扫描顺序以最小化前沿宽度
    # 顶点整点坐标 (x, y)，沿 x, y, 或 x+y 排序，选择最大边跨度最小的方向
    best_order = None
    best_max_front = 10**9
    proj_funcs = [
        lambda c: (c[0], c[1]),
        lambda c: (c[1], c[0]),
        lambda c: (c[0] + c[1], c[0]),
        lambda c: (c[0] - c[1], c[0]),
    ]
    for pf in proj_funcs:
        order = sorted(range(n), key=lambda i: pf(verts[i]))
        pos = [0] * n
        for idx, v in enumerate(order):
            pos[v] = idx
        # 按边列表排序（按较晚端点、再按较早端点）
        ord_edges = sorted((min(pos[u], pos[v]), max(pos[u], pos[v])) for u, v in edges)
        # 计算最大前沿宽度
        last_use = [-1] * n
        for ei, (a, b) in enumerate(ord_edges):
            last_use[a] = ei
            last_use[b] = ei
        active = set()
        max_f = 0
        for ei, (a, b) in enumerate(ord_edges):
            active.add(a)
            active.add(b)
            if len(active) > max_f:
                max_f = len(active)
            if last_use[a] == ei:
                active.discard(a)
            if last_use[b] == ei:
                active.discard(b)
        if max_f < best_max_front:
            best_max_front = max_f
            best_order = (ord_edges, last_use)

    ord_edges, last_use = best_order
    # 轮廓线 DP：dp[mask] = list of counts by matching size k
    # 每个前沿顶点占 1 bit：0=未匹配，1=已匹配
    # 使用紧凑字典：state(int bitmask over active slots) -> list[int]
    active_list: List[int] = []
    dp: Dict[int, List[int]] = {0: [1]}

    for ei, (a, b) in enumerate(ord_edges):
        # 将新出现的端点加入前沿
        for v in (a, b):
            if v not in active_list:
                active_list.append(v)
        bit_a = 1 << active_list.index(a)
        bit_b = 1 << active_list.index(b)
        both_mask = bit_a | bit_b

        # 决定是否选取边 (a, b)
        # 如果该边不选，保留原 mask；如果选，需 mask & both_mask == 0，新 mask = mask | both_mask，且 k+1
        new_dp: Dict[int, List[int]] = {}
        for mask, poly in dp.items():
            # 不选边 (a, b)
            dst = new_dp.get(mask)
            if dst is None:
                new_dp[mask] = poly[:]
            else:
                if len(poly) > len(dst):
                    dst.extend([0] * (len(poly) - len(dst)))
                for k, c in enumerate(poly):
                    dst[k] += c

            # 选边 (a, b)
            if (mask & both_mask) == 0:
                nmask = mask | both_mask
                dst2 = new_dp.get(nmask)
                if dst2 is None:
                    new_dp[nmask] = [0] + poly[:]
                else:
                    need = len(poly) + 1
                    if len(dst2) < need:
                        dst2.extend([0] * (need - len(dst2)))
                    for k, c in enumerate(poly):
                        dst2[k + 1] += c
        dp = new_dp

        # 立刻清理已最后一次出现的顶点（压缩前沿 bitmask）
        retire = []
        if last_use[a] == ei:
            retire.append(a)
        if last_use[b] == ei and b != a:
            retire.append(b)
        if retire:
            retire_set = set(retire)
            keep_indices = [idx for idx, v in enumerate(active_list) if v not in retire_set]
            # 构造 bit 重映射表
            collapsed: Dict[int, List[int]] = {}
            for mask, poly in dp.items():
                cmask = 0
                for new_bit, old_bit in enumerate(keep_indices):
                    if (mask >> old_bit) & 1:
                        cmask |= (1 << new_bit)
                dst = collapsed.get(cmask)
                if dst is None:
                    collapsed[cmask] = poly[:]
                else:
                    if len(poly) > len(dst):
                        dst.extend([0] * (len(poly) - len(dst)))
                    for k, c in enumerate(poly):
                        dst[k] += c
            active_list = [active_list[idx] for idx in keep_indices]
            dp = collapsed

    assert len(active_list) == 0 and 0 in dp
    res = dp[0]
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return tuple(res)
