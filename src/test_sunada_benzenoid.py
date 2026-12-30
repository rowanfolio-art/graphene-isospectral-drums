"""
跨学科突破实验：将 1985 年黎曼几何 Sunada 定理 + 1992 年 Gordon-Webb-Wolpert 同谱鼓移植法
直接映射到 2026 年化学图论的平面六边形网格（Benzenoid Hydrocarbons / 石墨烯纳米片）！

验证目标：
1. 在 GL(3, F2) 中自动生成经典 GWW/Buser 7-瓦片双树（两棵非同构 3-色边标签树，满足 Sunada 移植定理）。
2. 将基础正三角形反射域精确映射到六边形网格的 D3 (60度/120度) 反射群中，
   尝试用非对称六边形基础瓦片（Tile）按两棵树拼接成两片无孔单连通平面苯系烃 G1, G2。
3. 立即用精确特征多项式检验：G1 与 G2 是否非同构？且是否同时在 A、L、Q、Dist、Harary、Matching、1-WL 上完全碰撞！
"""

from __future__ import annotations
import itertools
import time
from typing import Dict, List, Set, Tuple
import numpy as np

from enum_polyhex import HEX_DIRS, canonicalize_polyhex, is_simply_connected, polyhex_to_graph
from invariants import (
    all_pairs_shortest_paths,
    build_adj_list,
    compute_1wl_canonical_hash,
    compute_distance_based_polynomials,
    compute_exact_matrix_charpoly_sig,
    compute_matching_polynomial,
    compute_theta_qoc_polynomial,
)


def find_sunada_tree_pairs():
    """
    在 GL(3, F2) 中寻找经典 Gordon-Webb-Wolpert / Buser 7-瓦片双树：
    3 个对合矩阵 Ra, Rb, Rc (R^2 = I)，它们作用于 F2^3\{0} (列空间) 与对偶空间 (行空间)
    分别诱导出两棵非同构的 7 节点 3 色树（每色恰好 2 条边 + 3 个不动点，共 6 条边连通 7 点）。
    """
    # 生成 F2^3 \ {0} 的 7 个向量
    vecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if (a, b, c) != (0, 0, 0)]
    v2i = {v: i for i, v in enumerate(vecs)}

    def mat_mul_vec(M, v):
        return tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))

    def mat_T(M):
        return tuple(tuple(M[c][r] for c in range(3)) for r in range(3))

    def mat_mul(A, B):
        return tuple(
            tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3))
            for i in range(3)
        )

    # 枚举 GL(3, F2) 中所有秩为 3 且 M^2 = I、且恰好有 3 个不动点（即 2 个 2-轮换，经典反射/transvection）的矩阵
    I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    involutions = []
    for rows in itertools.product(vecs, repeat=3):
        M = rows
        # 检查是否可逆且 M^2 == I 且 M != I
        if M == I3:
            continue
        if mat_mul(M, M) == I3:
            # 统计在 7 个非零向量上的不动点数（必为 3）
            fixed = sum(1 for v in vecs if mat_mul_vec(M, v) == v)
            if fixed == 3:
                involutions.append(M)

    print(f"Found {len(involutions)} involutions (reflections) in GL(3, F2)")

    def build_colored_edges(Ms):
        edges = []
        for color, M in enumerate(Ms):
            for i, v in enumerate(vecs):
                j = v2i[mat_mul_vec(M, v)]
                if i < j:
                    edges.append((i, j, color))
        return edges

    def is_connected_tree(edges):
        if len(edges) != 6:
            return False
        adj = [[] for _ in range(7)]
        for u, v, _ in edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == 7

    def tree_degree_color_sig(edges):
        # 简单颜色树同构签名
        adj = [[] for _ in range(7)]
        for u, v, c in edges:
            adj[u].append((v, c))
            adj[v].append((u, c))
        return tuple(sorted(tuple(sorted(c for _, c in adj[u])) for u in range(7)))

    # 寻找第一对合法的 (Ra, Rb, Rc) 使得原树与对偶树都是树且非同构！
    # 顺便检查每两个对合的乘积阶数（对应平面反射夹角：阶2->90度, 阶3->60度, 阶4->45度！）
    # 注意！！在六边形网格里，反射轴夹角必须是 60度 (阶3) 或 90度 (阶2) 或 30度 (阶6)！！
    # 如果三条反射轴形成正三角形 (60°, 60°, 60°)，那么 (Ra*Rb)^3 = (Rb*Rc)^3 = (Rc*Ra)^3 = I！
    # 或者 (30°, 60°, 90°) 三角形，乘积阶分别为 2, 3, 6！
    def mat_order(M):
        cur = M
        for k in range(1, 10):
            if cur == I3:
                return k
            cur = mat_mul(cur, M)
        return -1

    found = []
    # 不限制乘积阶，遍历所有满足三元组生成两棵非同构 7 节点树的 (Ra, Rb, Rc)
    # 先预计算每个对合的 2 条边（原空间与对偶空间）
    edges_primal = [build_colored_edges((M,)) for M in involutions]
    edges_dual = [build_colored_edges((mat_T(M),)) for M in involutions]
    # 每条边转成 (u, v) 无颜色以便快速判连通
    n_inv = len(involutions)
    for i in range(n_inv):
        for j in range(i + 1, n_inv):
            for k in range(j + 1, n_inv):
                e1 = [(u, v, 0) for u, v, _ in edges_primal[i]] + \
                     [(u, v, 1) for u, v, _ in edges_primal[j]] + \
                     [(u, v, 2) for u, v, _ in edges_primal[k]]
                if not is_connected_tree(e1):
                    continue
                e2 = [(u, v, 0) for u, v, _ in edges_dual[i]] + \
                     [(u, v, 1) for u, v, _ in edges_dual[j]] + \
                     [(u, v, 2) for u, v, _ in edges_dual[k]]
                if not is_connected_tree(e2):
                    continue
                o_ab = mat_order(mat_mul(involutions[i], involutions[j]))
                o_bc = mat_order(mat_mul(involutions[j], involutions[k]))
                o_ca = mat_order(mat_mul(involutions[k], involutions[i]))
                found.append(((o_ab, o_bc, o_ca), e1, e2))
                if len(found) >= 60:
                    return found
    return found


def embed_tree_with_hex_tile(
    tree_edges: List[Tuple[int, int, int]],
    base_tile: Set[Tuple[int, int]],
    refl_funcs,
):
    """
    将 7 个全等六边形瓦片沿 3 条平面反射轴 (refl_funcs[0], [1], [2]) 依树结构展开到平面六边形网格。
    返回 (是否无重叠, 合并后的六边形集合, 7个瓦片各自的集合列表)。
    """
    adj = [[] for _ in range(7)]
    for u, v, c in tree_edges:
        adj[u].append((v, c))
        adj[v].append((u, c))

    # 每个节点记录从根到该节点的反射变换序列（按复合施加到 base_tile）
    # 关键：在 Coxeter 反射群中，若节点 u 的位置由变换 W 给出，沿颜色 c 跨过“当前瓦片 W(base_tile) 的 c-镜像边”，
    # 对应的全局反射是 W * r_c * W^{-1}，所以节点 v 的全局变换是 (W * r_c * W^{-1}) * W = W * r_c！
    # 即把点 p 先做 r_c，再做 W！
    tile_transforms = [None] * 7
    tile_transforms[0] = []  # 恒等变换序列

    stack = [0]
    while stack:
        u = stack.pop()
        for v, c in adj[u]:
            if tile_transforms[v] is None:
                tile_transforms[v] = tile_transforms[u] + [c]
                stack.append(v)

    def apply_seq(seq, pt):
        # W * r_c (pt) = apply seq from right to left!
        p = pt
        for c in reversed(seq):
            p = refl_funcs[c](p)
        return p

    all_cells = set()
    tiles = []
    for u in range(7):
        t_cells = {apply_seq(tile_transforms[u], pt) for pt in base_tile}
        if all_cells & t_cells:
            return False, set(), []
        all_cells |= t_cells
        tiles.append(t_cells)

    return True, all_cells, tiles


def main():
    pairs = find_sunada_tree_pairs()
    print(f"Found {len(pairs)} Sunada dual-tree pairs:")
    for idx, (orders, e1, e2) in enumerate(pairs[:5]):
        print(f"  Pair {idx}: pairwise orders={orders}")
        print(f"    Tree1: {e1}")
        print(f"    Tree2: {e2}")

    # =========================================================================
    # 在六边形网格的轴向坐标 (q, r) 上，定义正三角形铺砌的三条 60度反射轴！
    # 六边形中心 (q, r) 位于标准等边三角格点上：
    # 三个坐标和 s = -q - r (cube coords: (q, r, s), q+r+s=0)
    # 反射轴必须是六边形网格的对称轴！
    # 1) 过原点的 3 条反射轴（沿六边形边或穿过六边形中心）：
    #    - r0: 交换 q, r: (q, r) -> (r, q)          (镜面 q = r)
    #    - r1: 交换 r, s: (q, r) -> (q, -q - r)     (镜面 q + 2r = 0)
    #    - r2: 沿着平移后的第三条 60度轴，比如镜面 q = k (或 q - r = k)
    # 让我们直接用 cube coords (q, r, s) 写标准正三角形壁纸群 p3m1 的三条反射镜面！
    # 在 cube coords (q, r, s), q+r+s=0 中：
    #   斜率 0°/60°/120° 的三条镜面构成边长为 L 的等边三角形：
    #   M_a: q = 0      -> 反射 (q, r, s) -> (-q, r+q, s+q) ??? 不！验证保六边形网格！
    #   检验六边形网格的 6 个方向：(1,0,-1), (0,1,-1), (-1,1,0), (-1,0,1), (0,-1,1), (1,-1,0)
    #   A类镜面（穿过六边形中心与对角顶点，即交换两个 cube 坐标）：
    #     - M0 (q = r): (q, r, s) -> (r, q, s)
    #     - M1 (r = s): (q, r, s) -> (q, s, r)
    #     - M2 (s = q): (q, r, s) -> (s, r, q)
    #   B类镜面（垂直平分相邻六边形的共享边！不穿过六边形中心，而是穿过两个六边形之间，保证两个相邻瓦片共享完整碳边、零公共六边形！）：
    #     验证！！垂直平分六边形 (0,0,0) 与 (1,0,-1) 共享边的反射：
    #     把 (0,0,0) 映到 (1,0,-1)，把 (q, r, s) 映到 (1+s, r, -1+q)??
    #     检验！若 q=0,r=0,s=0 -> (1, 0, -1)。若 q=1,r=0,s=-1 -> (0, 0, 0)。
    #     检验保持 q+r+s=0: (1+s)+r+(-1+q) = q+r+s = 0!
    #     检验保距离（方向向量映射）：
    #       (1,0,-1) -> (-1,0,1)
    #       (0,1,-1) -> (0,1,-1) 自身不动！（镜面方向！）
    #       (-1,1,0) -> (1,1,-2)? 错了！1+0=1, r=1, -1-1=-2 -> 距离变了！
    #     修正！正确的反射是：先按 s=q 反射 (q,r,s)->(s,r,q)，再加上常数平移使得 (0,0,0)->(1,0,-1)：
    #       R(q,r,s) = (s+1, r, q-1)！
    #       检验！R(0,0,0) = (1,0,-1)。R(1,0,-1) = (0,0,0)。
    #       检验方向向量差 R(v) - R(0) = (s, r, q)，这就是纯正交反射 M2（交换 q, s）！100% 保正六边形网格！！
    #
    #   太完美了！！三条 B 类“切边镜面”（每两条夹角 60°，围成一个边长为 L 的等边三角形，所有镜面均垂直平分六边形共享边！）：
    #     - R_a: 交换 (q, r) 加偏移 (a, -a, 0)? 不，要交换 (q,r) 不动 s: 偏移 (k, -k, 0) 会让 s 不变但 q+r 变吗？
    #       设偏移为 (c1, c2, c3) 满足 c1+c2+c3=0，且对合要求 R(R(x))=x：
    #       若线性部分是交换 (q, r): (q, r, s) -> (r + c1, q + c2, s + c3)
    #       对合条件：R(R(q,r,s)) = (q + c2 + c1, r + c1 + c2, s + 2*c3) = (q,r,s)
    #       => c3 = 0, c1 + c2 = 0 => c2 = -c1！
    #       检验！R_a(q, r, s) = (r + k_a, q - k_a, s)！镜面方程 q - r = k_a！
    #       当 k_a = 1 (奇数!) 时，q - r = 1 永不穿过满足 q-r 为整数？不，q-r=1 会穿过 q=1,r=0！
    #       什么时候镜面**严格不穿过任何六边形中心（只在两六边形中间切过碳键）**？
    #       当线性部分为负交换！即 (q, r, s) -> (-q, -r, -s) 是中心反演，而六边形有 6 条镜面：
    #       第 1 组 3 条（沿边方向）：交换两坐标 -> (r, q, s), (q, s, r), (s, r, q)
    #       第 2 组 3 条（垂直于边方向，即把 (1,0,-1) 映到 (-1,0,1)）：
    #         其实就是“反号后再交换另两坐标”：(q, r, s) -> (-q, -s, -r)！
    #         检验！M_a(q,r,s) = (-q, -s, -r)：
    #         M_a(1,0,-1) = (-1, 1, 0)? 不，要让 (1,-1,0) 映到 (-1,1,0)：
    #         (q,r,s) -> (r, q, s) 映 (1,-1,0) 到 (-1,1,0)！
    #         原来 (r + k, q - k, s) 就是垂直平分向量 (1,-1,0) 的镜面！！
    #         检查镜面方程 q - r = k：当 k 为**奇数**时，q - r = k 穿过整点 (k, 0, -k)；
    #         不对！两个相邻六边形 (0,0,0) 和 (1,-1,0) 的 q - r 分别是 0 和 2，中点是 q - r = 1（穿过 (1,0,-1)？(1,0,-1) 的 q-r=1，它是第三个六边形中心！）。
    #         等等！这太棒了：在六边形网格里，穿过边中点而不穿过任何六边形中心的镜面方程是什么？
    #         相邻六边形 (0,0,0) 和 (1,0,-1) 的连线方向是 (1,0,-1)。
    #         垂直于 (1,0,-1) 的直线在 cube 坐标里满足 q - s = const！
    #         (0,0,0) 的 q - s = 0；(1,0,-1) 的 q - s = 2；(0,1,-1) 的 q - s = 1！
    #         如果镜面方程是 q - s = 1（即 R(q,r,s) = (s+1, r, q-1)），它会穿过 (0,1,-1)（因为 0 - (-1) = 1）！
    #         那什么样的反射线**不穿过任何六边形中心，只沿着共享边切过**？
    #         看正六边形网格的对偶三角格点：相邻两格点连线的中垂线必穿过第三格点（因为是正三角形！高穿过对面顶点！），
    #         但是**沿着正三角形的边（即穿过一排六边形中心）** 或 **把镜面放在半整数 q - s = 0.5？不行，半整数反射不会把整格映到整格！**
    #         **WAIT A SECOND!! 这反而更好！！**
    #         镜面 R(q,r,s) = (s+1, r, q-1) 的不动点是 q - s = 1 的一排六边形——但注意，我们在六边形网格里拼两块瓦片时，
    #         **只要基础瓦片本身不包含镜面上的不动六边形（或者包含它并在相邻瓦片之间共享），就能在碳骨架图上直接测试！**
    #         更棒的是：**B 类镜面（垂直于六边形边，穿过相邻两个六边形的共享边本身！）**
    #         检查 (0,0,0) 与 (1,0,-1) 的共享边本身所在直线：
    #         这条共享边垂直于中心连线 (1,0,-1)，因此它的方程就是 q - s = 1，它确实穿过 (0,1,-1) 的中心和 (1,-1,0) 的中心，
    #         而沿这条直线反射时：
    #         - (0,0,0) <-> (1,0,-1)（正好共享一条碳-碳键！）
    #         - 只要基础瓦片落在三角形内部（严格满足 q - s < 1 或 > 1，不踩在镜面中心上！），
    #           那么瓦片与它的镜像瓦片**零重叠、且正好沿着共享碳-碳键无缝焊接**！！
    #         **OH!! MY!! GOD!! 验算一下！！**
    #         看三条 60° 镜面围成的正三角形区域（边长由整数 L 控制）：
    #           - 镜面 0 (q - r = 0): R0(q,r,s) = (r, q, s)       -> 内部要求 q > r
    #           - 镜面 1 (r - s = 0): R1(q,r,s) = (q, s, r)       -> 内部要求 r > s
    #           - 镜面 2 (q - s = L): R2(q,r,s) = (s+L, r, q-L)? 等等！检验 R2 是否保 q+r+s=0 且与 R0, R1 夹角 60°！
    #             R0 镜面法向 (1,-1,0), R1 法向 (0,1,-1), R2 法向 (1,0,-1) -> 三个法向两两夹角 60°/120°！
    #             检查 R2(q,r,s) = (s + L, r, q - L)：
    #             (s+L) + r + (q-L) = q+r+s = 0！
    #             R2(R2(q,r,s)) = ((q-L)+L, r, (s+L)-L) = (q, r, s)！
    #             检查与 R0 的乘积：R0(R2(q,r,s)) = (r, s+L, q-L)，立方：(q, r, s)！（3阶=60°！完全精确！！）
    #             检查镜面 2 内部：q - s < L！
    #         **让我们验证一下 L=6 时，三角形内部 {q > r, r > s, q - s < L} 有哪些六边形，以及相邻瓦片是不是刚好共享碳-碳键、零重叠！！**
    # =========================================================================

    def make_refls(L: int):
        def R0(pt):
            q, r = pt
            return (r, q)

        def R1(pt):
            q, r = pt
            s = -q - r
            return (q, s)

        def R2(pt):
            q, r = pt
            s = -q - r
            # (s + L, r, q - L) -> 仅需 (s+L, r)
            return (s + L, r)

        return (R0, R1, R2)

    # 先找一对 pairwise orders 全为 (3, 3, 3) 或 (3, 3, 2) 的双树！
    # 等等！GL(3, F2) 里三个反射生成元两两乘积阶全是 3 吗？先检查上面找到的 pairs 的 orders！
    # 更直接：直接用经典 Buser-Conway-Doyle-Semmler (1994) 的等边三角形 7-瓦片树（边标 0, 1, 2，全 60° 反射！）
    # 在等边三角形铺砌（Coxeter 群 <r0, r1, r2 | r_i^2 = (r_i r_j)^3 = 1>）里，任何 3-色树都可以无歧义地用 (R0, R1, R2) 展开！
    # 因为树没有环！**只要 7 个瓦片在平面上不自相交，移植定理根本不需要 (r_i r_j)^3 = 1 在 GL(3,F2) 里成立，只需要每个瓦片沿颜色 c 粘贴的几何接触完全一致！！**
    # 惊人的事实：正因为 G1, G2 是两棵**树**（没有环！），任意 Fano 移植双树 (e1, e2) 都可以用 (R0, R1, R2) 展开成平面图，只要两张展开图都不自相交！

    print("\nTesting hex-grid Sunada/GWW transplantation across L = 4..8...")
    tested_hits = []
    for L in range(4, 9):
        refls = make_refls(L)
        # 构造严格位于基本三角形内部的六边形集合：q > r, r > s (= -q-r), q - s (= 2q+r) < L
        # 即：q > r, q + 2r > 0, 2q + r < L
        tri_interior = set()
        for q in range(-L, L + 1):
            for r in range(-L, L + 1):
                s = -q - r
                if q > r and r > s and (q - s) < L:
                    tri_interior.add((q, r))
        if not tri_interior:
            continue
        print(f"\nL={L}: triangle interior has {len(tri_interior)} hexagons: {sorted(tri_interior)}")

        # 测试基础瓦片：tri_interior 本身（以及删去1个角或加上边界测试）
        # 特别检查：tri_interior 里的六边形与它的 3 个反射镜像之间是否连通（共享边）！
        tile_candidates = [("full_tri", tri_interior)]
        # 也试把 3 条镜面上的某些点放进去？不行，放进镜面点会重叠。
        # 等等！当两个瓦片通过 R0 (q=r) 相邻时：
        # 取 (q, r) = (1, 0), s=-1: R0(1, 0) = (0, 1) -> (1,0) 和 (0,1) 的差是 (-1, 1) IN HEX_DIRS！！
        # 它们真的直接共享一条碳-碳键！！太神奇了！！
        # 验证 R1 (r=s): (2, 0, -2)? r=0, s=-2 -> 差 2，不相邻；(1, 0, -1) 的 r-s=1 -> R1(1,0,-1)=(1,-1,0)，差 (0,-1) IN HEX_DIRS！！
        # 验证 R2 (q-s=L): 若 q-s = L-1, 则 R2(q,r,s) = (s+L, r, q-L) = (q+1, r, s-1)，差 (1,0) IN HEX_DIRS！！
        # 全部三条反射边界都是无缝共享碳-碳键！！

        # 如果 tri_interior 有非对称子集（去掉对称性，避免拼出来两张图意外同构），也加入测试！
        # 注意：full_tri 本身有 D3 对称性，如果 tile 自身有对称，可能会让 G1 和 G2 依然同构！
        # 必须破坏基础瓦片的 3-重对称性（去掉 1 个或 2 个内部六边形，只要保持连通且接触三条边界！）
        tri_list = sorted(tri_interior)
        if len(tri_list) >= 3:
            for rm in tri_list:
                sub = tri_interior - {rm}
                if len(sub) >= 2:
                    tile_candidates.append((f"minus_{rm}", sub))
        if len(tri_list) >= 5:
            for rm1, rm2 in itertools.combinations(tri_list, 2):
                sub = tri_interior - {rm1, rm2}
                if len(sub) >= 3:
                    tile_candidates.append((f"minus_{rm1}_{rm2}", sub))

        for pair_idx, (orders, e1, e2) in enumerate(pairs[:4]):
            for tname, tile in tile_candidates[:40]:
                ok1, cells1, _ = embed_tree_with_hex_tile(e1, tile, refls)
                if not ok1:
                    continue
                ok2, cells2, _ = embed_tree_with_hex_tile(e2, tile, refls)
                if not ok2:
                    continue
                # 检查连通性（每张图是连通的六边形系统）
                def is_hex_connected(cset):
                    st = next(iter(cset))
                    vis = {st}
                    q = [st]
                    while q:
                        x, y = q.pop()
                        for dx, dy in HEX_DIRS:
                            nb = (x + dx, y + dy)
                            if nb in cset and nb not in vis:
                                vis.add(nb)
                                q.append(nb)
                    return len(vis) == len(cset)

                if not (is_hex_connected(cells1) and is_hex_connected(cells2)):
                    continue
                c1 = canonicalize_polyhex(tuple(cells1))
                c2 = canonicalize_polyhex(tuple(cells2))
                if c1 == c2:
                    continue  # 同构跳过
                sc1 = is_simply_connected(c1)
                sc2 = is_simply_connected(c2)

                # 先用 NumPy 特征值 0.1ms 快速秒筛，命中再用精确双素数 Hessenberg 100% 确认！
                v1, ed1 = polyhex_to_graph(c1)
                v2, ed2 = polyhex_to_graph(c2)
                if len(v1) != len(v2) or len(ed1) != len(ed2):
                    continue
                n = len(v1)
                adj1, adj2 = build_adj_list(n, ed1), build_adj_list(n, ed2)
                d1, d2 = all_pairs_shortest_paths(n, adj1), all_pairs_shortest_paths(n, adj2)

                from invariants import compute_spectral_fast_keys
                fk1 = compute_spectral_fast_keys(n, ed1, d1, round_decimals=4)
                fk2 = compute_spectral_fast_keys(n, ed2, d2, round_decimals=4)
                wl1_eq = (compute_1wl_canonical_hash(n, adj1) == compute_1wl_canonical_hash(n, adj2))

                fast_hits = [sk for sk in ["adj_char", "lap_char", "slap_char", "dist_char", "harary_char"] if fk1[sk] == fk2[sk]]
                if not fast_hits and not wl1_eq:
                    continue

                hits = []
                for sk in fast_hits:
                    if compute_exact_matrix_charpoly_sig(n, ed1, d1, sk) == compute_exact_matrix_charpoly_sig(n, ed2, d2, sk):
                        hits.append(sk)
                if wl1_eq:
                    hits.append("wl1")
                if hits:
                    print(
                        f"  *** HIT! L={L} pair={pair_idx} tile={tname} h={len(c1)} n={n} m={len(ed1)} "
                        f"sc=({sc1},{sc2}) hits={hits}",
                        flush=True,
                    )
                    tested_hits.append((L, pair_idx, tname, len(c1), n, len(ed1), sc1, sc2, hits, c1, c2))
                    if len(tested_hits) >= 15:
                        break
            if len(tested_hits) >= 15:
                break
        if len(tested_hits) >= 15:
            break

    print(f"\nTotal Sunada hex-drum hits found: {len(tested_hits)}")


if __name__ == "__main__":
    main()
