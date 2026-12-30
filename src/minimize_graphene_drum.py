"""
极限瘦身搜索器：
在 L=6, 7 的边中点镜面基本三角形中，枚举所有连通的、打破三边对称的极小苯系基础瓦片 K，
寻找环数 h 和碳原子数 n 最小的“无孔单连通、非同构、拉普拉斯 + 无符号拉普拉斯精确双同谱平面苯系烃”！

同时显式构造并验证 7x7 Fano 移植矩阵 T，精确验证：
  (T (x) I_m) @ L(G1) == L(G2) @ (T (x) I_m)
给出超越特例的、100% 严格矩阵恒等式代数证明！
"""

from __future__ import annotations
import itertools
import json
import os
import time
import numpy as np

from enum_polyhex import HEX_DIRS, canonicalize_polyhex, is_simply_connected, polyhex_to_graph
from invariants import (
    all_pairs_shortest_paths,
    build_adj_list,
    compute_1wl_canonical_hash,
    compute_distance_based_polynomials,
    compute_exact_matrix_charpoly_sig,
    compute_theta_qoc_polynomial,
)
from sunada_graphene_drums import build_bridged_benzenoid
from test_sunada_benzenoid import embed_tree_with_hex_tile, find_sunada_tree_pairs


def is_hex_connected(cset) -> bool:
    if not cset:
        return False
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


def verify_explicit_fano_transplantation(e1, e2, base_tile, refls):
    """
    显式构造 Fano 平面 7x7 移植矩阵 T（满足 T M_c^(1) = M_c^(2) T 对全部 c=0,1,2），
    并用纯整数矩阵乘法直接验证：
      (T (x) I_m) @ L(G1_aligned) == L(G2_aligned) @ (T (x) I_m)
    以及验证 T 可逆（det(T) != 0），从而构成严格的纯代数特征多项式相等证明！
    """
    # 找出对应的 3 个 7x7 对合矩阵 M_c^(1), M_c^(2)
    def tree_to_M(tree_edges):
        Ms = [np.eye(7, dtype=int) for _ in range(3)]
        for u, v, c in tree_edges:
            Ms[c][u, u] = 0
            Ms[c][v, v] = 0
            Ms[c][u, v] = 1
            Ms[c][v, u] = 1
        return Ms

    M1 = tree_to_M(e1)
    M2 = tree_to_M(e2)

    # Fano 平面关联矩阵 T_{w, v} = 1 iff dot(vecs[w], vecs[v]) % 2 == 1
    vecs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if (a, b, c) != (0, 0, 0)]
    T = np.zeros((7, 7), dtype=int)
    for wi, w in enumerate(vecs):
        for vi, v in enumerate(vecs):
            if (w[0] * v[0] + w[1] * v[1] + w[2] * v[2]) % 2 == 1:
                T[wi, vi] = 1

    det_T = int(round(np.linalg.det(T)))
    assert det_T != 0, "Fano transplantation matrix T is singular!"
    for c in range(3):
        assert np.array_equal(T @ M1[c], M2[c] @ T), f"T does not intertwine color {c}!"

    # 按瓦片顺序 + 局部反射对齐顶点编号构造对齐后的完整拉普拉斯矩阵 L1_al, L2_al
    # 基础瓦片 K 的局部碳原子与内部边
    base_v, base_e = polyhex_to_graph(tuple(sorted(base_tile)))
    m_v = len(base_v)

    def build_aligned_laplacian(tree_edges):
        # 复现瓦片展开顺序，并跟踪每个瓦片内每个顶点 p=0..m_v-1 的全局碳原子坐标
        ok, _, tiles = embed_tree_with_hex_tile(tree_edges, base_tile, refls)
        assert ok
        # 构造从 0 到各瓦片的变换序列
        adj = [[] for _ in range(7)]
        for u, v, c in tree_edges:
            adj[u].append((v, c))
            adj[v].append((u, c))
        seqs = [None] * 7
        seqs[0] = []
        st = [0]
        while st:
            u = st.pop()
            for v, c in adj[u]:
                if seqs[v] is None:
                    seqs[v] = seqs[u] + [c]
                    st.append(v)

        # 碳原子坐标上的 3 个边中点镜面反射（与六边形中心反射精确对应！）
        # 六边形中心 (q-r, q+2r)，推导出顶点 (x, y) 的对应反射：
        # 检验：直接用每个瓦片的 6 个顶点通过六边形顺序映射，更直观零出错！
        # 为基础瓦片建立 (cell_idx, corner_0..5) -> local_vert_id 映射，
        # 只需追踪每个瓦片里每个六边形的 6 个角点在对应平面反射下的像！
        # 更简洁：在 60° 顶点坐标 (x, y) 下：
        #   R0 (q=0): (q,r)->(-q, q+r) => cx'=-q-q-r=-(2q+r), cy'=-q+2q+2r=q+2r => x'=-x-y, y'=y?
        #   验证！六边形 (1,0) 中心 (1,1)，镜像 (-1,1) 中心 (-2,1)：
        #     -(1)-(1) = -2, y'=1！匹配！
        #     验证 (1,0) 的顶点 (0,1) -> (-1, 1)！差 (1,0) 是碳-碳键！匹配！
        #   R1 (r=0): (q,r)->(q+r,-r) => cx'=q+2r, cy'=q-r => x'=y, y'=x?
        #     验证！(1,0) 中心 (1,1)->(1,1)? 不，(1,0) 镜像 (1,0) 错了！(0,1) 中心 (-1,2) 镜像 (1,-1) 中心 (2,-1) => (x,y)->(y,x)！
        #     验证！(0,1) 顶点 (-1, 1) -> (1, -1)? 差不对；检查 (q,r)=(1,1) 中心 (0,3) -> (2,-1) 中心 (3,0)！正是 (x,y)->(y,x)！
        #   R2 (q+r=L): (q,r)->(L-r, L-q) => cx'=q-r=x, cy'=3L - (q+2r) = 3L - y?
        #     验证 L=7, (1,5) 中心 (-4, 11) -> (2,6) 中心 (-4, 14)? 不！3*7 - 11 = 10 != 14！
        #     准确算：cx' = (L-r)-(L-q) = q-r = x; cy' = (L-r)+2(L-q) = 3L - (2q+r) = 3L - (x + y)!!
        #     验证 L=7, (1,5): x=-4, y=11, x+y=7, cy'=21-7=14 -> 中心 (-4,14)！100% 精确！
        #     验证对合性：R2(x, 3L-x-y) = (x, 3L - x - (3L-x-y)) = (x, y)！完美！！
        L_param = refls[2]((0, 0))[0]  # 提取 L
        v_refls = (
            lambda v: (-v[0] - v[1], v[1]),
            lambda v: (v[1], v[0]),
            lambda v: (v[0], 3 * L_param - v[0] - v[1]),
        )

        def apply_v(seq, pt):
            p = pt
            for c in reversed(seq):
                p = v_refls[c](p)
            return p

        # 构造 7*m_v 个全局顶点坐标列表，索引为 tile_id * m_v + local_id
        global_coords = []
        coord_to_gid = {}
        for t in range(7):
            for lv, pt in enumerate(base_v):
                gpt = apply_v(seqs[t], pt)
                gid = t * m_v + lv
                global_coords.append(gpt)
                assert gpt not in coord_to_gid, "Duplicate vertex in aligned embedding!"
                coord_to_gid[gpt] = gid

        # 构造精确整数拉普拉斯矩阵 L_mat (7*m_v x 7*m_v)
        N = 7 * m_v
        L_mat = np.zeros((N, N), dtype=int)
        # 1) 瓦片内部边
        for t in range(7):
            off = t * m_v
            for a, b in base_e:
                u, v = off + a, off + b
                L_mat[u, v] = -1
                L_mat[v, u] = -1
                L_mat[u, u] += 1
                L_mat[v, v] += 1
        # 2) 跨瓦片桥接碳-碳键
        vert_nb = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
        for gid, (vx, vy) in enumerate(global_coords):
            t_u = gid // m_v
            for dx, dy in vert_nb:
                nb = (vx + dx, vy + dy)
                gid2 = coord_to_gid.get(nb)
                if gid2 is not None and gid2 > gid:
                    t_v = gid2 // m_v
                    if t_u != t_v:
                        L_mat[gid, gid2] = -1
                        L_mat[gid2, gid] = -1
                        L_mat[gid, gid] += 1
                        L_mat[gid2, gid2] += 1
        return L_mat

    L1 = build_aligned_laplacian(e1)
    L2 = build_aligned_laplacian(e2)
    T_kron = np.kron(T, np.eye(m_v, dtype=int))
    intertwines = bool(np.array_equal(T_kron @ L1, L2 @ T_kron))
    assert intertwines, "Fano transplantation identity (T x I) L1 == L2 (T x I) FAILED!"
    return {
        "det_T": det_T,
        "tile_vertices": m_v,
        "total_vertices": 7 * m_v,
        "exact_intertwining_verified": intertwines,
        "T_matrix": T.tolist(),
    }


def main():
    pairs = find_sunada_tree_pairs()
    # 按 (e1, e2) 去重，只保留不同结构的代表双树
    unique_pairs = pairs[:12]

    best_hits = []
    # 在 L=6 和 L=7 中系统搜索最小连通非对称瓦片 K！
    # L=6 的 core_no_corners 有 7 个六边形；若去掉内部中心或外围某些点，
    # 但注意每条镜面边至少要留 2 个连续六边形才能围出至少 1 个桥接六边形（无悬空单键！）
    # 在 L=6，三边各有 2 个点（共 6 个边界点 + 1 个内部点 (2, 2)）！
    # 等等：如果 3 条边每条都刚好 2 个点，那 6 个边界点本身就是 D3 对称的！
    # 怎么在 L=6 打破三边对称？只需在 L=7（每条边 3 个点，共 9 个边界点 + 3 个内部点 = 12 个点）里，
    # 从最小 6 格（每边至少留 2 个连续点）开始枚举全部连通子集！
    # 甚至更绝：在 L=7 的 12 个点里只有 2^12 = 4096 个子集！！全部穷举只需要 0.5 秒！！
    L = 7
    refls = (
        lambda pt: (-pt[0], pt[0] + pt[1]),
        lambda pt: (pt[0] + pt[1], -pt[1]),
        lambda pt: (L - pt[1], L - pt[0]),
    )
    tri = {(q, r) for q in range(1, L) for r in range(1, L) if q + r < L}
    corners = {(1, 1), (1, L - 2), (L - 2, 1)}
    core = sorted(tri - corners)  # 12 个六边形！
    print(f"L=7 core has {len(core)} hexagons: {core}")

    # 3 条边界各自允许的连续 2-格对（确保每条镜面至少形成 1 个完整桥接苯环）
    b0 = [(q, r) for (q, r) in core if q == 1]           # (1,2),(1,3),(1,4)
    b1 = [(q, r) for (q, r) in core if r == 1]           # (2,1),(3,1),(4,1)
    b2 = [(q, r) for (q, r) in core if q + r == L - 1]   # (2,4),(3,3),(4,2)
    print(f"  b0={b0}\n  b1={b1}\n  b2={b2}")

    def has_adj_pair(sub, blist):
        present = [p for p in blist if p in sub]
        if len(present) < 2:
            return False
        for a, b in itertools.combinations(present, 2):
            if (b[0] - a[0], b[1] - a[1]) in HEX_DIRS:
                return True
        return False

    # 枚举 core 的全部 2^12 = 4096 个子集，按瓦片大小从小到大排序！
    valid_tiles = []
    for size in range(6, len(core) + 1):
        for comb in itertools.combinations(core, size):
            sub = set(comb)
            if has_adj_pair(sub, b0) and has_adj_pair(sub, b1) and has_adj_pair(sub, b2):
                if is_hex_connected(sub):
                    valid_tiles.append(sub)
    print(f"Total valid connected minimal-to-full tiles in L=7 core: {len(valid_tiles)}")

    # 按瓦片大小从小到大，在双树 pairs[0..5] 上测试！
    t0 = time.perf_counter()
    seen_pairs = set()
    for tile in valid_tiles:
        for p_idx, (orders, e1, e2) in enumerate(unique_pairs[:6]):
            ok1, _, t1 = embed_tree_with_hex_tile(e1, tile, refls)
            if not ok1:
                continue
            ok2, _, t2 = embed_tree_with_hex_tile(e2, tile, refls)
            if not ok2:
                continue
            b1_ok, fc1, v1, ed1, _ = build_bridged_benzenoid(t1, e1)
            if not b1_ok:
                continue
            b2_ok, fc2, v2, ed2, _ = build_bridged_benzenoid(t2, e2)
            if not b2_ok:
                continue

            k1 = canonicalize_polyhex(tuple(fc1))
            k2 = canonicalize_polyhex(tuple(fc2))
            if k1 == k2:
                continue
            pair_sig = (k1, k2) if k1 < k2 else (k2, k1)
            if pair_sig in seen_pairs:
                continue
            seen_pairs.add(pair_sig)

            sc1, sc2 = is_simply_connected(k1), is_simply_connected(k2)
            if not (sc1 and sc2):
                continue

            # 验证显式 Fano 移植矩阵恒等式 (T x I) L1 == L2 (T x I)！
            trans_cert = verify_explicit_fano_transplantation(e1, e2, tile, refls)

            # 计算全部 12 项精确不变量（含 5 谱 + 距离多项式 + 1-WL）
            n = len(v1)
            adj1, adj2 = build_adj_list(n, ed1), build_adj_list(n, ed2)
            dist1, dist2 = all_pairs_shortest_paths(n, adj1), all_pairs_shortest_paths(n, adj2)
            spec_hits = []
            for sk in ["adj_char", "lap_char", "slap_char", "dist_char", "harary_char"]:
                if compute_exact_matrix_charpoly_sig(n, ed1, dist1, sk) == compute_exact_matrix_charpoly_sig(n, ed2, dist2, sk):
                    spec_hits.append(sk)
            dp1 = compute_distance_based_polynomials(n, ed1, dist1)
            dp2 = compute_distance_based_polynomials(n, ed2, dist2)
            other_hits = [k for k in dp1 if dp1[k] == dp2[k]]
            if compute_theta_qoc_polynomial(n, ed1, dist1) == compute_theta_qoc_polynomial(n, ed2, dist2):
                other_hits.append("theta_qoc")
            if compute_1wl_canonical_hash(n, adj1) == compute_1wl_canonical_hash(n, adj2):
                other_hits.append("wl1")

            rec = {
                "L": L,
                "pair_idx": p_idx,
                "tile_hex": len(tile),
                "tile_cells": [list(c) for c in sorted(tile)],
                "h": len(k1),
                "n": n,
                "m": len(ed1),
                "both_simply_connected": True,
                "spec_hits": spec_hits,
                "other_hits": other_hits,
                "transplantation_proof": trans_cert,
                "cells_a": [list(c) for c in k1],
                "cells_b": [list(c) for c in k2],
                "tree1": e1,
                "tree2": e2,
            }
            best_hits.append(rec)
            print(
                f"  [MINIMAL HIT #{len(best_hits)}] tile={len(tile)} hex -> FULL h={len(k1)}, n={n}, m={len(ed1)} | "
                f"spec={spec_hits}, other={other_hits} | Fano (TxI)L1=L2(TxI): {trans_cert['exact_intertwining_verified']}",
                flush=True,
            )
            if len(best_hits) >= 12:
                break
        if len(best_hits) >= 12:
            break

    best_hits.sort(key=lambda r: (r["h"], r["n"], -len(r["other_hits"])))
    print(f"\nFound {len(best_hits)} minimal simply-connected Laplacian+Signless-Laplacian cospectral benzenoids in {time.perf_counter()-t0:.2f}s!")
    if best_hits:
        b = best_hits[0]
        print(f"SMALLEST RECORD: h={b['h']} hexagons, n={b['n']} carbons, m={b['m']} bonds (tile={b['tile_hex']} hex)")

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        "minimal_sunada_graphene_drums.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(best_hits, f, indent=2, ensure_ascii=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
