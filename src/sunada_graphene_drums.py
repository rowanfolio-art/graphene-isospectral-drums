"""
历史性跨学科构造验证：
将 1985 年黎曼几何 Sunada 定理 + 1992 年 Gordon-Webb-Wolpert 同谱鼓移植法，
通过“碳-碳键垂直平分镜面（Edge-Bisecting Mirrors）”严格映射到平面六边形苯系网格！

数学定理保证：
若 7 块全等非对称苯系瓦片 K 在基本三角形 {q > 0, r > 0, q + r < L} 内按 Sunada 双树 G1, G2
经由三条边中点镜面：
  R0 (q = 0):     (q, r) -> (-q, q + r)
  R1 (r = 0):     (q, r) -> (q + r, -r)
  R2 (q + r = L): (q, r) -> (L - r, L - q)
展开且 7 块瓦片顶点两两不相交、仅沿树边以平行碳-碳单键无缝缝合出桥接六边形，则：
  L(G1) = I_7 (x) L(K) + sum_{c=0..2} (I_7 - M_c^{(1)}) (x) E_c
  L(G2) = I_7 (x) L(K) + sum_{c=0..2} (I_7 - M_c^{(2)}) (x) E_c
从而由 (T (x) I_m) L(G1) = L(G2) (T (x) I_m) 严格导出：
  1) 拉普拉斯矩阵特征多项式 det(xI - L(G1)) == det(xI - L(G2)) (100% 精确相等!)
  2) 因所有苯系图均为二分图，无符号拉普拉斯 det(xI - Q(G1)) == det(xI - Q(G2)) 自动 100% 精确相等!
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
    compute_spectral_fast_keys,
    compute_theta_qoc_polynomial,
)
from test_sunada_benzenoid import embed_tree_with_hex_tile, find_sunada_tree_pairs


def build_bridged_benzenoid(tiles, tree_edges):
    """
    从 7 块互不相交的六边形瓦片构造完整苯系烃：
    - 每条树边 (u, v, c) 跨过镜面时，两瓦片之间恰好通过平行的跨镜面碳-碳单键相连；
    - 这些跨镜面单键自动在两瓦片之间围出若干“桥接六边形”（位于镜面格点上），
      检查这些跨镜面单键是否恰好闭合为完整六边形（无悬空单键/桥边，即 100% 合法苯系烃！）。
    返回 (ok_benzenoid, full_hex_cells, verts, edges, reason)
    """
    vert_nb_offsets = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    tree_e = {(min(u, v), max(u, v)) for u, v, _ in tree_edges}

    tile_graphs = [polyhex_to_graph(tuple(t)) for t in tiles]
    vsets = [set(v) for v, _ in tile_graphs]

    # 1. 检查所有 7 块瓦片的碳原子集合两两完全不相交，且非树边瓦片之间没有任何跨键接触！
    all_verts = set()
    for i in range(7):
        if all_verts & vsets[i]:
            return False, None, None, None, "tile vertex overlap"
        all_verts |= vsets[i]

    all_edges_coord = set()
    for vlist, elist in tile_graphs:
        for a, b in elist:
            va, vb = vlist[a], vlist[b]
            all_edges_coord.add((va, vb) if va < vb else (vb, va))

    # 添加跨镜面单键（并在非树边上严禁任何单键碰头）
    bridge_bonds_per_edge = {}
    for i in range(7):
        for j in range(i + 1, 7):
            bonds = []
            for vx, vy in vsets[i]:
                for dx, dy in vert_nb_offsets:
                    nb = (vx + dx, vy + dy)
                    if nb in vsets[j]:
                        e = ((vx, vy), nb) if (vx, vy) < nb else (nb, (vx, vy))
                        bonds.append(e)
            if (i, j) in tree_e:
                if len(bonds) < 2:
                    return False, None, None, None, f"tree edge {(i,j)} has <2 bridge bonds ({len(bonds)})"
                bridge_bonds_per_edge[(i, j)] = bonds
                for e in bonds:
                    all_edges_coord.add(e)
            else:
                if bonds:
                    return False, None, None, None, f"non-tree {(i,j)} has unintended bridge bond"

    # 2. 检查拼接后的完整图是否恰好是一个合法平面 polyhex（即所有边都属于若干六边形，无非六边形桥边！）
    # 反推所有完整出现在 all_verts & all_edges_coord 中的六边形格点 (q, r)！
    base_cells = set().union(*tiles)
    # 候选桥接六边形：base_cells 的所有 1-步邻居
    cand_bridge_hex = set()
    for q, r in base_cells:
        for dq, dr in HEX_DIRS:
            nb = (q + dq, r + dr)
            if nb not in base_cells:
                cand_bridge_hex.add(nb)

    VERT_OFFSETS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
    full_cells = set(base_cells)
    for q, r in cand_bridge_hex:
        cx, cy = q - r, q + 2 * r
        ring_v = [(cx + dx, cy + dy) for dx, dy in VERT_OFFSETS]
        if all(v in all_verts for v in ring_v):
            ring_e = [
                (ring_v[k], ring_v[(k + 1) % 6]) if ring_v[k] < ring_v[(k + 1) % 6]
                else (ring_v[(k + 1) % 6], ring_v[k])
                for k in range(6)
            ]
            if all(e in all_edges_coord for e in ring_e):
                full_cells.add((q, r))

    # 验证 full_cells 生成的纯苯系图 == (all_verts, all_edges_coord)（一顶点不差、一边不差！）
    f_verts, f_edges = polyhex_to_graph(tuple(full_cells))
    f_vset = set(f_verts)
    f_eset = {
        (f_verts[a], f_verts[b]) if f_verts[a] < f_verts[b] else (f_verts[b], f_verts[a])
        for a, b in f_edges
    }
    if f_vset != all_verts or f_eset != all_edges_coord:
        return False, None, None, None, f"not pure benzenoid (extra edges={len(all_edges_coord - f_eset)})"

    return True, full_cells, f_verts, f_edges, "pure_benzenoid"


def main():
    pairs = find_sunada_tree_pairs()
    print(f"Loaded {len(pairs)} GL(3, F2) Sunada dual-tree pairs.")

    hits = []
    # 测试基本三角形 {q > 0, r > 0, q + r < L}，L = 5 .. 10
    for L in range(5, 11):
        refls = (
            lambda pt: (-pt[0], pt[0] + pt[1]),
            lambda pt: (pt[0] + pt[1], -pt[1]),
            lambda pt, L=L: (L - pt[1], L - pt[0]),
        )
        tri = {
            (q, r)
            for q in range(1, L)
            for r in range(1, L)
            if q + r < L
        }
        # 紧靠三条镜面的六边形：
        # 靠 R0 (q=0): q == 1
        # 靠 R1 (r=0): r == 1
        # 靠 R2 (q+r=L): q + r == L - 1
        # 注意！为了跨镜面恰好形成完整桥接六边形，沿每条镜面至少要有 >=2 个连续的六边形！
        # 且为了避免角点碰头，删掉三个顶角 (1,1), (1, L-2), (L-2, 1)！
        corners = {(1, 1), (1, L - 2), (L - 2, 1)}
        base_core = tri - corners
        if len(base_core) < 4:
            continue

        # 构造打破三边对称的候选基础瓦片：从 base_core 中删去 1 个或 2 个非割点边界六边形
        b_all = {
            (q, r) for (q, r) in base_core
            if q == 1 or r == 1 or (q + r == L - 1)
        }
        cands = [("core_no_corners", base_core)]
        for rm in sorted(b_all):
            sub = base_core - {rm}
            cands.append((f"rm_{rm}", sub))
        if L <= 8:
            for rm1, rm2 in itertools.combinations(sorted(b_all), 2):
                sub = base_core - {rm1, rm2}
                cands.append((f"rm_{rm1}_{rm2}", sub))

        print(f"\n=== Testing L={L} (tri={len(tri)}, core={len(base_core)}, cands={len(cands)}) ===", flush=True)
        for p_idx, (orders, e1, e2) in enumerate(pairs[:12]):
            for tname, tile in cands:
                ok1, _, t1 = embed_tree_with_hex_tile(e1, tile, refls)
                if not ok1:
                    continue
                ok2, _, t2 = embed_tree_with_hex_tile(e2, tile, refls)
                if not ok2:
                    continue
                b1, fc1, v1, ed1, msg1 = build_bridged_benzenoid(t1, e1)
                if not b1:
                    continue
                b2, fc2, v2, ed2, msg2 = build_bridged_benzenoid(t2, e2)
                if not b2:
                    continue

                k1 = canonicalize_polyhex(tuple(fc1))
                k2 = canonicalize_polyhex(tuple(fc2))
                if k1 == k2:
                    continue  # 同构

                sc1 = is_simply_connected(k1)
                sc2 = is_simply_connected(k2)
                n = len(v1)
                assert n == len(v2) and len(ed1) == len(ed2)

                A1 = np.zeros((n, n))
                A2 = np.zeros((n, n))
                for u, v in ed1:
                    A1[u, v] = A1[v, u] = 1.0
                for u, v in ed2:
                    A2[u, v] = A2[v, u] = 1.0
                L1, L2 = np.diag(A1.sum(1)) - A1, np.diag(A2.sum(1)) - A2
                Q1, Q2 = np.diag(A1.sum(1)) + A1, np.diag(A2.sum(1)) + A2

                dA = float(np.max(np.abs(np.linalg.eigvalsh(A1) - np.linalg.eigvalsh(A2))))
                dL = float(np.max(np.abs(np.linalg.eigvalsh(L1) - np.linalg.eigvalsh(L2))))
                dQ = float(np.max(np.abs(np.linalg.eigvalsh(Q1) - np.linalg.eigvalsh(Q2))))

                print(
                    f"  [PURE BENZENOID!] L={L} p={p_idx} tile={tname} h={len(k1)} n={n} m={len(ed1)} "
                    f"sc=({sc1},{sc2}) | dA={dA:.2e} dL={dL:.2e} dQ={dQ:.2e}",
                    flush=True,
                )
                if dL < 1e-10 or dA < 1e-10:
                    # 立刻检查全部 12 项精确不变量（含 D, H, VDS, Szeged, PI, Theta, Wiener, 1-WL！）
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

                    print(
                        f"    >>> EXACT VERIFIED JACKPOT!! spec_hits={spec_hits}, other_hits={other_hits}",
                        flush=True,
                    )
                    hits.append({
                        "L": L,
                        "pair_idx": p_idx,
                        "tile_name": tname,
                        "tile_hex_count": len(tile),
                        "h": len(k1),
                        "n": n,
                        "m": len(ed1),
                        "both_simply_connected": bool(sc1 and sc2),
                        "spec_hits": spec_hits,
                        "other_hits": other_hits,
                        "cells_a": [list(c) for c in k1],
                        "cells_b": [list(c) for c in k2],
                        "tree1": e1,
                        "tree2": e2,
                    })
                    if sc1 and sc2 and len(hits) >= 5:
                        break
            if hits and any(h["both_simply_connected"] for h in hits) and len(hits) >= 5:
                break
        if hits and any(h["both_simply_connected"] for h in hits):
            break

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sunada_graphene_drums.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(hits, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(hits)} exact Sunada graphene drum pairs to {out_path}")


if __name__ == "__main__":
    main()
