"""
引擎二：大分子（h = 12 .. 22）代数定向猎杀引擎 + h=11 全量匹配多项式普查。

策略：
1. 先完成 h=11 全部 141,229 个无孔苯系烃的精确匹配多项式普查（仅 ~12 秒）。
2. 基于 h=9 唯一邻接同谱无孔苯系对（Babić-Gutman 33顶点对）进行对称多环扩展，
   检查扩大后是否触发“邻接谱 + 匹配多项式 + 拉普拉斯/无符号拉普拉斯/距离/Harary/1-WL”联合碰撞！
3. 构造高对称中心核（苯、萘、三亚苯、芘、晕苯、并苯等）+ 多臂非对称支链的顺/反/旋转/位置置换家族，
   专门在 h=12..20 范围内猎杀：
   - 最小拉普拉斯 (L) / 无符号拉普拉斯 (Q) / 距离 (D) / Harary (H) 同谱无孔苯系对
   - 最小匹配多项式同谱无孔苯系对
   - 最小 1-WL (标准分子 GNN) 盲区无孔苯系对
   - 多多项式联合碰撞反例（冲击 Jäntschi 2026 Conjecture 1）
"""

from __future__ import annotations
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from typing import Dict, List, Set, Tuple

from enum_polyhex import (
    EXPECTED_A018190,
    HEX_DIRS,
    canonicalize_polyhex,
    enumerate_polyhexes,
    is_simply_connected,
    polyhex_to_graph,
)
from invariants import (
    all_pairs_shortest_paths,
    build_adj_list,
    compute_1wl_canonical_hash,
    compute_distance_based_polynomials,
    compute_exact_matrix_charpoly_sig,
    compute_matching_polynomial,
    compute_spectral_fast_keys,
    compute_theta_qoc_polynomial,
)

SPECTRAL_KEYS = ["adj_char", "lap_char", "slap_char", "dist_char", "harary_char"]


def _worker_matching_chunk(items):
    out = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        mp = compute_matching_polynomial(verts, edges)
        out.append((idx, len(verts), len(edges), mp))
    return out


def _worker_scan_targeted(items):
    """对定向生成的大分子批量计算五大谱 + 1-WL + 精确 VDS/Szeged/Wiener/Matching（或先算五大谱+1-WL）。"""
    out = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        m = len(edges)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        spec = compute_spectral_fast_keys(n, edges, dist, round_decimals=5)
        wl1_h = compute_1wl_canonical_hash(n, adj)
        # 快速精确 VDS (P04) 和 Wiener 作为辅助强特征
        vds = tuple(sorted(sum(row) for row in dist))
        out.append((
            idx, n, m,
            spec["adj_char"],
            spec["lap_char"],
            spec["slap_char"],
            spec["dist_char"],
            spec["harary_char"],
            wl1_h,
            vds,
        ))
    return out


def _verify_spec_bucket(args):
    which, items = args
    groups = defaultdict(list)
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        sig = compute_exact_matrix_charpoly_sig(n, edges, dist, which)
        groups[sig].append(idx)
    return [sorted(g) for g in groups.values() if len(g) >= 2]


def full_profile(cells_a, cells_b):
    def calc(cells):
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        dp = compute_distance_based_polynomials(n, edges, dist)
        res = {
            "n": n,
            "m": len(edges),
            "h": len(cells),
            "theta_qoc": compute_theta_qoc_polynomial(n, edges, dist),
            "wl1": compute_1wl_canonical_hash(n, adj),
            "matching": compute_matching_polynomial(verts, edges),
        }
        res.update(dp)
        for k in SPECTRAL_KEYS:
            res[k] = compute_exact_matrix_charpoly_sig(n, edges, dist, k)
        return res

    pa = calc(cells_a)
    pb = calc(cells_b)
    all_keys = SPECTRAL_KEYS + [
        "matching", "vds_p04", "szeged_v", "pi_edge", "pi_pair", "theta_qoc", "wiener_poly", "wl1"
    ]
    hits = [k for k in all_keys if pa[k] == pb[k]]
    return {
        "h": pa["h"],
        "n": pa["n"],
        "m": pa["m"],
        "num_hits": len(hits),
        "num_spectral_hits": sum(1 for k in SPECTRAL_KEYS if k in hits),
        "hits": sorted(hits),
        "cells_a": [list(c) for c in cells_a],
        "cells_b": [list(c) for c in cells_b],
    }


def generate_targeted_large_benzenoids(h9_cospectral_pair, levels) -> List[Tuple[Tuple[int, int], ...]]:
    """
    定向生成高危大苯系分子库（全部保证无孔单连通、无重复）：
    家族 1：从 h=9 唯一同谱无孔苯系对出发，执行 1~3 层边界扩展（h=10..12），
            并在相同外围位置挂载对称苯环/萘/蒽侧链（h=11..17）。
    家族 2：高对称核（晕苯 h=7, 三亚苯 h=4, 芘 h=4, 并苯 h=3..6, 卵苯 h=10）
            外围边界挑选 2~4 个对称位点挂载相同小支链（h=1..3）形成顺/反/旋转/手性异构家族（h=12..18）。
    家族 3：猫缩合无分支与单分支苯系树（catacondensed benzenoids）扩展至 h=12..14
            （数学化学中同谱与同匹配多项式的高发家族！）。
    """
    cands: Set[Tuple[Tuple[int, int], ...]] = set()

    def try_add(cell_set: Set[Tuple[int, int]]):
        t = tuple(cell_set)
        if len(t) >= 12 and is_simply_connected(t):
            cands.add(canonicalize_polyhex(t))

    # 家族 1：h=9 唯一同谱对的边界与多步衍生（以及两个分子各自加上对称碎片）
    if h9_cospectral_pair:
        for base in h9_cospectral_pair:
            cur_layer = {canonicalize_polyhex(tuple(map(tuple, base)))}
            for step in range(3):  # h=10, 11, 12
                nxt_layer = set()
                for poly in cur_layer:
                    pset = set(poly)
                    frontier = set()
                    for q, r in poly:
                        for dq, dr in HEX_DIRS:
                            nb = (q + dq, r + dr)
                            if nb not in pset:
                                frontier.add(nb)
                    for nb in frontier:
                        np_set = pset | {nb}
                        if is_simply_connected(tuple(np_set)):
                            cp = canonicalize_polyhex(tuple(np_set))
                            nxt_layer.add(cp)
                            if len(cp) >= 12:
                                cands.add(cp)
                # 控制爆炸，每层最多保留前 2500 个
                cur_layer = set(sorted(nxt_layer)[:2500])

    # 家族 2：高对称核 + 多种边界环组合（产生海量同式、同局部环境的异构体，极易碰撞谱与 1-WL！）
    # 晕苯 Coronene (h=7)
    coronene = {(0, 0)} | set(HEX_DIRS)
    # 卵苯/大六角核 (h=10): 晕苯外加三个对称方向或菱形
    triphenylene = {(0, 0), (1, 0), (-1, 1), (0, -1)}  # h=4, D3h 对称
    pyrene = {(0, 0), (1, 0), (0, 1), (1, -1)}  # h=4, D2h 对称
    acene4 = {(0, 0), (1, 0), (2, 0), (3, 0)}
    acene5 = {(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)}
    acene6 = {(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)}
    hex19 = set(coronene)
    for q, r in list(coronene):
        for dq, dr in HEX_DIRS:
            hex19.add((q + dq, r + dr))  # circumcoronene h=19!

    # 对晕苯 (h=7) 外圈 12 个邻接格点选 5 个或 6 个（C(12,5)=792, C(12,6)=924 -> h=12, 13！）
    # 以及选 4 个再外延 1~2 环 -> 全部是高对称类石墨烯分子！
    from itertools import combinations

    for core, add_counts in [
        (coronene, [5, 6, 7]),       # h=12, 13, 14 (全组合仅 ~2500 个，质量极高！)
        (acene6, [6]),               # h=12 对称并苯衍生物
    ]:
        ring1 = sorted(
            {
                (q + dq, r + dr)
                for q, r in core
                for dq, dr in HEX_DIRS
                if (q + dq, r + dr) not in core
            }
        )
        for k in add_counts:
            if len(ring1) <= 18:
                count = 0
                for comb in combinations(ring1, k):
                    try_add(core | set(comb))
                    count += 1
                    if count > 25000:
                        break

    # 对 circumcoronene (h=19) 挖去或添加外围 1~3 个对称环（h=20, 21, 22）
    ring_c19 = sorted(
        {
            (q + dq, r + dr)
            for q, r in hex19
            for dq, dr in HEX_DIRS
            if (q + dq, r + dr) not in hex19
        }
    )
    for comb in combinations(ring_c19, 2):
        try_add(hex19 | set(comb))
    for comb in combinations(ring_c19, 3):
        try_add(hex19 | set(comb))

    # 家族 3：严格猫缩合苯系烃（catacondensed: 每个六边形在内对偶图里无三角形，且树结构）枚举至 h=12！
    # 猫缩合苯系烃数量远少于全量苯系烃：h=10 仅 ~3,000, h=11 ~12,000, h=12 ~48,000，
    # 且大量著名的同谱/同匹配苯系反例正出自猫缩合或单内点类！
    def is_catacondensed(poly):
        pset = set(poly)
        # 充要条件：不存在 3 个六边形两两相邻（即内对偶图无三角形），且边数 = h-1（是树）
        edge_cnt = 0
        for q, r in poly:
            nbs = []
            for dq, dr in HEX_DIRS:
                nb = (q + dq, r + dr)
                if nb in pset:
                    nbs.append(nb)
            edge_cnt += len(nbs)
            # 检查是否有两个邻居互相相邻
            for i in range(len(nbs)):
                a = nbs[i]
                for j in range(i + 1, len(nbs)):
                    b = nbs[j]
                    if (b[0] - a[0], b[1] - a[1]) in HEX_DIRS:
                        return False
        return (edge_cnt // 2) == len(poly) - 1

    cata = [p for p in levels[10] if is_catacondensed(p)]
    print(f"  [Family 3] Catacondensed h=10 count: {len(cata)}")
    for target_h in (11, 12):
        nxt_cata = set()
        for poly in cata:
            pset = set(poly)
            frontier = set()
            for q, r in poly:
                for dq, dr in HEX_DIRS:
                    nb = (q + dq, r + dr)
                    if nb not in pset:
                        frontier.add(nb)
            for nb in frontier:
                # 只要 nb 只与 pset 中恰好 1 个六边形相邻，加入后必仍是猫缩合树！
                adj_cnt = sum(1 for dq, dr in HEX_DIRS if (nb[0] + dq, nb[1] + dr) in pset)
                if adj_cnt == 1:
                    # 还要确保没有出现 2 个非相邻六边形点接触形成内孔（检查单连通+无碳原子度>3）
                    cand_t = poly + (nb,)
                    if is_simply_connected(cand_t):
                        nxt_cata.add(canonicalize_polyhex(cand_t))
        cata = sorted(nxt_cata)
        print(f"  [Family 3] Catacondensed h={target_h} count: {len(cata)}")
        if target_h == 12:
            cands.update(cata)

    # 额外家族 4：三亚苯 (h=4, D3h) + 3 条长度 2~3 的自由苯环臂（h=12..13）
    # 以及 2 环对称中心 (萘) 两端各挂 5 环猫缩合碎片（对称拼接 h=12）
    return sorted(cands)


def main():
    workers = min(cpu_count(), 24)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "results")

    # 读取 h=9 的唯一邻接同谱对
    with open(os.path.join(out_dir, "census_h4_to_h10.json"), "r", encoding="utf-8") as f:
        c_old = json.load(f)
    h9_adj_pair = c_old["9"]["summary"]["adj_char"]["sample_pair_sc"]

    print(f"[Part A] Enumerating up to h=11 and checking ALL 141,229 h=11 No-Hole Matching Polynomials...")
    t0 = time.perf_counter()
    levels = enumerate_polyhexes(11, workers=workers)
    sc11 = [p for p in levels[11] if is_simply_connected(p)]
    assert len(sc11) == EXPECTED_A018190[11]

    t_m = time.perf_counter()
    indexed11 = list(enumerate(sc11))
    chunks11 = [indexed11[i : i + 400] for i in range(0, len(indexed11), 400)]
    m11_buckets = defaultdict(list)
    with Pool(processes=workers) as pool:
        for part in pool.imap_unordered(_worker_matching_chunk, chunks11):
            for idx, n, m, mp in part:
                m11_buckets[(n, m, mp)].append(idx)
    m11_groups = [sorted(g) for g in m11_buckets.values() if len(g) >= 2]
    print(f"  h=11 Matching Polynomial census ({len(sc11)} isomers) finished in {time.perf_counter()-t_m:.2f}s | Groups: {len(m11_groups)}")
    m11_profiles = []
    for g in m11_groups[:30]:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                m11_profiles.append(full_profile(sc11[g[i]], sc11[g[j]]))
    for p in m11_profiles[:5]:
        print(f"    h=11 matching hit: n={p['n']}, m={p['m']}, spec={p['num_spectral_hits']}/5, total={p['num_hits']}, hits={p['hits']}")

    print("\n[Part B] Generating targeted large No-Hole Benzenoids (h=12..22)...")
    t_gen = time.perf_counter()
    large_cands = generate_targeted_large_benzenoids(h9_adj_pair, levels)
    print(f"  Generated {len(large_cands)} unique large No-Hole Benzenoids in {time.perf_counter()-t_gen:.2f}s")

    # 按 h 统计分布
    h_dist = defaultdict(int)
    for c in large_cands:
        h_dist[len(c)] += 1
    print(f"  Distribution by h: {dict(sorted(h_dist.items()))}")

    print("[Part C] 24-core Spectral + 1-WL + VDS Hunt on Large Benzenoids...")
    t_scan = time.perf_counter()
    indexed_lg = list(enumerate(large_cands))
    lg_chunks = [indexed_lg[i : i + 300] for i in range(0, len(indexed_lg), 300)]

    buckets = {k: defaultdict(list) for k in SPECTRAL_KEYS + ["wl1"]}
    with Pool(processes=workers) as pool:
        for part in pool.imap_unordered(_worker_scan_targeted, lg_chunks):
            for idx, n, m, ka, kl, kq, kd, kh, kwl, kvds in part:
                buckets["adj_char"][(n, m, ka)].append(idx)
                buckets["lap_char"][(n, m, kl)].append(idx)
                buckets["slap_char"][(n, m, kq)].append(idx)
                buckets["dist_char"][(n, m, kd)].append(idx)
                buckets["harary_char"][(n, m, kh)].append(idx)
                buckets["wl1"][(n, m, kwl)].append(idx)
    print(f"  Fast pass finished in {time.perf_counter()-t_scan:.2f}s")

    confirmed = {"wl1": [sorted(g) for g in buckets["wl1"].values() if len(g) >= 2]}
    for k in SPECTRAL_KEYS:
        cands_b = [g for g in buckets[k].values() if len(g) >= 2]
        if not cands_b:
            confirmed[k] = []
            continue
        v_tasks = [(k, [(idx, large_cands[idx]) for idx in g]) for g in cands_b]
        exact_grps = []
        with Pool(processes=workers) as pool:
            for res in pool.imap_unordered(_verify_spec_bucket, v_tasks):
                exact_grps.extend(res)
        confirmed[k] = exact_grps

    print("\n=== TARGETED LARGE BENZENOID HUNT RESULTS ===")
    all_hit_pairs = set()
    summary = {}
    for k in SPECTRAL_KEYS + ["wl1"]:
        grps = confirmed[k]
        n_pairs = sum(len(g) * (len(g) - 1) // 2 for g in grps)
        print(f"  {k:<14} | Exact Groups: {len(grps):>5} | Exact Pairs: {n_pairs:>6}")
        summary[k] = {"groups": len(grps), "pairs": n_pairs}
        for g in grps:
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    all_hit_pairs.add((g[i], g[j]))

    profiles = []
    for a, b in sorted(all_hit_pairs)[:200]:
        profiles.append(full_profile(large_cands[a], large_cands[b]))
    profiles.sort(key=lambda x: (-x["num_spectral_hits"], -x["num_hits"], x["h"]))

    print(f"  Total unique large pairs hitting >=1 spectral/1-WL invariant: {len(all_hit_pairs)}")
    for p in profiles[:15]:
        print(f"    -> h={p['h']}, n={p['n']}, m={p['m']}, spec={p['num_spectral_hits']}/5, total={p['num_hits']}/13, hits={p['hits']}")

    out_path = os.path.join(out_dir, "targeted_large_and_h11m.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "h11_matching_nohole": {
                    "total_sc": len(sc11),
                    "collision_groups": len(m11_groups),
                    "collision_pairs": sum(len(g) * (len(g) - 1) // 2 for g in m11_groups),
                    "profiles": m11_profiles,
                },
                "targeted_large": {
                    "total_candidates": len(large_cands),
                    "h_distribution": dict(sorted(h_dist.items())),
                    "summary": summary,
                    "top_profiles": profiles[:60],
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
