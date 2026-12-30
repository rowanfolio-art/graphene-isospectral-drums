"""
高速定向扫荡引擎：
1. 补全 h=10 全部 30,086 个标准无孔苯系烃 (A018190) 的精确大整数匹配多项式普查。
2. 全量扫荡 h=11 全部 141,229 个标准无孔苯系烃 (A018190) 的五大核心矩阵谱
   (Adjacency, Laplacian, Signless Laplacian, Distance, Harary) + 1-WL (分子 GNN 上限) + VDS (P04)。
3. 对全部疑似碰撞对执行双大素数精确 Hessenberg 特征多项式确认 + 精确匹配多项式 + 严格非同构过滤。
"""

from __future__ import annotations
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from typing import Any, Dict, List, Tuple

from enum_polyhex import (
    EXPECTED_A018190,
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


def _filter_sc_chunk(chunk: List[Tuple[Tuple[int, int], ...]]) -> List[Tuple[Tuple[int, int], ...]]:
    return [p for p in chunk if is_simply_connected(p)]


def _worker_matching_only(items: List[Tuple[int, Tuple[Tuple[int, int], ...]]]):
    out = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        mp = compute_matching_polynomial(verts, edges)
        out.append((idx, len(verts), len(edges), mp))
    return out


def _worker_fast_spectral_wl1(items: List[Tuple[int, Tuple[Tuple[int, int], ...]]]):
    out = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        m = len(edges)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        spec = compute_spectral_fast_keys(n, edges, dist, round_decimals=5)
        wl1_h = compute_1wl_canonical_hash(n, adj)
        out.append((
            idx, n, m,
            spec["adj_char"],
            spec["lap_char"],
            spec["slap_char"],
            spec["dist_char"],
            spec["harary_char"],
            wl1_h,
        ))
    return out


def _verify_spectral_group(args: Tuple[str, List[Tuple[int, Tuple[Tuple[int, int], ...]]]]):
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


def full_profile_pair(cells_a, cells_b) -> Dict[str, Any]:
    """对确认碰撞的分子对，一次性算全全部 13 个精确不变量！"""
    def calc(cells):
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        dp = compute_distance_based_polynomials(n, edges, dist)
        res = {
            "n": n,
            "m": len(edges),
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
        "n": pa["n"],
        "m": pa["m"],
        "num_hits": len(hits),
        "num_spectral_hits": sum(1 for k in SPECTRAL_KEYS if k in hits),
        "hits": sorted(hits),
        "cells_a": [list(c) for c in cells_a],
        "cells_b": [list(c) for c in cells_b],
    }


def main():
    max_h = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    workers = min(cpu_count(), 24)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[Step 1] Enumerating polyhexes up to h={max_h} ({workers} workers)...")
    t0 = time.perf_counter()
    levels = enumerate_polyhexes(max_h, workers=workers)
    print(f"  Done enumeration in {time.perf_counter() - t0:.2f}s (h={max_h} total={len(levels[max_h])})")

    # 1. 补全 h=10 无孔标准苯系烃的全量精确匹配多项式普查
    print("\n[Step 2] Full exact Matching Polynomial census on h=10 No-Hole Benzenoids (A018190)...")
    t_m10 = time.perf_counter()
    sc10 = [p for p in levels[10] if is_simply_connected(p)]
    assert len(sc10) == EXPECTED_A018190[10], f"Expected {EXPECTED_A018190[10]}, got {len(sc10)}"
    indexed10 = list(enumerate(sc10))
    chunks10 = [indexed10[i : i + 250] for i in range(0, len(indexed10), 250)]
    m10_buckets = defaultdict(list)
    with Pool(processes=workers) as pool:
        for part in pool.imap_unordered(_worker_matching_only, chunks10):
            for idx, n, m, mp in part:
                m10_buckets[(n, m, mp)].append(idx)
    m10_groups = [sorted(g) for g in m10_buckets.values() if len(g) >= 2]
    print(f"  h=10 matching census finished in {time.perf_counter() - t_m10:.2f}s | Collision groups: {len(m10_groups)}")
    m10_profiles = []
    for g in m10_groups[:20]:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                m10_profiles.append(full_profile_pair(sc10[g[i]], sc10[g[j]]))

    # 2. 对 h = 11..max_h 过滤无孔标准苯系烃 (A018190) 并高速扫荡五大核心谱 + 1-WL
    report = {
        "h10_matching_nohole": {
            "total_sc": len(sc10),
            "collision_groups": len(m10_groups),
            "collision_pairs": sum(len(g) * (len(g) - 1) // 2 for g in m10_groups),
            "profiles": m10_profiles,
        },
        "levels": {},
    }

    for h in range(11, max_h + 1):
        t_h = time.perf_counter()
        raw = levels[h]
        # 并行过滤无孔标准苯系烃
        csize = max(1, (len(raw) + workers * 4 - 1) // (workers * 4))
        raw_chunks = [raw[i : i + csize] for i in range(0, len(raw), csize)]
        sc_list: List[Tuple[Tuple[int, int], ...]] = []
        with Pool(processes=workers) as pool:
            for part in pool.imap_unordered(_filter_sc_chunk, raw_chunks):
                sc_list.extend(part)
        sc_list.sort()
        if h in EXPECTED_A018190:
            assert len(sc_list) == EXPECTED_A018190[h], f"h={h}: got {len(sc_list)}, expected {EXPECTED_A018190[h]}"
        print(f"\n[Step 3] Scanning h={h} No-Hole Benzenoids: {len(sc_list)} isomers (filter {time.perf_counter()-t_h:.2f}s)...")

        t_s = time.perf_counter()
        indexed = list(enumerate(sc_list))
        s_chunks = [indexed[i : i + 300] for i in range(0, len(indexed), 300)]

        buckets: Dict[str, Dict[Any, List[int]]] = {k: defaultdict(list) for k in SPECTRAL_KEYS + ["wl1"]}
        with Pool(processes=workers) as pool:
            for part in pool.imap_unordered(_worker_fast_spectral_wl1, s_chunks):
                for idx, n, m, ka, kl, kq, kd, kh, kwl in part:
                    buckets["adj_char"][(n, m, ka)].append(idx)
                    buckets["lap_char"][(n, m, kl)].append(idx)
                    buckets["slap_char"][(n, m, kq)].append(idx)
                    buckets["dist_char"][(n, m, kd)].append(idx)
                    buckets["harary_char"][(n, m, kh)].append(idx)
                    buckets["wl1"][(n, m, kwl)].append(idx)
        print(f"  Fast spectral + 1-WL pass done in {time.perf_counter() - t_s:.2f}s")

        # 精确复核所有疑似谱碰撞桶
        confirmed: Dict[str, List[List[int]]] = {}
        confirmed["wl1"] = [sorted(g) for g in buckets["wl1"].values() if len(g) >= 2]

        for k in SPECTRAL_KEYS:
            cands = [g for g in buckets[k].values() if len(g) >= 2]
            if not cands:
                confirmed[k] = []
                continue
            v_tasks = [(k, [(idx, sc_list[idx]) for idx in g]) for g in cands]
            exact_grps = []
            with Pool(processes=workers) as pool:
                for res in pool.imap_unordered(_verify_spectral_group, v_tasks):
                    exact_grps.extend(res)
            confirmed[k] = exact_grps

        print(f"=== h = {h} No-Hole Benzenoids ({len(sc_list)} isomers) | Total {time.perf_counter()-t_h:.2f}s ===")
        level_summary = {}
        all_hit_pairs = set()
        for k in SPECTRAL_KEYS + ["wl1"]:
            grps = confirmed[k]
            n_pairs = sum(len(g) * (len(g) - 1) // 2 for g in grps)
            print(f"  {k:<14} | Exact Groups: {len(grps):>5} | Exact Pairs: {n_pairs:>6}")
            level_summary[k] = {
                "groups": len(grps),
                "pairs": n_pairs,
            }
            for g in grps:
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        all_hit_pairs.add((g[i], g[j]))

        # 对所有在五大谱或 1-WL 上命中的分子对做全 13 项精确档案分析！
        profiles = []
        for a, b in sorted(all_hit_pairs)[:200]:
            profiles.append(full_profile_pair(sc_list[a], sc_list[b]))
        profiles.sort(key=lambda x: (-x["num_spectral_hits"], -x["num_hits"]))

        print(f"  Total unique pairs hitting >=1 spectral/1-WL invariant: {len(all_hit_pairs)}")
        for p in profiles[:10]:
            print(f"    -> n={p['n']}, m={p['m']}, spec={p['num_spectral_hits']}/5, total={p['num_hits']}/13, hits={p['hits']}")

        report["levels"][str(h)] = {
            "total_sc": len(sc_list),
            "time_s": round(time.perf_counter() - t_h, 2),
            "summary": level_summary,
            "total_spectral_or_wl1_pairs": len(all_hit_pairs),
            "top_profiles": profiles[:50],
        }

        out_path = os.path.join(out_dir, f"hunt_h10m_and_h11_to_h{max_h}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {out_path}")


if __name__ == "__main__":
    main()
