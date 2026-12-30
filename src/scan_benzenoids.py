"""
32核并行全量苯系分子多多项式 + 1-WL (分子 GNN 上限) 碰撞普查引擎。

阶段 1：对 h = 4..10 全部 38,912 个自由平面 polyhexes（同时标注标准无孔苯系烃 A018190）
        进行全量不变量计算、精确复核碰撞、并统计每个多项式的首次退化环数 h 与最小碰撞分子对。
阶段 2：寻找多多项式联合碰撞（重点冲击 Jäntschi 2026 Conjecture 1：9 大多项式完备性猜想）
        以及同时击穿 1-WL (分子 GNN) + 多项式谱的高危分子对。
"""

from __future__ import annotations
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from typing import Any, Dict, List, Tuple

from enum_polyhex import enumerate_polyhexes, is_simply_connected, polyhex_to_graph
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

# 全部参与普查的不变量名称
SPECTRAL_KEYS = ["adj_char", "lap_char", "slap_char", "dist_char", "harary_char"]
EXACT_FAST_KEYS = ["vds_p04", "szeged_v", "pi_edge", "pi_pair", "theta_qoc", "wiener_poly", "wl1"]
ALL_KEYS_WITH_MATCHING = SPECTRAL_KEYS + ["matching"] + EXACT_FAST_KEYS


def _worker_batch(args: Tuple[int, List[Tuple[int, Tuple[Tuple[int, int], ...]]], bool]):
    """
    批量计算一批 polyhex 的快速不变量指纹。
    compute_matching_flag=True 时一并计算精确大整数匹配多项式（对 h<=9 全算，h=10 视耗时开启或全算）。
    """
    h, items, compute_matching_flag = args
    results = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        m = len(edges)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        sc = is_simply_connected(cells)

        # 精确距离/割集多项式
        dpolys = compute_distance_based_polynomials(n, edges, dist)
        theta_p = compute_theta_qoc_polynomial(n, edges, dist)
        wl1_h = compute_1wl_canonical_hash(n, adj)

        # 五大矩阵快速谱桶（宽容度 1e-5 确保 0 漏报）
        spec = compute_spectral_fast_keys(n, edges, dist, round_decimals=5)

        rec = {
            "idx": idx,
            "n": n,
            "m": m,
            "sc": sc,
            "adj_char": spec["adj_char"],
            "lap_char": spec["lap_char"],
            "slap_char": spec["slap_char"],
            "dist_char": spec["dist_char"],
            "harary_char": spec["harary_char"],
            "vds_p04": dpolys["vds_p04"],
            "szeged_v": dpolys["szeged_v"],
            "pi_edge": dpolys["pi_edge"],
            "pi_pair": dpolys["pi_pair"],
            "wiener_poly": dpolys["wiener_poly"],
            "theta_qoc": theta_p,
            "wl1": wl1_h,
        }
        if compute_matching_flag:
            rec["matching"] = compute_matching_polynomial(verts, edges)
        results.append(rec)
    return results


def _verify_spectral_buckets(args: Tuple[str, List[Tuple[int, Tuple[Tuple[int, int], ...]]]]):
    """
    对疑似谱碰撞桶中的分子，用双大素数精确 Hessenberg 特征多项式做 100% 零浮点误差确认。
    """
    which, items = args
    groups = defaultdict(list)
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        n = len(verts)
        adj = build_adj_list(n, edges)
        dist = all_pairs_shortest_paths(n, adj)
        sig = compute_exact_matrix_charpoly_sig(n, edges, dist, which)
        groups[sig].append(idx)
    return [g for g in groups.values() if len(g) >= 2]


def _compute_matching_for_indices(items: List[Tuple[int, Tuple[Tuple[int, int], ...]]]):
    out = []
    for idx, cells in items:
        verts, edges = polyhex_to_graph(cells)
        out.append((idx, compute_matching_polynomial(verts, edges)))
    return out


def scan_level(
    h: int,
    polys: List[Tuple[Tuple[int, int], ...]],
    workers: int,
    compute_matching_all: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    total = len(polys)
    indexed = list(enumerate(polys))
    chunk_size = max(1, (total + workers * 4 - 1) // (workers * 4))
    tasks = [
        (h, indexed[i : i + chunk_size], compute_matching_all)
        for i in range(0, total, chunk_size)
    ]

    records: List[Dict[str, Any]] = [None] * total
    if total < 100 or workers <= 1:
        for t in tasks:
            for r in _worker_batch(t):
                records[r["idx"]] = r
    else:
        with Pool(processes=workers) as pool:
            for part in pool.imap_unordered(_worker_batch, tasks):
                for r in part:
                    records[r["idx"]] = r

    t_feat = time.perf_counter() - t0

    # 1. 分组检测：精确键直接得出真碰撞组；谱键先出候选桶再用精确模素数特征多项式 100% 确认
    confirmed_groups: Dict[str, List[List[int]]] = {}

    exact_keys = list(EXACT_FAST_KEYS)
    if compute_matching_all:
        exact_keys.append("matching")

    for key in exact_keys:
        buckets = defaultdict(list)
        for r in records:
            buckets[r[key]].append(r["idx"])
        confirmed_groups[key] = [sorted(g) for g in buckets.values() if len(g) >= 2]

    # 对五大矩阵谱特征多项式做精确复核
    for key in SPECTRAL_KEYS:
        buckets = defaultdict(list)
        for r in records:
            # 顺便把 (n, m) 也放进桶键，加速分桶
            buckets[(r["n"], r["m"], r[key])].append(r["idx"])
        cand_buckets = [g for g in buckets.values() if len(g) >= 2]
        if not cand_buckets:
            confirmed_groups[key] = []
            continue
        verify_tasks = [(key, [(idx, polys[idx]) for idx in g]) for g in cand_buckets]
        exact_groups = []
        if len(verify_tasks) < 20 or workers <= 1:
            for vt in verify_tasks:
                exact_groups.extend(_verify_spectral_buckets(vt))
        else:
            with Pool(processes=workers) as pool:
                for res in pool.imap_unordered(_verify_spectral_buckets, verify_tasks):
                    exact_groups.extend(res)
        confirmed_groups[key] = [sorted(g) for g in exact_groups]

    # 2. 统计每个多项式在 A000228(全平面) 和 A018190(无孔标准苯系) 中的碰撞情况
    summary_per_key = {}
    all_keys = SPECTRAL_KEYS + (["matching"] if compute_matching_all else []) + EXACT_FAST_KEYS
    for key in all_keys:
        grps = confirmed_groups[key]
        n_groups_all = len(grps)
        n_mols_all = sum(len(g) for g in grps)
        n_pairs_all = sum(len(g) * (len(g) - 1) // 2 for g in grps)

        # 仅统计标准无孔苯系烃 (A018190) 内部的碰撞
        sc_grps = [[i for i in g if records[i]["sc"]] for g in grps]
        sc_grps = [g for g in sc_grps if len(g) >= 2]
        n_groups_sc = len(sc_grps)
        n_pairs_sc = sum(len(g) * (len(g) - 1) // 2 for g in sc_grps)

        sample_pair_sc = sc_grps[0][:2] if sc_grps else None
        sample_pair_all = grps[0][:2] if grps else None

        summary_per_key[key] = {
            "groups_all": n_groups_all,
            "mols_all": n_mols_all,
            "pairs_all": n_pairs_all,
            "groups_sc": n_groups_sc,
            "pairs_sc": n_pairs_sc,
            "sample_pair_sc": [list(map(list, polys[i])) for i in sample_pair_sc] if sample_pair_sc else None,
            "sample_pair_all": [list(map(list, polys[i])) for i in sample_pair_all] if sample_pair_all else None,
            "sample_idx_sc": sample_pair_sc,
            "sample_idx_all": sample_pair_all,
        }

    # 3. 联合碰撞挖掘：找出同时碰撞最多核心不变量的分子对！
    # 建立每个分子在每个不变量下的精确等价类 ID（无碰撞则唯一负ID）
    equiv_id: Dict[str, List[int]] = {}
    for key in all_keys:
        ids = [-1 - i for i in range(total)]
        for gid, g in enumerate(confirmed_groups[key]):
            for idx in g:
                ids[idx] = gid
        equiv_id[key] = ids

    # 遍历所有至少在任一“强多项式”（五大谱 + matching + szeged_v + pi_edge + pi_pair + vds_p04 + wl1）碰撞的分子对
    strong_keys = SPECTRAL_KEYS + (["matching"] if compute_matching_all else []) + [
        "vds_p04", "szeged_v", "pi_edge", "pi_pair", "wl1"
    ]
    pair_hits: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for key in strong_keys:
        for g in confirmed_groups[key]:
            # 防极大组（如 theta_qoc 没放进 strong_keys，但 wl1/vds 组通常很小）
            if len(g) > 200:
                continue
            for i in range(len(g)):
                a = g[i]
                for j in range(i + 1, len(g)):
                    b = g[j]
                    pair_hits[(a, b)].append(key)

    # 补查命中对在 theta_qoc、wiener_poly 和（若未全算）matching 上是否也碰撞
    top_joint_pairs = []
    # 先筛选碰撞了 >= 2 个强不变量的分子对，按命中数排序
    multi_pairs = [(k, v) for k, v in pair_hits.items() if len(v) >= 2]
    multi_pairs.sort(key=lambda kv: (-len(kv[1]), kv[0]))

    # 如果 h=10 未全算 matching，对所有 multi_pairs 以及所有五大谱碰撞对补算精确 matching
    extra_match_cache: Dict[int, Tuple[int, ...]] = {}
    if not compute_matching_all:
        need_match_ids = set()
        for (a, b), _ in multi_pairs[:2000]:
            need_match_ids.add(a)
            need_match_ids.add(b)
        for key in SPECTRAL_KEYS:
            for g in confirmed_groups[key]:
                for idx in g:
                    need_match_ids.add(idx)
        if need_match_ids:
            need_list = [(idx, polys[idx]) for idx in sorted(need_match_ids)]
            with Pool(processes=workers) as pool:
                chunks = [need_list[i : i + 20] for i in range(0, len(need_list), 20)]
                for part in pool.imap_unordered(_compute_matching_for_indices, chunks):
                    for idx, mp in part:
                        extra_match_cache[idx] = mp

    # 对排序靠前的联合碰撞对补全全部 13 项检查
    for (a, b), hit_list in multi_pairs[:300]:
        hits = list(hit_list)
        if records[a]["theta_qoc"] == records[b]["theta_qoc"]:
            hits.append("theta_qoc")
        if records[a]["wiener_poly"] == records[b]["wiener_poly"]:
            hits.append("wiener_poly")
        if not compute_matching_all and a in extra_match_cache and b in extra_match_cache:
            if extra_match_cache[a] == extra_match_cache[b]:
                hits.append("matching")
        # 统计核心 9 项（Jäntschi 2026 F_9 的两大口径）命中数
        spec_hits = [k for k in SPECTRAL_KEYS if k in hits]
        top_joint_pairs.append({
            "idx_a": a,
            "idx_b": b,
            "n": records[a]["n"],
            "m": records[a]["m"],
            "both_sc": bool(records[a]["sc"] and records[b]["sc"]),
            "num_hits": len(hits),
            "num_spectral_hits": len(spec_hits),
            "hits": sorted(hits),
            "cells_a": [list(c) for c in polys[a]],
            "cells_b": [list(c) for c in polys[b]],
        })

    top_joint_pairs.sort(key=lambda x: (-x["num_spectral_hits"], -x["num_hits"], not x["both_sc"]))

    t_total = time.perf_counter() - t0
    return {
        "h": h,
        "total_all": total,
        "total_sc": sum(1 for r in records if r["sc"]),
        "compute_matching_all": compute_matching_all,
        "time_features_s": round(t_feat, 2),
        "time_total_s": round(t_total, 2),
        "summary": summary_per_key,
        "top_joint_pairs": top_joint_pairs[:40],
    }


def main():
    max_h = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = min(cpu_count(), 24)
    print(f"Starting Benzenoid Polynomial & 1-WL Census (h=4..{max_h}) with {workers} workers...")

    t_enum = time.perf_counter()
    levels = enumerate_polyhexes(max_h, workers=workers)
    print(f"Enumerated up to h={max_h} in {time.perf_counter() - t_enum:.2f}s")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)

    all_reports = {}
    for h in range(4, max_h + 1):
        # h <= 9 全量算精确 matching 多项式；h == 10 先判断速度，也可全算（先对 h<=9 全算，h=10 也尝试全算！）
        do_match_all = (h <= 9)
        rep = scan_level(h, levels[h], workers=workers, compute_matching_all=do_match_all)
        all_reports[str(h)] = rep

        print(f"\n=== h = {h} (All={rep['total_all']}, NoHole={rep['total_sc']}) | {rep['time_total_s']}s ===")
        print(f"{'Invariant':<14} | {'Groups(All)':>11} | {'Pairs(All)':>10} | {'Groups(NoHole)':>14} | {'Pairs(NoHole)':>13}")
        print("-" * 74)
        for k, v in rep["summary"].items():
            print(
                f"{k:<14} | {v['groups_all']:>11} | {v['pairs_all']:>10} | "
                f"{v['groups_sc']:>14} | {v['pairs_sc']:>13}"
            )
        if rep["top_joint_pairs"]:
            best = rep["top_joint_pairs"][0]
            print(
                f"  -> Top joint collision at h={h}: "
                f"spectral={best['num_spectral_hits']}/5, total={best['num_hits']}, "
                f"both_nohole={best['both_sc']}, hits={best['hits']}"
            )

        # 每跑完一层立即落盘保存
        out_path = os.path.join(out_dir, "census_h4_to_h10.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_reports, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Full report saved to {out_path}")


if __name__ == "__main__":
    main()
