"""
生成出版级英文论文矢量插图（SVG）与精简自包含复现数据，并精确计算全偶数双鼓的 Kekulé 结构数。
"""

from __future__ import annotations
import json
import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "verify"))

from enum_polyhex import polyhex_to_graph
from generate_report import (
    BRIDGE_COLOR,
    TILE_COLORS,
    hex_polygon_points,
    recover_raw_tiles_for_drum,
)
from independent_verify import cells_to_graph_independent
from run_full_audit import is_bipartite_and_coloring


def exact_bareiss_det(M: list[list[int]]) -> int:
    """精确大整数 Bareiss 无除法消元行列式（零浮点误差）。"""
    n = len(M)
    A = [row[:] for row in M]
    sign = 1
    prev_piv = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, n):
                if A[r][k] != 0:
                    swap_r = r
                    break
            if swap_r == -1:
                return 0
            A[k], A[swap_r] = A[swap_r], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = A[i][j] * piv - A[i][k] * A[k][j]
                assert num % prev_piv == 0
                A[i][j] = num // prev_piv
            A[i][k] = 0
        prev_piv = piv
    return sign * A[n - 1][n - 1]


def exact_benzenoid_kekule_count(cells) -> int:
    """
    由 Dewar-Longuet-Higgins / Kasteleyn 定理：
    对任意无孔单连通平面苯系图（二分图，二部划分 L, R），
    若 |L| != |R| 则 Kekulé 结构数为 0；否则精确等于 |det(B)|，其中 B 为 L-R 邻接矩阵。
    """
    v, e, adj = cells_to_graph_independent(cells)
    n = len(v)
    col = is_bipartite_and_coloring(n, adj)
    L = [i for i in range(n) if col[i] == 0]
    R = [i for i in range(n) if col[i] == 1]
    if len(L) != len(R):
        return 0
    rmap = {u: idx for idx, u in enumerate(R)}
    B = [[0] * len(R) for _ in range(len(L))]
    for i, u in enumerate(L):
        for w in adj[u]:
            B[i][rmap[w]] = 1
    return abs(exact_bareiss_det(B))


def render_pub_panel(
    cells,
    tile_groups=None,
    width=460,
    height=370,
    panel_label="",
    fill_default="#d8ebe6",
) -> str:
    all_pts = []
    polys = []
    for c in cells:
        q, r = int(c[0]), int(c[1])
        pts = hex_polygon_points(q, r)
        all_pts.extend(pts)
        fill = fill_default
        stroke = "#1b333d"
        if tile_groups is not None:
            tid = -1
            for ti, tg in enumerate(tile_groups):
                if (q, r) in tg:
                    tid = ti
                    break
            fill = TILE_COLORS[tid] if tid >= 0 else BRIDGE_COLOR
        polys.append((pts, fill, stroke))

    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)
    pad = 1.2
    span_x = (max_x - min_x) + 2 * pad
    span_y = (max_y - min_y) + 2 * pad

    top_m = 32.0
    bot_m = 14.0
    scale = min((width - 28.0) / span_x, (height - top_m - bot_m) / span_y)
    ox = (width - (max_x - min_x) * scale) / 2.0
    oy = top_m + (height - top_m - bot_m - (max_y - min_y) * scale) / 2.0

    parts = [
        f'<g>',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#ffffff" stroke="#d9e3e6" stroke-width="1.2"/>',
        f'  <text x="{width/2:.1f}" y="21" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13" font-weight="700" fill="#132a35">{panel_label}</text>',
    ]
    for pts, fill, stroke in polys:
        pstr = " ".join(f"{ox + (x - min_x)*scale:.2f},{oy + (max_y - y)*scale:.2f}" for x, y in pts)
        op = "0.82" if (tile_groups is not None and fill != BRIDGE_COLOR) else "0.96"
        parts.append(
            f'  <polygon points="{pstr}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="1.25" stroke-linejoin="round"/>'
        )
    parts.append("</g>")
    return "\n".join(parts)


def main():
    res_dir = os.path.join(BASE_DIR, "results")
    fig_dir = os.path.join(BASE_DIR, "paper", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(res_dir, "minimal_sunada_graphene_drums.json"), "r", encoding="utf-8") as f:
        drums = json.load(f)
    with open(os.path.join(res_dir, "census_h4_to_h10.json"), "r", encoding="utf-8") as f:
        census = json.load(f)

    # 1. 计算 55 环全偶数碳双鼓 (C210H102) 的精确 Kekulé 结构数
    drum_5way = [d for d in drums if "szeged_v" in d["other_hits"]][0]
    drum_even = [d for d in drums if d["n"] == 210 and d["h"] == 55][0]

    k_even_a = exact_benzenoid_kekule_count(drum_even["cells_a"])
    k_even_b = exact_benzenoid_kekule_count(drum_even["cells_b"])
    print(f"C210H102 (h=55 even-carbon) exact Kekule counts: K(A) = {k_even_a}, K(B) = {k_even_b}")

    # 也检查全部 12 组最小双鼓里的偶数碳分子 Kekulé 结构数
    even_kekule_summary = []
    for idx, d in enumerate(drums):
        if d["n"] % 2 == 0:
            ka = exact_benzenoid_kekule_count(d["cells_a"])
            kb = exact_benzenoid_kekule_count(d["cells_b"])
            even_kekule_summary.append((idx, d["h"], d["n"], d["m"], ka, kb))
            print(f"  drum[{idx}] h={d['h']} n={d['n']} m={d['m']}: K(A)={ka}, K(B)={kb}")

    # 2. 图 1：h=55 最小五重碰撞 Sunada 石墨烯双鼓 (C203H95) — 全英文出版级矢量图
    fc1, t1, fc2, t2 = recover_raw_tiles_for_drum(drum_5way)
    p1a = render_pub_panel(fc1, t1, 460, 380, "(a) Graphene Drum A (h = 55, C203H95)")
    p1b = render_pub_panel(fc2, t2, 460, 380, "(b) Graphene Drum B (h = 55, C203H95, non-isomorphic)")
    fig1 = f"""<svg viewBox="0 0 960 442" width="960" height="442" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">
  <rect x="0" y="0" width="960" height="442" fill="#ffffff"/>
  <g transform="translate(14, 10)">{p1a}</g>
  <g transform="translate(486, 10)">{p1b}</g>
  <g transform="translate(14, 404)" font-family="Helvetica,Arial,sans-serif" font-size="11.5" fill="#2c4652">
    <rect x="0" y="-10" width="14" height="14" rx="2" fill="#1b9e77" fill-opacity="0.82" stroke="#1b333d"/>
    <text x="20" y="1">7 colored blocks: congruent asymmetric 7-hexagon base tiles K (29 carbons each)</text>
    <rect x="470" y="-10" width="14" height="14" rx="2" fill="{BRIDGE_COLOR}" stroke="#1b333d"/>
    <text x="490" y="1">6 pale-gold hexagons: edge-bisecting mirror-fused bridge rings</text>
    <text x="0" y="22" font-size="11" fill="#4f6b78">Exact matrix proof: (T &#x2297; I&#x2082;&#x2089;) L(A) = L(B) (T &#x2297; I&#x2082;&#x2089;), det(T) = &#x2212;32. Identical L, Q, Vertex-Szeged, Edge-PI, and Theta polynomials.</text>
  </g>
</svg>"""
    with open(os.path.join(fig_dir, "fig1_sunada_h55_drums.svg"), "w", encoding="utf-8") as f:
        f.write(fig1)

    # 3. 图 2：h=55 全偶数平衡碳双鼓 (C210H102)
    ec1, et1, ec2, et2 = recover_raw_tiles_for_drum(drum_even)
    p2a = render_pub_panel(ec1, et1, 460, 380, "(a) Even-Carbon Drum A (h = 55, C210H102, 105:105)")
    p2b = render_pub_panel(ec2, et2, 460, 380, "(b) Even-Carbon Drum B (h = 55, C210H102, 105:105)")
    fig2 = f"""<svg viewBox="0 0 960 426" width="960" height="426" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">
  <rect x="0" y="0" width="960" height="426" fill="#ffffff"/>
  <g transform="translate(14, 10)">{p2a}</g>
  <g transform="translate(486, 10)">{p2b}</g>
  <text x="480" y="412" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11.5" fill="#415b67">
    Balanced bipartite (105:105) simply-connected benzenoids sharing identical L, Q, Edge-PI, and Theta polynomials (Kf = 218,318.446933; K(A)={k_even_a:,}, K(B)={k_even_b:,}).
  </text>
</svg>"""
    with open(os.path.join(fig_dir, "fig2_even_closed_shell_h55.svg"), "w", encoding="utf-8") as f:
        f.write(fig2)

    # 4. 图 3：h=9 最小无孔碰撞双例对照（6重距离联合碰撞 C34H18 与 唯一邻接同谱对 C33H17）
    p9_joint = census["9"]["top_joint_pairs"][0]
    p9_adj = census["9"]["summary"]["adj_char"]["sample_pair_sc"]
    p3a = render_pub_panel(p9_joint["cells_a"], None, 440, 235, "(a1) h=9 6-way Distance Collision A (C34H18)", "#d7ece8")
    p3b = render_pub_panel(p9_joint["cells_b"], None, 440, 235, "(a2) h=9 6-way Distance Collision B (C34H18)", "#d7ece8")
    p3c = render_pub_panel(p9_adj[0], None, 440, 235, "(b1) h=9 Unique Adj-Cospectral A (C33H17)", "#e6e2f3")
    p3d = render_pub_panel(p9_adj[1], None, 440, 235, "(b2) h=9 Unique Adj-Cospectral B (C33H17)", "#e6e2f3")
    fig3 = f"""<svg viewBox="0 0 920 515" width="920" height="515" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">
  <rect x="0" y="0" width="920" height="515" fill="#ffffff"/>
  <g transform="translate(12, 10)">{p3a}</g>
  <g transform="translate(468, 10)">{p3b}</g>
  <g transform="translate(12, 265)">{p3c}</g>
  <g transform="translate(468, 265)">{p3d}</g>
</svg>"""
    with open(os.path.join(fig_dir, "fig3_h9_minimal_collisions.svg"), "w", encoding="utf-8") as f:
        f.write(fig3)

    # 保存 Kekulé 结果供论文引用
    kek_out = {
        "c210h102_drum_A_kekule": k_even_a,
        "c210h102_drum_B_kekule": k_even_b,
        "all_even_drums_kekule": [
            {"idx": i, "h": h, "n": n, "m": m, "K_A": ka, "K_B": kb}
            for i, h, n, m, ka, kb in even_kekule_summary
        ],
    }
    with open(os.path.join(res_dir, "kekule_exact.json"), "w", encoding="utf-8") as f:
        json.dump(kek_out, f, indent=2)
    print("Publication SVG figures generated in:", fig_dir)


if __name__ == "__main__":
    main()
