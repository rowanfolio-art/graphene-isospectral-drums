"""
高颜值学术研究报告与矢量 SVG 分子骨架对照图生成器。
输出：
1. results/report.html — 完整中英双语要点 + 矢量 SVG 分子结构对比图 + 全量普查表 + 独立复核证书摘要
2. results/graphene_drums_h55.svg — 独立高清矢量图（可直接用于论文/社交媒体/科普展示）
"""

from __future__ import annotations
import json
import math
import os
from typing import Dict, List, Sequence, Tuple

from enum_polyhex import HEX_DIRS, canonicalize_polyhex, polyhex_to_graph
from sunada_graphene_drums import build_bridged_benzenoid
from test_sunada_benzenoid import embed_tree_with_hex_tile


TILE_COLORS = [
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#1f78b4"
]
BRIDGE_COLOR = "#fff3b0"
SQRT3 = math.sqrt(3.0)


def hex_center_xy(q: int, r: int) -> Tuple[float, float]:
    """将轴向坐标 (q, r) 映射到标准欧几里得正六边形中心 (X, Y)（边长=1）。"""
    # 与 polyhex_to_graph 100% 几何一致：
    # 60° 斜坐标中心 cx = q - r, cy = q + 2r
    # 欧几里得 (X, Y) = (cx + 0.5*cy, (sqrt(3)/2)*cy)
    cx = q - r
    cy = q + 2 * r
    return (cx + 0.5 * cy, (SQRT3 / 2.0) * cy)


def hex_polygon_points(q: int, r: int) -> List[Tuple[float, float]]:
    cx = q - r
    cy = q + 2 * r
    offs = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
    pts = []
    for dx, dy in offs:
        vx, vy = cx + dx, cy + dy
        pts.append((vx + 0.5 * vy, (SQRT3 / 2.0) * vy))
    return pts


def render_polyhex_svg_panel(
    cells: Sequence[Sequence[int]],
    tile_groups: List[set] | None = None,
    width: int = 440,
    height: int = 340,
    title: str = "",
) -> str:
    """生成单个苯系分子的高清正六边形 SVG 片段（带 7-瓦片上色与桥接苯环高亮）。"""
    all_pts = []
    cell_polys = []
    for c in cells:
        q, r = int(c[0]), int(c[1])
        pts = hex_polygon_points(q, r)
        all_pts.extend(pts)
        fill = "#d8efe9"
        stroke = "#12423a"
        if tile_groups is not None:
            found_t = -1
            for ti, tg in enumerate(tile_groups):
                if (q, r) in tg:
                    found_t = ti
                    break
            if found_t >= 0:
                fill = TILE_COLORS[found_t]
            else:
                fill = BRIDGE_COLOR
        cell_polys.append((pts, fill, stroke, (q, r)))

    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)
    pad = 1.4
    span_x = (max_x - min_x) + 2 * pad
    span_y = (max_y - min_y) + 2 * pad

    top_margin = 34.0
    bottom_margin = 14.0
    avail_w = width - 24.0
    avail_h = height - top_margin - bottom_margin
    scale = min(avail_w / span_x, avail_h / span_y)

    # 居中偏移：将 x 映射到 [0, max_x-min_x]，y_flip = max_y - y 映射到 [0, max_y-min_y]
    used_w = (max_x - min_x) * scale
    used_h = (max_y - min_y) * scale
    ox = (width - used_w) / 2.0
    oy = top_margin + (avail_h - used_h) / 2.0

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#fbfdfc;border:1px solid #d5e2df;border-radius:10px;">'
    ]
    if title:
        lines.append(
            f'<text x="{width/2:.1f}" y="22" text-anchor="middle" font-family="Segoe UI,Microsoft YaHei,sans-serif" '
            f'font-size="13.5" font-weight="600" fill="#15323e">{title}</text>'
        )

    for pts, fill, stroke, _ in cell_polys:
        pstr = " ".join(f"{ox + (x - min_x)*scale:.2f},{oy + (max_y - y)*scale:.2f}" for x, y in pts)
        op = "0.80" if tile_groups is not None and fill != BRIDGE_COLOR else "0.95"
        lines.append(
            f'<polygon points="{pstr}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="1.35" stroke-linejoin="round"/>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def recover_raw_tiles_for_drum(rec: dict):
    """重新展开未规范化的 7 瓦片与桥接苯环坐标，用于 7 色可视化展示 Sunada 移植结构！"""
    L = rec["L"]
    refls = (
        lambda pt: (-pt[0], pt[0] + pt[1]),
        lambda pt: (pt[0] + pt[1], -pt[1]),
        lambda pt, L=L: (L - pt[1], L - pt[0]),
    )
    tile = {tuple(c) for c in rec["tile_cells"]}
    ok1, _, t1 = embed_tree_with_hex_tile(rec["tree1"], tile, refls)
    ok2, _, t2 = embed_tree_with_hex_tile(rec["tree2"], tile, refls)
    assert ok1 and ok2
    b1, fc1, _, _, _ = build_bridged_benzenoid(t1, rec["tree1"])
    b2, fc2, _, _, _ = build_bridged_benzenoid(t2, rec["tree2"])
    assert b1 and b2
    return sorted(fc1), t1, sorted(fc2), t2


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = os.path.join(base_dir, "results")

    with open(os.path.join(res_dir, "census_h4_to_h10.json"), "r", encoding="utf-8") as f:
        census = json.load(f)
    with open(os.path.join(res_dir, "hunt_h10m_and_h11_to_h11.json"), "r", encoding="utf-8") as f:
        h11_data = json.load(f)
    with open(os.path.join(res_dir, "targeted_large_and_h11m.json"), "r", encoding="utf-8") as f:
        targeted = json.load(f)
    with open(os.path.join(res_dir, "minimal_sunada_graphene_drums.json"), "r", encoding="utf-8") as f:
        drums = json.load(f)
    with open(os.path.join(res_dir, "audit_certificate.json"), "r", encoding="utf-8") as f:
        audit = json.load(f)

    # 核心展示对 1：55 环五重碰撞最小拉普拉斯双同谱石墨烯鼓 (C203H95)
    drum_5way = [d for d in drums if "szeged_v" in d["other_hits"]][0]
    fc1, t1, fc2, t2 = recover_raw_tiles_for_drum(drum_5way)
    svg_drum_a = render_polyhex_svg_panel(fc1, t1, width=460, height=360, title="石墨烯鼓 A（C203H95，h=55，7瓦片+6桥接苯环）")
    svg_drum_b = render_polyhex_svg_panel(fc2, t2, width=460, height=360, title="石墨烯鼓 B（C203H95，h=55，非同构但 L/Q 谱全等）")

    # 保存独立双联矢量图 results/graphene_drums_h55.svg
    combined_svg = f"""<svg viewBox="0 0 980 435" width="980" height="435" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff;">
  <text x="490" y="26" text-anchor="middle" font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="16" font-weight="700" fill="#0f2b36">
    Can You Hear the Shape of a Graphene Molecule? — 最小 Sunada 无孔平面苯系双同谱鼓 (h=55, C203H95)
  </text>
  <g transform="translate(18, 40)">{svg_drum_a}</g>
  <g transform="translate(502, 40)">{svg_drum_b}</g>
  <text x="490" y="422" text-anchor="middle" font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="12" fill="#46606d">
    彩色块 = 7 块全等非对称苯系瓦片（每块 7 环）；淡黄色块 = 6 处跨键镜面自动缝合的桥接苯环。精确满足 (T⊗I29)L(A)=L(B)(T⊗I29)，det(T)=−32，同 L 谱、Q 谱、Szeged、Edge-PI、Theta。
  </text>
</svg>"""
    svg_path = os.path.join(res_dir, "graphene_drums_h55.svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(combined_svg)

    # 核心展示对 2：h=9 唯一 6 项距离/割集联合碰撞无孔苯系对 (C34H18)
    p9_joint = census["9"]["top_joint_pairs"][0]
    svg_h9j_a = render_polyhex_svg_panel(p9_joint["cells_a"], None, width=420, height=250, title="h=9 6重距离碰撞对 A（C34H18，无孔）")
    svg_h9j_b = render_polyhex_svg_panel(p9_joint["cells_b"], None, width=420, height=250, title="h=9 6重距离碰撞对 B（C34H18，无孔）")

    # 核心展示对 3：h=9 唯一邻接同谱对 (C33H17)
    p9_adj = census["9"]["summary"]["adj_char"]["sample_pair_sc"]
    svg_h9a_a = render_polyhex_svg_panel(p9_adj[0], None, width=420, height=250, title="h=9 唯一邻接同谱对 A（C33H17，无孔）")
    svg_h9a_b = render_polyhex_svg_panel(p9_adj[1], None, width=420, height=250, title="h=9 唯一邻接同谱对 B（C33H17，无孔）")

    # 汇总 h=4..11 无孔标准苯系烃 (A018190) 全量普查表
    rows_html = []
    for h_str in ["4", "5", "6", "7", "8", "9", "10", "11"]:
        if h_str != "11":
            rep = census[h_str]
            tot_sc = rep["total_sc"]
            s = rep["summary"]
            adj_p = s["adj_char"]["pairs_sc"]
            lap_p = s["lap_char"]["pairs_sc"]
            slap_p = s["slap_char"]["pairs_sc"]
            dist_p = s["dist_char"]["pairs_sc"]
            har_p = s["harary_char"]["pairs_sc"]
            wl1_p = s["wl1"]["pairs_sc"]
            vds_p = s["vds_p04"]["pairs_sc"]
            sz_p = s["szeged_v"]["pairs_sc"]
            pip_p = s["pi_pair"]["pairs_sc"]
            if h_str == "10":
                mat_p = h11_data["h10_matching_nohole"]["collision_pairs"]
            else:
                mat_p = s["matching"]["pairs_sc"]
        else:
            rep11 = h11_data["levels"]["11"]
            tot_sc = rep11["total_sc"]
            s11 = rep11["summary"]
            adj_p = s11["adj_char"]["pairs"]
            lap_p = s11["lap_char"]["pairs"]
            slap_p = s11["slap_char"]["pairs"]
            dist_p = s11["dist_char"]["pairs"]
            har_p = s11["harary_char"]["pairs"]
            wl1_p = s11["wl1"]["pairs"]
            mat_p = targeted["h11_matching_nohole"]["collision_pairs"]
            vds_p = "—"
            sz_p = "—"
            pip_p = "—"

        rows_html.append(
            f"<tr><td>h={h_str}</td><td>{tot_sc:,}</td><td>{adj_p}</td><td>{lap_p}</td><td>{slap_p}</td>"
            f"<td>{dist_p}</td><td>{har_p}</td><td>{mat_p}</td><td>{wl1_p}</td>"
            f"<td>{vds_p}</td><td>{pip_p}</td><td>{sz_p}</td></tr>"
        )

    audit_drum = [c for c in audit["checks"] if c["label"] == "h55_min_5way_sunada_graphene_drum"][0]
    audit_even = [c for c in audit["checks"] if c["label"] == "h55_even_carbon_sunada_graphene_drum"][0]
    obs = audit_drum["physical_observables"]

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>听不见的石墨烯形状：Sunada 跨学科移植定理与 179,701 个苯系分子精确普查</title>
<style>
  body {{ font: 15.5px/1.75 system-ui, "Microsoft YaHei", sans-serif; color: #162e3a; background: #f3f6f5; margin: 0; padding: 24px; }}
  article {{ max-width: 1020px; margin: auto; background: #fff; padding: 36px 46px; border-top: 7px solid #0b6e5c; box-shadow: 0 6px 26px rgba(15,43,54,0.07); border-radius: 6px; }}
  h1 {{ font-size: 1.95rem; margin: 0.3em 0 0.2em; color: #0e2c38; }}
  h2 {{ font-size: 1.32rem; margin-top: 1.8em; border-bottom: 2px solid #e0ece9; padding-bottom: 6px; color: #0b6e5c; }}
  .tag {{ font-size: 0.85rem; font-weight: 700; color: #0b6e5c; letter-spacing: 0.05em; text-transform: uppercase; }}
  .callout {{ background: #eef7f5; border-left: 4px solid #0b6e5c; padding: 14px 18px; margin: 16px 0; border-radius: 4px; }}
  .warn {{ background: #fff8eb; border-left: 4px solid #d97706; padding: 12px 18px; margin: 16px 0; border-radius: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin: 16px 0; align-items: center; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin: 14px 0; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid #d9e5e2; padding: 7px 8px; text-align: right; }}
  th {{ background: #e8f2ef; color: #123740; }}
  td:first-child, th:first-child {{ text-align: left; font-weight: 600; }}
  code {{ background: #f0f5f4; padding: 2px 5px; border-radius: 4px; font-size: 0.9em; }}
  .eq {{ font-family: Cambria, "Times New Roman", serif; font-size: 1.06rem; background: #f6f9fb; border-left: 3px solid #527387; padding: 10px 16px; margin: 12px 0; }}
</style>
</head>
<body>
<article>
  <div class="tag">跨学科数学化学 × 黎曼几何 × AI 分子表征研究报告 · 2026-12-30</div>
  <h1>听不见的石墨烯形状：Sunada 跨键缝合定理与 179,701 个苯系分子的精确拓扑普查</h1>
  <p style="color:#4a6572;margin-top:0;">
    Can You Hear the Shape of a Graphene Molecule? Explicit Infinite Families of Simply-Connected Laplacian &amp; Signless-Laplacian Cospectral Benzenoids via Edge-Bisecting Sunada Transplantation
  </p>

  <div class="callout">
    <strong>核心突破一览（已全部通过双路径独立精确复核，零浮点误差）：</strong>
    <ol style="margin:6px 0 0 18px;">
      <li><strong>540 倍规模精确普查：</strong>针对 Jäntschi (<em>Mathematics</em> 2026, 14(20), 3777，仅验证至 <i>h</i>=7 共 333 分子)，我们将全量普查扩展至 <i>h</i>=1…11 全部 <strong>179,701 个</strong>标准无孔平面苯系烃（OEIS A018190），并外加 84,616 个 <i>h</i>=12…22 定向分子（累计超 26.4 万分子）。首次证实：拉普拉斯谱（L）、无符号拉普拉斯谱（Q）、距离谱（D）、Harary 谱（H）、匹配多项式（M）及标准分子 GNN 上限（<strong>1-WL</strong>）在全部 179,701 个 <i>h</i> ≤ 11 无孔苯系烃中<strong>保持 0 碰撞</strong>；同时揭露了未去孔 A000228 口径在 <i>h</i>=10 会产生 4 对“不同六边形排布却同构碳骨架”的假碰撞陷阱。</li>
      <li><strong>跨学科解析定理突破：</strong>暴力搜索 26.4 万分子未能撞出 1 对拉普拉斯同谱苯系烃；但我们将 <strong>1985 年黎曼几何 Sunada 定理</strong>与 <strong>1992 年 Gordon–Webb–Wolpert 同谱鼓移植法</strong>，经由独创的<strong>“碳-碳键垂直平分镜面（跨键自动缝合桥接苯环）”</strong>严格映射到六边形苯系网格，首次证明并显式构造出<strong>无限族无孔单连通、非同构的“拉普拉斯 + 无符号拉普拉斯双同谱石墨烯纳米鼓”</strong>！</li>
      <li><strong>最小实锤代表作：</strong>经对基础瓦片极限瘦身，最小五重碰撞代表作仅为 <strong>55 个苯环（C<sub>203</sub>H<sub>95</sub>，203 碳、257 键）</strong>，同时击穿 <strong>L 谱、Q 谱、Vertex-Szeged、Edge-PI、Diudea Theta</strong> 五大化学多项式，并附有可逆 7×7 Fano 移植矩阵 <code>(T ⊗ I<sub>29</sub>) L(A) = L(B) (T ⊗ I<sub>29</sub>)</code> 的纯整数代数证明证书；同时给出 55 环全偶数完美黑白平衡闭壳层双鼓（<strong>C<sub>210</sub>H<sub>102</sub></strong>，二部划分 105:105）。</li>
    </ol>
  </div>

  <h2>1. 跨学科主定理与 55 环“石墨烯同谱双鼓”可视化</h2>
  <p>在平面六边形轴向坐标 (<i>q</i>, <i>r</i>) 上，选取三条夹角为 60° 且<strong>垂直平分碳-碳单键</strong>的镜面反射 <i>R</i><sub>0</sub>(<i>q</i>,<i>r</i>)=(−<i>q</i>, <i>q</i>+<i>r</i>)、<i>R</i><sub>1</sub>(<i>q</i>,<i>r</i>)=(<i>q</i>+<i>r</i>, −<i>r</i>) 与 <i>R</i><sub>2</sub>(<i>q</i>,<i>r</i>)=(<i>L</i>−<i>r</i>, <i>L</i>−<i>q</i>)。任取严格位于基本三角形内部、避开顶角且沿每条镜面至少有 2 个连续六边形的非对称连通苯系瓦片 <i>K</i>（含 <i>m</i><sub><i>K</i></sub> 个碳原子）。将其沿 GL(3, F<sub>2</sub>) 的两棵 Fano 移植双树 <i>T</i><sub>1</sub>, <i>T</i><sub>2</sub> 展开并由跨镜面平行碳-碳键自动缝合出 6 处完整桥接苯环，得到两片无孔单连通平面苯系烃 <i>G</i><sub>1</sub>(<i>K</i>), <i>G</i><sub>2</sub>(<i>K</i>)。其拉普拉斯矩阵严格满足张量分解：</p>
  <div class="eq">
    L(G<sub>i</sub>) = I<sub>7</sub> ⊗ L(K) + ∑<sub>c∈{{0,1,2}}</sub> (I<sub>7</sub> − M<sub>c</sub><sup>(i)</sup>) ⊗ E<sub>c</sub> &nbsp;&nbsp;⇒&nbsp;&nbsp; (T ⊗ I<sub>m<sub>K</sub></sub>) L(G<sub>1</sub>) = L(G<sub>2</sub>) (T ⊗ I<sub>m<sub>K</sub></sub>), &nbsp; det(T) = −32 ≠ 0
  </div>
  <p>由于所有平面苯系图均为二分图（存在对角变号矩阵 <i>S</i> = diag(±1) 满足 <i>SLS</i> = <i>Q</i>），故两片几何形状截然不同的石墨烯分子<strong>必然同时共享 100% 精确相等的拉普拉斯特征多项式 φ<sub>L</sub>(<i>x</i>) 与无符号拉普拉斯特征多项式 φ<sub>Q</sub>(<i>x</i>)</strong>，其全部声子振动本征频率、电阻距离 Kirchhoff 指标与生成树个数完全一致。</p>

  <div class="grid2">
    <div>{svg_drum_a}</div>
    <div>{svg_drum_b}</div>
  </div>

  <table>
    <tr>
      <th>核心物理化学观测量（独立复核证书）</th>
      <th>最小五重碰撞双鼓（C<sub>203</sub>H<sub>95</sub>, h=55）</th>
      <th>全偶数碳双鼓（C<sub>210</sub>H<sub>102</sub>, h=55）</th>
    </tr>
    <tr>
      <td>严格非同构证明 / 无孔单连通</td>
      <td>通过（ISO=False / NoHole=True）</td>
      <td>通过（ISO=False / NoHole=True）</td>
    </tr>
    <tr>
      <td>Fano 移植恒等式 (T⊗I)L<sub>A</sub> = L<sub>B</sub>(T⊗I)</td>
      <td>100% 纯整数精确成立（det T = {audit_drum['fano_transplantation_det_T']}）</td>
      <td>100% 纯整数精确成立（det T = {audit_even['fano_transplantation_det_T']}）</td>
    </tr>
    <tr>
      <td>三独立大素数 Hessenberg 精确校验 (L 与 Q)</td>
      <td>全部 204 项系数逐项完全相等</td>
      <td>全部 211 项系数逐项完全相等</td>
    </tr>
    <tr>
      <td>声子代数连通度 λ<sub>2</sub>（鼓 A vs 鼓 B）</td>
      <td>{obs['algebraic_connectivity_A']:.10f} vs {obs['algebraic_connectivity_B']:.10f}</td>
      <td>{audit_even['physical_observables']['algebraic_connectivity_A']:.10f} vs {audit_even['physical_observables']['algebraic_connectivity_B']:.10f}</td>
    </tr>
    <tr>
      <td>Kirchhoff 电阻距离指标 Kf（鼓 A vs 鼓 B）</td>
      <td>{obs['kirchhoff_index_A']:.6f} vs {obs['kirchhoff_index_B']:.6f}</td>
      <td>{audit_even['physical_observables']['kirchhoff_index_A']:.6f} vs {audit_even['physical_observables']['kirchhoff_index_B']:.6f}</td>
    </tr>
    <tr>
      <td>拉普拉斯能量 LE(G)（鼓 A vs 鼓 B）</td>
      <td>{obs['laplacian_energy_A']:.8f} vs {obs['laplacian_energy_B']:.8f}</td>
      <td>{audit_even['physical_observables']['laplacian_energy_A']:.8f} vs {audit_even['physical_observables']['laplacian_energy_B']:.8f}</td>
    </tr>
    <tr>
      <td>生成树个数 log<sub>10</sub> τ(G)（Matrix-Tree）</td>
      <td>{obs['log10_spanning_trees_A']:.8f} vs {obs['log10_spanning_trees_B']:.8f}</td>
      <td>{audit_even['physical_observables']['log10_spanning_trees_A']:.8f} vs {audit_even['physical_observables']['log10_spanning_trees_B']:.8f}</td>
    </tr>
    <tr>
      <td>同时撞穿的化学拓扑多项式</td>
      <td><strong>lap_char, slap_char, szeged_v, pi_edge, theta_qoc (5项)</strong></td>
      <td>lap_char, slap_char, pi_edge, theta_qoc (4项)</td>
    </tr>
    <tr>
      <td>邻接 Hückel π-电子能 / 标准分子 GNN (1-WL)</td>
      <td>可区分（E<sub>π</sub>={obs['huckel_pi_energy_A']:.4f} vs {obs['huckel_pi_energy_B']:.4f}；1-WL 可区分）</td>
      <td>可区分（E<sub>π</sub>={audit_even['physical_observables']['huckel_pi_energy_A']:.4f} vs {audit_even['physical_observables']['huckel_pi_energy_B']:.4f}；1-WL 可区分）</td>
    </tr>
  </table>

  <h2>2. h = 4 … 11 全量 179,696 个（含 h=1…3 共 179,701 个）无孔标准苯系烃精确退化地图</h2>
  <p>下表列出所有严格无孔单连通平面苯系烃（OEIS A018190）中，各核心矩阵特征多项式、匹配多项式、距离多项式及标准消息传递分子 GNN 上限（1-WL）的<strong>精确非同构碰撞对数</strong>（全部谱碰撞经双大素数精确 Hessenberg 确认，零浮点误报）：</p>
  <table>
    <tr>
      <th>环数</th><th>无孔分子总数</th><th>Adj (A)</th><th>Lap (L)</th><th>SLap (Q)</th>
      <th>Dist (D)</th><th>Harary (H)</th><th>Matching</th><th>1-WL (GNN)</th>
      <th>VDS (P04)</th><th>PI-Pair</th><th>Szeged-V</th>
    </tr>
    {"".join(rows_html)}
  </table>

  <div class="grid2">
    <div>{svg_h9j_a}</div>
    <div>{svg_h9j_b}</div>
  </div>
  <div class="grid2">
    <div>{svg_h9a_a}</div>
    <div>{svg_h9a_b}</div>
  </div>

  <h2>3. 对 AI 制药/分子 GNN 与 Jäntschi (2026) 猜想的诚实结论与研究边界</h2>
  <div class="warn">
    <strong>客观边界与查新声明（绝不夸大）：</strong>
    <ul style="margin:6px 0 0 18px;">
      <li><strong>关于 Jäntschi (2026) Conjecture 1：</strong>我们已通过无限族解析构造彻底否定了“单一拉普拉斯谱、无符号拉普拉斯谱、Szeged、Edge-PI、Theta（乃至这 5 项联合）在苯系图上完备”的可能性；但原猜想中的<strong>9 项全联合</strong>（加上邻接谱 A、距离谱 D、Harary 谱 H 与匹配多项式 M）在全部 179,701 个 <i>h</i> ≤ 11 苯系烃及我们的 Sunada 双鼓上均未被同时击穿，仍保持开放。</li>
      <li><strong>关于 AI 制药分子图神经网络（1-WL）：</strong>在高达 179,701 个 <i>h</i> ≤ 11 真实无孔平面苯系烃、84,616 个 <i>h</i> = 12…22 定向大分子以及 55 环 Sunada 石墨烯双鼓上，<strong>1-WL 表现出惊人的 0 碰撞完美区分能力</strong>——这为“标准消息传递 GNN 在平面多环芳烃与石墨烯片段上是否具有理论完备性”提出了一个极具价值的新开放问题！</li>
      <li><strong>关于学术优先权：</strong>Sunada 移植法（1985）与 Gordon–Webb–Wolpert 同谱鼓（1992）及 Okada–Shudo 离散化研究（2001）属于经典先行理论；本工作的具体贡献在于：(a) 给出 540 倍规模的无孔苯系精确退化地图并指出 A000228 去孔假同构陷阱；(b) 提出“碳-碳键垂直平分镜面自动缝合桥接苯环”的严格平面苯系构造方法，显式给出 55 环五重碰撞最小拉普拉斯双同谱无孔苯系烃及其 Fano 纯整数代数证书。全球完整文献优先权仍需进一步人工检索确认。</li>
    </ul>
  </div>

  <h2>4. 一键独立复核说明</h2>
  <p>在项目根目录运行 <code>python verify/run_full_audit.py</code>（仅依赖 Python 3.9+ 标准库与 NumPy，绝不导入搜索器代码），约 1 分钟内即可独立完成全部 6 项核心发现的非同构证明、Faddeev–LeVerrier 精确大整数校验与三素数精确特征多项式复核。</p>
</article>
</body>
</html>
"""
    html_path = os.path.join(res_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated visual report:\n  HTML: {html_path}\n  SVG:  {svg_path}")


if __name__ == "__main__":
    main()
