"""
精确平面苯系多环芳烃（Polyhex / Benzenoid）全整数枚举器与分子图构造器。

严格校准两个权威国际计数序列：
- OEIS A000228 (全部自由平面 polyhexes):
  h=1..10: 1, 1, 3, 7, 22, 82, 333, 1448, 6572, 30490
- OEIS A018190 (无孔单连通平面 benzenoids):
  h=1..10: 1, 1, 3, 7, 22, 81, 331, 1435, 6505, 30086
"""

from __future__ import annotations
import time
from collections import deque
from multiprocessing import Pool, cpu_count
from typing import Dict, List, Set, Tuple

# 轴向坐标 (q, r) 的 6 个相邻六边形方向
HEX_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (0, -1),
    (1, -1),
)

# 60度斜坐标基下，正六边形相对中心的 6 个碳原子整数偏移
VERT_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (0, -1),
    (1, -1),
)

# D6 对称群在轴向坐标 (q, r) 上的全部 12 种整数线性变换
# 旋转60度: (q, r) -> (-r, q+r); 反射: (q, r) -> (r, q)
def _build_d6_transforms():
    # 表示为 (a, b, c, d): (q, r) -> (a*q + b*r, c*q + d*r)
    rot60 = (0, -1, 1, 1)
    refl = (0, 1, 1, 0)

    def compose(m1, m2):
        a1, b1, c1, d1 = m1
        a2, b2, c2, d2 = m2
        return (
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
        )

    mats = []
    cur = (1, 0, 0, 1)
    for _ in range(6):
        mats.append(cur)
        mats.append(compose(refl, cur))
        cur = compose(rot60, cur)
    assert len(set(mats)) == 12
    return tuple(mats)


D6_TRANSFORMS = _build_d6_transforms()

EXPECTED_A000228 = {
    1: 1,
    2: 1,
    3: 3,
    4: 7,
    5: 22,
    6: 82,
    7: 333,
    8: 1448,
    9: 6572,
    10: 30490,
    11: 143552,
}

EXPECTED_A018190 = {
    1: 1,
    2: 1,
    3: 3,
    4: 7,
    5: 22,
    6: 81,
    7: 331,
    8: 1435,
    9: 6505,
    10: 30086,
    11: 141229,
}


def canonicalize_polyhex(cells: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
    """返回六边形集合在 D6 旋转+反射+平移下的唯一字典序最小规范形。"""
    best = None
    for a, b, c, d in D6_TRANSFORMS:
        pts = [(a * q + b * r, c * q + d * r) for q, r in cells]
        min_q = min(p[0] for p in pts)
        min_r = min(p[1] for p in pts)
        norm = tuple(sorted((q - min_q, r - min_r) for q, r in pts))
        if best is None or norm < best:
            best = norm
    return best


def is_simply_connected(cells: Tuple[Tuple[int, int], ...]) -> bool:
    """判断平面六边形集合是否无内部孔洞（即属于 OEIS A018190）。"""
    cell_set = set(cells)
    min_q = min(q for q, _ in cells) - 1
    max_q = max(q for q, _ in cells) + 1
    min_r = min(r for _, r in cells) - 1
    max_r = max(r for _, r in cells) + 1

    # 从外框左上角 (min_q, min_r) 做 BFS 访问所有外部空格
    start = (min_q, min_r)
    visited = {start}
    queue = deque([start])
    while queue:
        q, r = queue.popleft()
        for dq, dr in HEX_DIRS:
            nq, nr = q + dq, r + dr
            if min_q <= nq <= max_q and min_r <= nr <= max_r:
                nxt = (nq, nr)
                if nxt not in visited and nxt not in cell_set:
                    visited.add(nxt)
                    queue.append(nxt)

    total_box = (max_q - min_q + 1) * (max_r - min_r + 1)
    return len(visited) + len(cell_set) == total_box


def polyhex_to_graph(cells: Tuple[Tuple[int, int], ...]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    将六边形轴向坐标精确转换为分子碳骨架无向图 (verts, edges)。
    顶点坐标为 60度斜坐标整点 (x, y)，完全无浮点误差。
    """
    vert_to_id: Dict[Tuple[int, int], int] = {}
    edge_set: Set[Tuple[int, int]] = set()

    for q, r in cells:
        cx = q - r
        cy = q + 2 * r
        ring_ids = []
        for vx, vy in VERT_OFFSETS:
            v = (cx + vx, cy + vy)
            vid = vert_to_id.get(v)
            if vid is None:
                vid = len(vert_to_id)
                vert_to_id[v] = vid
            ring_ids.append(vid)
        for i in range(6):
            u = ring_ids[i]
            v = ring_ids[(i + 1) % 6]
            if u > v:
                u, v = v, u
            edge_set.add((u, v))

    verts = [None] * len(vert_to_id)
    for coord, vid in vert_to_id.items():
        verts[vid] = coord
    return verts, sorted(edge_set)


def _expand_chunk(chunk: List[Tuple[Tuple[int, int], ...]]) -> Set[Tuple[Tuple[int, int], ...]]:
    out: Set[Tuple[Tuple[int, int], ...]] = set()
    for poly in chunk:
        cell_set = set(poly)
        frontier: Set[Tuple[int, int]] = set()
        for q, r in poly:
            for dq, dr in HEX_DIRS:
                cand = (q + dq, r + dr)
                if cand not in cell_set:
                    frontier.add(cand)
        for cand in frontier:
            new_poly = canonicalize_polyhex(poly + (cand,))
            out.add(new_poly)
    return out


def enumerate_polyhexes(max_h: int, workers: int | None = None) -> Dict[int, List[Tuple[Tuple[int, int], ...]]]:
    """逐层并行生成 h = 1 .. max_h 的全部自由平面 polyhexes。"""
    if workers is None:
        workers = min(cpu_count(), 24)

    levels: Dict[int, List[Tuple[Tuple[int, int], ...]]] = {1: [((0, 0),)]}
    for h in range(2, max_h + 1):
        prev = levels[h - 1]
        if len(prev) < 200 or workers <= 1:
            nxt_set = _expand_chunk(prev)
        else:
            chunk_size = max(1, (len(prev) + workers * 2 - 1) // (workers * 2))
            chunks = [prev[i : i + chunk_size] for i in range(0, len(prev), chunk_size)]
            nxt_set = set()
            with Pool(processes=workers) as pool:
                for part in pool.imap_unordered(_expand_chunk, chunks):
                    nxt_set.update(part)
        levels[h] = sorted(nxt_set)
    return levels


if __name__ == "__main__":
    t0 = time.perf_counter()
    max_h = 10
    levels = enumerate_polyhexes(max_h)
    elapsed = time.perf_counter() - t0
    print(f"Enumerated h=1..{max_h} in {elapsed:.2f}s")
    print(f"{'h':>3} | {'All (A000228)':>14} | {'Expected':>10} | {'NoHole (A018190)':>16} | {'Expected':>10} | Status")
    print("-" * 78)
    for h in range(1, max_h + 1):
        polys = levels[h]
        n_all = len(polys)
        n_sc = sum(1 for p in polys if is_simply_connected(p))
        ok = (n_all == EXPECTED_A000228[h]) and (n_sc == EXPECTED_A018190[h])
        print(
            f"{h:>3} | {n_all:>14} | {EXPECTED_A000228[h]:>10} | "
            f"{n_sc:>16} | {EXPECTED_A018190[h]:>10} | {'OK' if ok else 'MISMATCH!'}"
        )
        assert ok, f"Mismatch at h={h}"
    # 额外核查 h=7 的最大度与二分图基本性质
    for p in levels[7]:
        verts, edges = polyhex_to_graph(p)
        deg = [0] * len(verts)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        assert max(deg) <= 3 and min(deg) == 2
    print("All OEIS A000228 & A018190 counts and graph degree assertions PASSED 100%!")
