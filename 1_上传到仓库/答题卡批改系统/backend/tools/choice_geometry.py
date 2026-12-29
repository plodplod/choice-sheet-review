# -*- coding: utf-8 -*-
"""选择题答题卡几何工具（新一轮：只做选择题 / 矩形裁+边距矩阵图）。

提供：
- 矩阵四角圆环定位点的检测（原图 / 裁剪图通用，跨分辨率自适应）
- 4 角圆环的规范朝向判定（8 种映射 + 版面模板互相关）
- 对齐到“矩形裁 + 5% 边距”的裁剪视图（不透视重采样，保持原像素）
- 从干净 PDF 栅格提取 235 个气泡 → 60 道选择题的完整版式（3/6/3/4/7 选项）

规范画布 CANVAS：等于干净栅格按 ring 四角外接矩形 + pad 裁出的图（1135x1807）。
模板坐标 = 裁剪视图内的归一化坐标；四角 ring 中心 anchor 坐标为固定值。
"""
import math
import itertools
import numpy as np
import cv2

# 规范画布（= 干净 PDF 栅格按“四角 ring AABB + pad”裁出，见 pdf2template.py）
CANVAS_W, CANVAS_H = 1135, 1807
# ring 中心在规范画布中的归一化坐标（pad = ring 外接框半宽 + 5% 短边）
PAD_X = 0.085345  # 96.85 / 1134.8
PAD_Y = 0.053604  # 96.85 / 1806.7
ANCHOR_NORM = [(PAD_X, PAD_Y), (1 - PAD_X, PAD_Y),
               (1 - PAD_X, 1 - PAD_Y), (PAD_X, 1 - PAD_Y)]
MARGIN_RATIO = 0.05  # 与 crop_cards.py 的矩形裁边距一致


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(path)
    return ok


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------------- 圆环定位点检测 ----------------
def ring_candidates(g):
    """连通域法找圆环定位点（外环低填充率、近似圆形、有同心内环）。"""
    H, W = g.shape
    L = max(H, W)
    blur = cv2.GaussianBlur(g, (3, 3), 0)
    _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(
        (b > 0).astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw <= 0 or bh <= 0:
            continue
        comps.append(dict(x=float(cents[i][0]), y=float(cents[i][1]),
                          bw=int(bw), bh=int(bh), area=int(area),
                          fill=area / float(bw * bh)))
    lo, hi = max(12, 0.010 * L), 0.080 * L
    rmin = max(0.012 * L, 26.0)
    maxdim = max(120.0, 0.06 * L)
    cands = []
    by_center = {}
    for c in comps:
        by_center.setdefault((round(c['x'] / 5), round(c['y'] / 5)), []).append(c)
    for c in comps:
        if not (0.14 <= c['fill'] <= 0.38):
            continue
        if not (0.78 <= c['bw'] / max(c['bh'], 1) <= 1.30):
            continue
        s = max(c['bw'], c['bh'])
        if not (lo <= s <= hi):
            continue
        if c['area'] < max(80.0, rmin * rmin * 0.05):
            continue
        # 同中心找内环 / 中心点：内连通域面积 0.25~0.80 且中心距 <= 0.12*s
        has_inner = False
        for d in comps:
            if d is c:
                continue
            if not (0.25 * c['area'] <= d['area'] <= 0.80 * c['area']):
                continue
            if math.hypot(d['x'] - c['x'], d['y'] - c['y']) <= 0.13 * s:
                has_inner = True
                break
        if has_inner and s <= maxdim:
            cands.append(c)
    cands.sort(key=lambda z: -z['area'])
    ded = []
    for c in cands:
        if all(math.hypot(c['x'] - d['x'], c['y'] - d['y']) > max(c['bw'], d['bw']) * 0.75
               for d in ded):
            ded.append(c)
    return ded


def ring_candidates_hough(g):
    """Hough 圆环兜底：圆环与矩阵边框/纸边粘连时连通域法会漏检。
    输出与 ring_candidates 同构的候选（fill 置 0.25 供后续几何筛选）。"""
    H, W = g.shape
    L = max(H, W)
    s = min(1.0, 1000.0 / L)
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    Ls = max(small.shape)
    blur = cv2.GaussianBlur(small, (5, 5), 1.2)
    rmin = max(8, int(0.012 * Ls))
    rmax = max(rmin + 4, int(0.030 * Ls))
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin * 2.2,
                               param1=120, param2=32,
                               minRadius=rmin, maxRadius=rmax)
    out = []
    if circles is None:
        return out
    for c in circles[0][:80]:
        cx, cy, r = c[0] / s, c[1] / s, c[2] / s
        # 同心结构确认：环内/外至少有多个深色轮廓，这里仅保留半径与圆环相符者
        if not (0.012 * L <= r <= 0.032 * L):
            continue
        if not (0.02 * W <= cx <= 0.98 * W and 0.02 * H <= cy <= 0.98 * H):
            continue
        out.append(dict(x=float(cx), y=float(cy), bw=int(2 * r), bh=int(2 * r),
                        area=int(3.14 * r * r * 0.25), fill=0.25))
    return out


def _merge_cands(a, b):
    out = list(a)
    for c in b:
        if all(math.hypot(c['x'] - d['x'], c['y'] - d['y']) >
               max(c['bw'], c['bh'], d['bw'], d['bh']) * 0.55 for d in out):
            out.append(c)
    return out


def order_quad(P):
    tl = min(P, key=lambda p: p[0] + p[1])
    br = max(P, key=lambda p: p[0] + p[1])
    tr = max(P, key=lambda p: p[0] - p[1])
    bl = min(P, key=lambda p: p[0] - p[1])
    return [tl, tr, br, bl]


def quad_area(q):
    return abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]
                   for i in range(4))) / 2.0


def _angle(q, i):
    p, a, b_ = q[i], q[(i - 1) % 4], q[(i + 1) % 4]
    v1 = (a[0] - p[0], a[1] - p[1])
    v2 = (b_[0] - p[0], b_[1] - p[1])
    m = math.hypot(*v1) * math.hypot(*v2)
    if not m:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / m))))


def cyclic_order(P):
    cx = sum(p[0] for p in P) / len(P)
    cy = sum(p[1] for p in P) / len(P)
    return sorted(P, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def flatten_light(g):
    """缩图估计纸面亮度，按局部背景做除法，消除缓变阴影。"""
    h, w = g.shape
    scale = min(1., 320 / max(h, w))
    small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(small, np.ones((9, 9), np.uint8))
    bg = cv2.GaussianBlur(bg, (15, 15), 3)
    return cv2.divide(g, cv2.resize(np.maximum(bg, 25), (w, h)), scale=245)


def nested_rings(g):
    length = max(g.shape)
    scale = min(1., 1800 / length)
    small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, mask = cv2.threshold(flatten_light(small), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for i, cnt in enumerate(contours):
        child = tree[0, i, 2]
        if child < 0 or tree[0, child, 2] < 0:
            continue
        (x, y), (w, h), _ = cv2.minAreaRect(cnt)
        size = max(w, h)
        if not max(9, .009 * length * scale) <= size <= .075 * length * scale:
            continue
        if min(w, h) < .57 * size or cv2.contourArea(cnt) < .6 * w * h:
            continue
        (cx, cy), dims, _ = cv2.minAreaRect(contours[child])
        if math.hypot(x-cx, y-cy) > .1 * size or not .32 < max(dims)/size < .96:
            continue
        candidates.append(dict(x=x/scale, y=y/scale, bw=size/scale, bh=size/scale,
                               area=w*h/scale**2, fill=.25))
    return _merge_cands([], sorted(candidates, key=lambda c: -c['area']))


def find_ring_quad(g):
    """在（可能是任意方向的）原图中找 4 个矩阵角 ring，返回
    (quad_pts_tltrbrbl_image_coords, ring_sizes, candidates)。找不到返回 None。"""
    H, W = g.shape
    # 先匹配嵌套轮廓，外圈与边框相连时仍可利用内圈。
    cands = nested_rings(g)
    best, used = _ring_quad_from_cands(cands, H, W)
    if best is not None:
        return best[1], best[2], used
    cands = _merge_cands(cands, ring_candidates(g))
    best, used = _ring_quad_from_cands(cands, H, W)
    if best is None:
        # 兜底 1：只有 3 个环可见（第 4 个与纸边/阴影粘连被漏检）时，
        # 用三个环估计第四角位置，再用环模板局部匹配补全。
        extra = _complete_ring_from_three(g, cands, H, W)
        if extra is not None:
            q, ss, used = extra
            return q, ss, used
        # 兜底 2：合并 Hough 圆环候选后再选矩形
        used = _merge_cands(cands, ring_candidates_hough(g))
        best, _ = _ring_quad_from_cands(used, H, W)
    if best is None or len(used) < 4:
        return None
    _, q, ss = best
    return q, ss, used


def _complete_ring_from_three(g, cands, H, W):
    """从 3 个可靠圆环估计第 4 角（平行四边形近似），局部模板匹配补全。"""
    if len(cands) < 3:
        return None
    for combo in itertools.combinations(range(min(len(cands), 8)), 3):
        pts = [(cands[i]['x'], cands[i]['y']) for i in combo]
        pairs = [((0, 1), 0), ((1, 2), 1), ((0, 2), 2)]
        dd = [((pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2, a, b)
              for (a, b), _ in pairs]
        d2, a, b = max(dd)
        r = 3 - a - b
        e1 = math.hypot(pts[a][0] - pts[r][0], pts[a][1] - pts[r][1])
        e2 = math.hypot(pts[b][0] - pts[r][0], pts[b][1] - pts[r][1])
        if min(e1, e2) < 1:
            continue
        # 三点须构成矩形的一半：斜边 ≈ 两直角边平方和，两边比 0.42~0.74
        if not (0.80 <= d2 / (e1 * e1 + e2 * e2) <= 1.20):
            continue
        if not (0.42 <= min(e1, e2) / max(e1, e2) <= 0.74):
            continue
        est = (pts[a][0] + pts[b][0] - pts[r][0], pts[a][1] + pts[b][1] - pts[r][1])
        if not (5 < est[0] < W - 5 and 5 < est[1] < H - 5):
            continue
        s = max(cands[i]['bw'] for i in combo)
        # 用已知环（直角顶点 r）的局部图作为环模板
        half = max(8, int(round(0.70 * s)))
        cx, cy = pts[r]
        tx0, ty0 = int(round(cx - half)), int(round(cy - half))
        if tx0 < 0 or ty0 < 0 or tx0 + 2 * half >= W or ty0 + 2 * half >= H:
            continue
        patch = g[ty0:ty0 + 2 * half, tx0:tx0 + 2 * half]
        if patch.std() < 1:
            continue
        rad = max(int(round(2.2 * s)), int(round(0.06 * max(H, W))))
        rx0 = int(max(0, est[0] - rad))
        ry0 = int(max(0, est[1] - rad))
        rx1 = int(min(W, est[0] + rad))
        ry1 = int(min(H, est[1] + rad))
        roi = g[ry0:ry1, rx0:rx1]
        bestm = None
        for k in (0.85, 0.95, 1.0, 1.05, 1.15):
            pw = max(8, int(round(patch.shape[1] * k)))
            t = cv2.resize(patch, (pw, pw), interpolation=cv2.INTER_AREA)
            if t.shape[0] >= roi.shape[0] or t.shape[1] >= roi.shape[1]:
                continue
            res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
            mn, mx, mnl, mxl = cv2.minMaxLoc(res)
            sc = float(mx)
            c = (rx0 + mxl[0] + t.shape[1] / 2.0, ry0 + mxl[1] + t.shape[0] / 2.0)
            if bestm is None or sc > bestm[0]:
                bestm = (sc, c)
        if bestm is None or bestm[0] < 0.45:
            continue
        newc = dict(x=float(bestm[1][0]), y=float(bestm[1][1]),
                    bw=int(s), bh=int(s), area=int(3.14 * s * s * 0.06), fill=0.25)
        cand4 = [cands[i] for i in combo] + [newc]
        bb, _ = _ring_quad_from_cands(cand4, H, W)
        if bb is not None:
            _, q, ss = bb
            return q, ss, cand4
    return None


def _ring_quad_from_cands(cands, H, W):
    if len(cands) < 4:
        return None, cands
    P = [(c['x'], c['y']) for c in cands[:14]]
    sizes = [max(c['bw'], c['bh']) for c in cands[:14]]
    best = None
    for combo in itertools.combinations(range(len(P)), 4):
        q = cyclic_order([P[i] for i in combo])
        if len(set(q)) != 4:
            continue
        if any(not (64 <= _angle(q, i) <= 116) for i in range(4)):
            continue
        e = [math.hypot(q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1])
             for i in range(4)]
        short_, long_ = (e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0
        asp = min(short_, long_) / max(short_, long_)
        if not (0.42 <= asp <= 0.74):
            continue
        ss = [sizes[i] for i in combo]
        if max(ss) / max(min(ss), 1.0) > 2.25:
            continue
        A = quad_area(q)
        if A < 0.03 * W * H:
            continue
        if best is None or A > best[0]:
            best = (A, q, ss)
    return best, cands


# ---------------- 朝向判定（8 种映射，版面参考图 NCC） ----------------
_REF_CACHE = {}


def load_ref(ref_path):
    if not ref_path:
        return None
    if ref_path in _REF_CACHE:
        return _REF_CACHE[ref_path]
    ref = cv2.imdecode(np.fromfile(ref_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        return None
    ref = cv2.GaussianBlur(ref, (5, 5), 0).astype(np.float32)
    ref = ref - ref.mean()
    n = float(np.sqrt((ref * ref).sum()) + 1e-6)
    _REF_CACHE[ref_path] = (ref / n, ref.shape[1], ref.shape[0])
    return _REF_CACHE[ref_path]


def canonical_labeling(g, quad, ref_path):
    """quad 为 4 个点（任意顺序）；返回 (labeling_tltrbrbl, score)。
    labeling 按规范画布 tl,tr,br,bl 顺序给出原图坐标点。"""
    ref = load_ref(ref_path)
    if ref is None:
        # 无参考图时退化为“长边竖直 + 左上最小”的规则
        q = order_quad(quad)
        return q, 0.0
    ref_img, rw, rh = ref
    H, W = g.shape
    s = min(1.0, 640.0 / max(H, W))
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) \
        if s < 1 else g
    small = flatten_light(small)
    cyc = cyclic_order(quad)
    dst = np.float32([[x * rw, y * rh] for (x, y) in ANCHOR_NORM])
    best = None
    for start in range(4):
        for direction in (1, -1):
            idx = [(start + direction * i) % 4 for i in range(4)]
            src4 = np.float32([[cyc[j][0] * s, cyc[j][1] * s] for j in idx])
            M = cv2.getPerspectiveTransform(src4, dst)
            warped = cv2.warpPerspective(small, M, (rw, rh), flags=cv2.INTER_AREA,
                                         borderValue=255)
            wf = cv2.GaussianBlur(warped, (5, 5), 0).astype(np.float32)
            wf = wf - wf.mean()
            n = float(np.sqrt((wf * wf).sum()) + 1e-6)
            score = float((wf / n * ref_img).sum())
            if best is None or score > best[0]:
                best = (score, [cyc[j] for j in idx])
    return best[1], best[0]


# ---------------- 旋转 + 矩形裁 ----------------
def rotate_cw(img, k):
    k %= 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rotate_point(pt, k, W, H):
    x, y = pt
    for _ in range(k % 4):
        x, y = H - 1 - y, x
        W, H = H, W
    return (x, y)


def crop_quad_view(img_bgr, quad_tltrbrbl, sizes, margin_ratio=MARGIN_RATIO):
    """把原图旋转到规范竖版后做 矩形裁+边距，返回 (crop, corners_in_crop, k)。"""
    H, W = img_bgr.shape[:2]
    # 先用原图坐标系确定 k：比较 top 边与 left 边在经过 k 后的方向
    best_k, _ = _find_k(img_bgr, quad_tltrbrbl)
    rot = rotate_cw(img_bgr, best_k)
    H2, W2 = rot.shape[:2]
    pts = [rotate_point(p, best_k, W, H) for p in quad_tltrbrbl]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    half = (sum(sizes) / len(sizes)) / 2.0 if sizes else 33.0
    short_side = ((max(xs) - min(xs)) + (max(ys) - min(ys))) / 2.0
    margin = margin_ratio * short_side
    pad = half + margin
    x0 = int(max(0, math.floor(min(xs) - pad)))
    y0 = int(max(0, math.floor(min(ys) - pad)))
    x1 = int(min(W2, math.ceil(max(xs) + pad)))
    y1 = int(min(H2, math.ceil(max(ys) + pad)))
    crop = rot[y0:y1, x0:x1]
    corners = np.float32([[p[0] - x0, p[1] - y0] for p in pts])
    return crop, corners, best_k


def _find_k(img_bgr, quad_tltrbrbl):
    """确定 90° 顺时针旋转次数 k：旋转后 TL 左上、TR 右上、BL 左下。"""
    H, W = img_bgr.shape[:2]
    for k in range(4):
        ww, hh = W, H
        pts = []
        for (x, y) in quad_tltrbrbl:
            xx, yy = x, y
            w_, h_ = W, H
            for _ in range(k):
                xx, yy = h_ - 1 - yy, xx
                w_, h_ = h_, w_
            pts.append((xx, yy))
        tl, tr, br, bl = pts
        if abs(tr[1] - tl[1]) < abs(tr[0] - tl[0]) and abs(bl[0] - tl[0]) < abs(bl[1] - tl[1]) \
                and tr[1] < bl[1] and tl[0] < br[0]:
            return k, pts
    return 0, quad_tltrbrbl


# ---------------- 气泡提取 + 版式（仅干净栅格使用） ----------------
Q_LAYOUT = {
    # block_x_order: 0=左(x≈1041..1224), 1=中(1355..1538), 2=右(1668..1852)
    # 每个 block 的 y 段（自上而下）对应的题号区间（左->右 题号递减）
    0: [(56, 60), (61, 65)],
    1: [(31, 35), (36, 40), (41, 45), (46, 50), (51, 55)],
    2: [(1, 5), (6, 10), (11, 15), (16, 20), (26, 30)],
}


def detect_bubbles_clean(img_gray):
    """干净栅格上检测全部气泡（竖胶囊），返回 [(cx, cy, w, h)] 左到右、上到下。"""
    H, W = img_gray.shape
    blur = cv2.GaussianBlur(img_gray, (3, 3), 0)
    _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours((b > 0).astype(np.uint8) * 255,
                               cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (24 <= w <= 45 and 42 <= h <= 66):
            continue
        if not (1.25 <= h / max(w, 1) <= 2.0):
            continue
        area = cv2.contourArea(c)
        if not (0.6 * w * h <= area <= 0.98 * w * h):
            continue
        cx, cy = x + w / 2, y + h / 2
        if not (0.25 * W < cx < 0.75 * W and 0.05 * H < cy < 0.65 * H):
            continue
        cands.append((cx, cy, w, h))
    cands.sort(key=lambda z: -(z[2] * z[3]))
    keep = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) > 14 for k in keep):
            keep.append(c)
    keep.sort(key=lambda z: (z[0], z[1]))
    return keep


def group_bubbles(bubbles):
    """把 235 个气泡按列/段分组为 60 题，返回 {qid: [(label, cx, cy, w, h), ...]}。"""
    cols = []
    for c in sorted(bubbles, key=lambda z: z[0]):
        for col in cols:
            if abs(c[0] - np.mean([x[0] for x in col])) <= 18:
                col.append(c)
                break
        else:
            cols.append([c])
    cols.sort(key=lambda col: np.mean([c[0] for c in col]))
    assert len(cols) == 15, f"expected 15 columns, got {len(cols)}"
    result = {}
    for bi in range(3):
        block_cols = cols[bi * 5:(bi + 1) * 5]
        segs_by_col = []
        for col in block_cols:
            ys = sorted([c[1] for c in col])
            segs, cur = [], [ys[0]]
            for y in ys[1:]:
                if y - cur[-1] > 80:
                    segs.append(cur)
                    cur = [y]
                else:
                    cur.append(y)
            segs.append(cur)
            segs_by_col.append(segs)
        nseg = len(segs_by_col[0])
        for si in range(nseg):
            qlo, qhi = Q_LAYOUT[bi][si]
            # x 从左到右 对应题号从大到小
            x_ids = list(range(qhi, qlo - 1, -1))
            assert len(x_ids) == 5, (bi, si, qlo, qhi)
            for ci, col in enumerate(block_cols):
                qid = x_ids[ci]
                seg_ys = segs_by_col[ci][si]
                bubs = sorted([c for c in col if any(abs(c[1] - y) < 1e-6 for y in seg_ys)],
                              key=lambda z: z[1])
                assert len(bubs) == len(seg_ys), (qid, len(bubs), len(seg_ys))
                labels = [chr(ord('A') + j) for j in range(len(bubs))]
                result[f"q{qid}"] = [(labels[j], bubs[j][0], bubs[j][1], bubs[j][2], bubs[j][3])
                                     for j in range(len(bubs))]
    assert len(result) == 60, len(result)
    return result


def canonical_crop_params(ring_info):
    """返回干净栅格上规范裁剪视图的 (x0, y0, Wc, Hc, pad)。"""
    tl, tr, br, bl = [ring_info[k] for k in ('tl', 'tr', 'br', 'bl')]
    size = ring_info['size']
    rw = ((br[0] - bl[0]) + (tr[0] - tl[0])) / 2.0
    rh = ((bl[1] - tl[1]) + (br[1] - tr[1])) / 2.0
    pad = size / 2.0 + MARGIN_RATIO * (rw + rh) / 2.0
    return tl[0] - pad, tl[1] - pad, rw + 2 * pad, rh + 2 * pad, pad


def build_choice_template(clean_img, ring_info):
    """用干净栅格构建选择题模板（规范裁剪视图坐标系）。
    ring_info: {tl,tr,br,bl 中心 (x,y), size} 干净栅格像素坐标。"""
    H, W = clean_img.shape[:2]
    g = gray(clean_img)
    if ring_info is None:
        quad, sizes, _ = find_ring_quad(g)
        tl, tr, br, bl = quad
        ring_info = {'tl': tl, 'tr': tr, 'br': br, 'bl': bl,
                     'size': sum(sizes) / len(sizes)}
    size = ring_info['size']
    x0, y0, Wc, Hc, pad = canonical_crop_params(ring_info)
    bubbles = detect_bubbles_clean(g)
    grouped = group_bubbles(bubbles)
    regions = []
    for qid in sorted(grouped, key=lambda s: int(s[1:])):
        opts = []
        for (label, cx, cy, bw, bh) in grouped[qid]:
            bx = cx - bw / 2.0
            by = cy - bh / 2.0
            opts.append({"label": label,
                         "x": round((bx - x0) / Wc, 6),
                         "y": round((by - y0) / Hc, 6),
                         "w": round(bw / Wc, 6),
                         "h": round(bh / Hc, 6)})
        qnum = int(qid[1:])
        regions.append({"qid": qid, "type": "choice", "options": opts,
                        "multi": False, "score": 1.0 if qnum <= 50 else 2.0,
                        "answer": []})
    return {
        "name": "english_midterm_choice",
        "description": "2026-2027 七年级英语期中 选择题（1-65，除21-25听填）仅选择题矩阵；坐标为矩形裁+5%边距视图归一化",
        "page": {"w": CANVAS_W, "h": CANVAS_H},
        "has_expression": False,
        "score_total": 75,
        "layout": {"questions": 60, "bubbles": 235,
                   "option_counts": {"3": 30, "6": 5, "4": 20, "7": 5},
                   "excluded": "q21-q25 (听填信息, 不在矩阵中)"},
        "anchors": [{"name": n, "x": round(ANCHOR_NORM[i][0], 6),
                     "y": round(ANCHOR_NORM[i][1], 6),
                     "w": round(size / Wc, 6), "h": round(size / Hc, 6)}
                    for i, n in enumerate(("tl", "tr", "br", "bl"))],
        "regions": regions,
    }


def norm_boxes_to_pixels(box_norm, W, H):
    """[x,y,w,h] 归一化 -> 像素框 (x1,y1,x2,y2)。"""
    x, y, w, h = box_norm
    return (x * W, y * H, (x + w) * W, (y + h) * H)


def template_to_yolo_boxes(template, W, H, anchors_px):
    """template（规范裁剪视图坐标）+ 实测 4 角 ring 像素坐标 -> 当前图的 YOLO 框。
    anchors_px: tl,tr,br,bl 的 (x,y)（当前图像坐标系，顺序 tl,tr,br,bl）。"""
    src = np.float32([[a['x'] * W, a['y'] * H] for a in template["anchors"]])
    dst = np.float32(anchors_px)
    M = cv2.getPerspectiveTransform(src, dst)
    boxes = []
    # anchor 类（圆环外接框）
    for a in template["anchors"]:
        x1, y1, x2, y2 = norm_boxes_to_pixels([a['x'] - a['w'] / 2, a['y'] - a['h'] / 2,
                                               a['w'], a['h']], W, H)
        corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        tp = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
        nx0, ny0 = tp[:, 0].min(), tp[:, 1].min()
        nx1, ny1 = tp[:, 0].max(), tp[:, 1].max()
        boxes.append((0, nx0, ny0, nx1, ny1))
    for region in template["regions"]:
        for opt in region.get("options", []):
            x1 = opt['x'] * W
            y1 = opt['y'] * H
            x2 = (opt['x'] + opt['w']) * W
            y2 = (opt['y'] + opt['h']) * H
            corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
            tp = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
            nx0, ny0 = tp[:, 0].min(), tp[:, 1].min()
            nx1, ny1 = tp[:, 0].max(), tp[:, 1].max()
            boxes.append((1, nx0, ny0, nx1, ny1))
    return boxes


def boxes_to_yolo_lines(boxes, W, H):
    lines = []
    for (cls, x1, y1, x2, y2) in boxes:
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(W), x2), min(float(H), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                     f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return lines
