# -*- coding: utf-8 -*-
"""选择题裁剪图合成数据生成器（新方案：矩形裁 + 边距，仅两类目标）

- 底图：从《答题卡(1).pdf》栅格按“四角圆环 + 5% 边距”矩形裁，再缩放到模板页尺寸
- 目标类别：0 anchor（矩阵四角圆环）/ 1 bubble（235 个选项气泡）
- 涂卡模拟：正常涂、轻涂、多涂、漏涂、擦除不净、涂出框、污渍
- 成像增强：亮度/阴影/噪声/模糊/透视/旋转/缩放/JPEG 压缩（标注随同一单应变换）
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app.config as config
from tools import choice_geometry as cg
from tools.pdf2template import rasterize

CLASSES = ["anchor", "bubble"]
PDF = os.path.abspath(os.path.join(config.BASE_DIR, "..", "..", "答题卡模板及已评分样式", "答题卡(1).pdf"))


def _base_image(template):
    """干净 PDF 栅格 → 矩形裁（ring AABB + pad）→ 模板页尺寸 (1135x1807)。"""
    W, H = template["page"]["w"], template["page"]["h"]
    full = rasterize(PDF, rotate=90)
    g = cg.gray(full)
    quad, sizes, _ = cg.find_ring_quad(g)
    ref = os.path.join(config.TEMPLATE_DIR, "english_midterm_ref.jpg")
    q, _score = cg.canonical_labeling(g, quad, ref)
    ring_info = {"tl": q[0], "tr": q[1], "br": q[2], "bl": q[3],
                 "size": sum(sizes) / len(sizes)}
    x0, y0, Wc, Hc, _pad = cg.canonical_crop_params(ring_info)
    x0i, y0i = int(round(x0)), int(round(y0))
    base = full[y0i:y0i + int(round(Hc)), x0i:x0i + int(round(Wc))]
    return cv2.resize(base, (W, H), interpolation=cv2.INTER_AREA)


def _gray_rect(img, x1, y1, x2, y2, gray, alpha, radius):
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W, int(x2)), min(H, int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    patch = img[y1:y2, x1:x2].copy()
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    r = max(1, int(min(radius, (x2 - x1) / 2, (y2 - y1) / 2)))
    cv2.rectangle(mask, (r, 0), (x2 - x1 - r, y2 - y1), 255, -1)
    cv2.rectangle(mask, (0, r), (x2 - x1, y2 - y1 - r), 255, -1)
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0
    a = (mask * alpha)[..., None]
    img[y1:y2, x1:x2] = np.clip(patch.astype(np.float32) * (1 - a) +
                                float(gray) * a, 0, 255).astype(np.uint8)


def _fill_option(img, opt, rng, style):
    W, H = img.shape[1], img.shape[0]
    x1, y1 = opt["x"] * W, opt["y"] * H
    x2, y2 = (opt["x"] + opt["w"]) * W, (opt["y"] + opt["h"]) * H
    bw, bh = x2 - x1, y2 - y1
    if style == "overflow":     # 涂出框
        ins_x, ins_y = -bw * rng.uniform(0.03, 0.10), -bh * rng.uniform(0.03, 0.08)
    else:
        ins_x, ins_y = bw * rng.uniform(0.10, 0.22), bh * rng.uniform(0.10, 0.20)
    jx, jy = rng.uniform(-0.05, 0.05) * bw, rng.uniform(-0.04, 0.04) * bh
    if style == "light":        # 轻涂（浅灰）
        gray = rng.uniform(115, 170)
        alpha = rng.uniform(0.45, 0.75)
    elif style == "faint":      # 极轻涂
        gray = rng.uniform(150, 190)
        alpha = rng.uniform(0.35, 0.55)
    elif style == "erased":     # 擦除不净
        gray = rng.uniform(120, 175)
        alpha = rng.uniform(0.35, 0.55)
    else:                       # 正常黑/深灰涂卡
        gray = rng.uniform(25, 75)
        alpha = rng.uniform(0.85, 1.0)
    if style == "erased":
        # 擦除痕迹：画一条斜向浅痕而不是整块
        x1, y1 = x1 + bw * 0.15, y1 + bh * 0.2
        x2, y2 = x2 - bw * 0.1, y2 - bh * 0.15
    _gray_rect(img, x1 + ins_x + jx, y1 + ins_y + jy,
               x2 - ins_x + jx, y2 - ins_y + jy,
               gray, alpha, min(bw, bh) * 0.25)


def simulate_marks(img, template, rng):
    """按模板坐标模拟学生填涂（视觉样式），返回是否进行了涂卡的标记。"""
    H, W = img.shape[:2]
    for region in template["regions"]:
        opts = region.get("options", [])
        n = len(opts)
        if n == 0:
            continue
        truth = int(rng.integers(0, n))
        mode = rng.random()
        style = "dark"
        if mode < 0.80:
            picks = [truth]
        elif mode < 0.86:
            picks = [truth]
            style = "light" if rng.random() < 0.7 else "faint"
        elif mode < 0.90:
            picks = [truth, (truth + 1 + int(rng.integers(0, n - 2))) % n]
        elif mode < 0.94:
            picks = []                       # 漏涂
        elif mode < 0.97:
            picks = [truth]
            style = "erased" if rng.random() < 0.6 else "overflow"
        else:
            picks = [truth]
        for j in picks:
            st = style if rng.random() < 0.75 else "dark"
            _fill_option(img, opts[j], rng, st)
        if style == "erased" or rng.random() < 0.03:
            # 擦除不净：在非答案项上画浅痕
            j2 = (truth + int(rng.integers(1, n))) % n if n > 1 else truth
            if j2 != truth:
                _fill_option(img, opts[j2], rng, "erased")
        if rng.random() < 0.015:  # 污渍
            cx = rng.uniform(0.15, 0.85) * W
            cy = rng.uniform(0.15, 0.85) * H
            r = rng.uniform(0.008, 0.02) * W
            cv2.circle(img, (int(cx), int(cy)), int(r),
                       (int(rng.uniform(60, 120)),) * 3, -1)
    return img


def template_boxes(template):
    """模板页尺寸下的像素框（anchor 0 / bubble 1）"""
    W, H = template["page"]["w"], template["page"]["h"]
    out = []
    for a in template["anchors"]:
        x1 = (a["x"] - a["w"] / 2) * W
        y1 = (a["y"] - a["h"] / 2) * H
        x2 = (a["x"] + a["w"] / 2) * W
        y2 = (a["y"] + a["h"] / 2) * H
        out.append((0, x1, y1, x2, y2))
    for region in template["regions"]:
        for opt in region.get("options", []):
            out.append((1, opt["x"] * W, opt["y"] * H,
                        (opt["x"] + opt["w"]) * W, (opt["y"] + opt["h"]) * H))
    return out


def augment(img, boxes_px, rng):
    """几何（缩放/旋转/透视）+ 成像（亮度/阴影/模糊/噪声）增强；框随同一单应变换。"""
    H, W = img.shape[:2]
    scale = rng.uniform(1.12, 1.62)
    W2, H2 = int(round(W * scale)), int(round(H * scale))
    ang = np.deg2rad(rng.uniform(-4.5, 4.5))
    ca, sa = np.cos(ang), np.sin(ang)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = []
    for (x, y) in src:
        dx, dy = x - W / 2, y - H / 2
        rx = dx * ca - dy * sa + W / 2
        ry = dx * sa + dy * ca + H / 2
        jx = rng.uniform(-0.010, 0.010) * W
        jy = rng.uniform(-0.008, 0.008) * H
        dst.append([(rx + jx) * scale, (ry + jy) * scale])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    paper = int(rng.uniform(196, 236))
    img = cv2.warpPerspective(img, M, (W2, H2), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(paper, paper, paper))
    # 框变换
    out = []
    for (cls, x1, y1, x2, y2) in boxes_px:
        corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        tp = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
        nx0, ny0, nx1, ny1 = tp[:, 0].min(), tp[:, 1].min(), tp[:, 0].max(), tp[:, 1].max()
        nx0, ny0 = max(0.0, nx0), max(0.0, ny0)
        nx1, ny1 = min(float(W2), nx1), min(float(H2), ny1)
        if nx1 - nx0 < 3 or ny1 - ny0 < 3:
            continue
        out.append((cls, nx0, ny0, nx1, ny1))
    # 成像差异
    a = rng.uniform(0.62, 0.88)
    b = rng.uniform(-10, 16)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:          # 阴影/亮度梯度
        aa, ab = rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22)
        yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
        shade = 1.0 - 0.30 * np.clip(aa * xx / W2 + ab * yy / H2 + 0.15, -1, 1)
        img = np.clip(img.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.55:
        sigma = rng.uniform(0.4, 1.15)
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    if rng.random() < 0.6:
        noise = np.random.normal(0, rng.uniform(2.5, 9.0), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:          # 轻微色偏（纸面色温）
        tint = np.array([rng.uniform(0.96, 1.03), rng.uniform(0.97, 1.02), rng.uniform(0.94, 1.04)],
                        np.float32)
        img = np.clip(img.astype(np.float32) * tint, 0, 255).astype(np.uint8)
    return img, out


def yolo_lines(boxes, W, H):
    lines = []
    for (cls, x1, y1, x2, y2) in boxes:
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                     f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="dataset_choice_v1")
    args = ap.parse_args()

    tpl = json.load(open(os.path.join(config.TEMPLATE_DIR, "english_midterm.json"),
                         encoding="utf-8"))
    base = _base_image(tpl)
    boxes0 = template_boxes(tpl)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.out)
    if os.path.exists(os.path.join(out, "images", "train", "syn_train_00000.jpg")):
        ap.error("目标版本已有合成数据，请用 --out 指定新版本")
    counts = {}
    for split, n in [("train", args.train), ("val", args.val)]:
        rng = np.random.default_rng(args.seed + (0 if split == "train" else 1000))
        idir = os.path.join(out, "images", split)
        ldir = os.path.join(out, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        for k in range(n):
            img = base.copy()
            simulate_marks(img, tpl, rng)
            img, boxes = augment(img, boxes0, rng)
            H, W = img.shape[:2]
            name = f"syn_{split}_{k:05d}"
            q = int(rng.integers(55, 96))
            cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])[1].tofile(
                os.path.join(idir, f"{name}.jpg"))
            with open(os.path.join(ldir, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines(boxes, W, H)) + "\n")
        counts[split] = n
    os.makedirs(os.path.join(out, "images", "test"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels", "test"), exist_ok=True)
    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    print("synthetic ready:", out, counts, "base", base.shape[1], "x", base.shape[0])


if __name__ == "__main__":
    main()
