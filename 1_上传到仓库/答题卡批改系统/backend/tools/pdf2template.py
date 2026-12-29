# -*- coding: utf-8 -*-
"""PDF → 选择题模板提取器（新一轮：只做选择题 / 矩阵矩形裁视图）。

旧版基于“字母轮廓 + 竖带切段”的启发式坐标错误率高（选项数分布 4/5/6/7 选项与真实卡 3/6/3/4/7 不符，
1-65 题号全部错位）。本版改为几何法：
  1. 栅格化《答题卡(1).pdf》（旋转 90° CW，与真实照片一致）；
  2. 连通域找矩阵四角圆环定位点 → 规范裁剪视图（ring AABB + 5% 短边边距，1135x1807）；
  3. 干净栅格上检测 235 个气泡 → 按列/段分组为 60 道选择题
     （q1-20 三选、q26-30 六选、q31-40 三选、q41-60 四选、q61-65 七选；q21-25 听力填空不在矩阵）；
  4. 坐标归一化到规范裁剪视图 → data/templates/english_midterm.json；
     并输出朝向判定参考图 english_midterm_ref.jpg 与预览图 english_midterm_preview.jpg。

用法：python tools/pdf2template.py [--pdf <PDF路径>] [--out english_midterm]
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymupdf as fitz
import cv2
import numpy as np

from tools.choice_geometry import (gray, find_ring_quad, canonical_crop_params,
                                   build_choice_template, ANCHOR_NORM,
                                   imwrite_unicode)

DPI = 300


def rasterize(pdf_path: str, rotate: int):
    """PDF 首面 → BGR 栅格；rotate=90 表示旋转 90° 顺时针（与真实手机竖拍裁剪版方向一致）。"""
    doc = fitz.open(pdf_path)
    page = doc[0]
    zoom = DPI / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if rotate:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def clean_canonical_view(pdf_path):
    """返回 (clean_crop_bgr, ring_info, template)"""
    img = rasterize(pdf_path, rotate=90)
    g = gray(img)
    detected = find_ring_quad(g)
    if detected is None:
        raise RuntimeError("干净栅格上未找到四个圆环定位点")
    quad, sizes, _ = detected
    tl, tr, br, bl = quad
    ring_info = {'tl': tl, 'tr': tr, 'br': br, 'bl': bl,
                 'size': float(sum(sizes)) / len(sizes)}
    template = build_choice_template(img, ring_info)
    x0, y0, Wc, Hc, pad = canonical_crop_params(ring_info)
    crop = img[int(round(y0)):int(round(y0 + Hc)), int(round(x0)):int(round(x0 + Wc))]
    return crop, ring_info, template


def build(template_dir, pdf_path, name="english_midterm"):
    crop, ring_info, template = clean_canonical_view(pdf_path)
    os.makedirs(template_dir, exist_ok=True)
    # 旧版备份（仅首次）
    tpl_path = os.path.join(template_dir, f"{name}.json")
    legacy = os.path.join(template_dir, f"{name}_fullpage_legacy.json")
    if os.path.exists(tpl_path) and not os.path.exists(legacy):
        with open(tpl_path, "r", encoding="utf-8") as f:
            old = f.read()
        with open(legacy, "w", encoding="utf-8") as f:
            f.write(old)
    if os.path.exists(tpl_path):
        with open(tpl_path, encoding="utf-8") as f:
            previous = {q["qid"]: q for q in json.load(f)["regions"] if "qid" in q}
        for q in template["regions"]:
            old_q = previous.get(q["qid"], {})
            if [o["label"] for o in old_q.get("options", [])] == [o["label"] for o in q["options"]]:
                for key in ("answer", "score", "multi"):
                    if key in old_q:
                        q[key] = old_q[key]
    template["id"] = name
    template["score_total"] = sum(q["score"] for q in template["regions"])
    with open(tpl_path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)
    # 朝向判定参考图（284x452 灰度）
    ref = cv2.resize(gray(crop), (284, 452), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", ref)
    buf.tofile(os.path.join(template_dir, f"{name}_ref.jpg"))
    # 预览图
    vis = crop.copy()
    H, W = vis.shape[:2]
    for a in template["anchors"]:
        cx, cy = a['x'] * W, a['y'] * H
        rw, rh = a['w'] * W / 2, a['h'] * H / 2
        cv2.rectangle(vis, (int(cx - rw), int(cy - rh)), (int(cx + rw), int(cy + rh)),
                      (0, 0, 255), 3)
    for region in template["regions"]:
        for opt in region["options"]:
            p1 = (int(opt['x'] * W), int(opt['y'] * H))
            p2 = (int((opt['x'] + opt['w']) * W), int((opt['y'] + opt['h']) * H))
            cv2.rectangle(vis, p1, p2, (0, 180, 0), 1)
    imwrite_unicode(os.path.join(template_dir, f"{name}_preview.jpg"), vis, quality=90)
    print(f"template saved: {tpl_path} regions={len(template['regions'])} "
          f"bubbles={sum(len(r['options']) for r in template['regions'])} "
          f"crop={crop.shape[1]}x{crop.shape[0]}")
    return template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))),
        "答题卡模板及已评分样式", "答题卡(1).pdf"))
    ap.add_argument("--out", default="english_midterm")
    args = ap.parse_args()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build(os.path.join(base, "data", "templates"), args.pdf, args.out)


if __name__ == "__main__":
    main()
