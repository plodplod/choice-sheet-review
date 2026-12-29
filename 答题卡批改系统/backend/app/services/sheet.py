# -*- coding: utf-8 -*-
"""答题卡定位与填涂识别（新一轮：只做选择题 / 矩形裁 + 边距矩阵视图）。

流程：矩阵四角圆环定位点检测 -> 朝向判定（参考版面互相关）-> 整图旋转到规范竖版
-> 矩形裁 + 5% 短边边距（不透视重采样，保留原像素）-> 模板经单应映射后逐气泡采样。

B2 稳定性增强（保留）：
- 局部光照归一化；全页统一 Otsu 阈值
- 背景环对照（内盘暗率 - 环带暗率，抗阴影/污渍假阳）
- 每题输出置信度（低置信 → ambiguous 转人工）
"""
import os
import numpy as np
import cv2

from .. import config
from tools import choice_geometry as cg

REF_NAME = "english_midterm_ref.jpg"


def _ref_path():
    p = os.path.join(config.TEMPLATE_DIR, REF_NAME)
    return p if os.path.exists(p) else None


def find_anchor_corners(img_bgr: np.ndarray):
    """检测矩阵四角圆环定位点，返回规范朝向（tl,tr,br,bl）的原图角点。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    res = cg.find_ring_quad(gray)
    if res is None:
        return None
    quad, sizes, _ = res
    lab, similarity = cg.canonical_labeling(gray, quad, _ref_path())
    if similarity < 0.45:
        return None
    return np.array(lab, dtype=np.float32)


def process_sheet(img_bgr: np.ndarray):
    """定位 → 旋转到规范竖版 → 矩形裁+边距。返回 (crop_bgr, ring_corners_in_crop)。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    res = cg.find_ring_quad(gray)
    if res is None:
        return None, None
    quad, sizes, _ = res
    lab, similarity = cg.canonical_labeling(gray, quad, _ref_path())
    if similarity < 0.45:
        return None, None
    crop, corners, _k = cg.crop_quad_view(img_bgr, lab, sizes)
    return crop, corners


def fill_ratio(gray: np.ndarray, box: dict):
    """计算一个气泡框内的填涂率"""
    x1, y1 = int(box["x"]), int(box["y"])
    x2, y2 = int(box["x"] + box["w"]), int(box["y"] + box["h"])
    x1, y1 = max(0, x1), max(0, y1)
    h, w = gray.shape[:2]
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = gray[y1:y2, x1:x2]
    _, dark = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float(dark.mean() / 255.0)


def _box_dark(dark: np.ndarray, x1, y1, x2, y2):
    h, w = dark.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(dark[y1:y2, x1:x2].mean() / 255.0)


def _anchor_transform(template, w, h, corners):
    anchors = template.get("anchors") or []
    if corners is None or len(anchors) != 4:
        return None
    src = np.float32([[a["x"] * w, a["y"] * h] for a in anchors])
    dst = np.float32(corners)
    return cv2.getPerspectiveTransform(src, dst)


def _box_px(opt, w, h, M):
    x1, y1 = opt["x"] * w, opt["y"] * h
    x2, y2 = (opt["x"] + opt["w"]) * w, (opt["y"] + opt["h"]) * h
    if M is None:
        return x1, y1, x2, y2
    pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    tp = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    return float(tp[:, 0].min()), float(tp[:, 1].min()), float(tp[:, 0].max()), float(tp[:, 1].max())


def map_option_boxes(img_bgr: np.ndarray, template: dict, corners=None):
    """把模板 option 框映射到当前（裁剪视图）图像坐标，返回 [(region, [box_px,...])]。
    模板 anchors 是规范裁剪视图里的 ring 归一化坐标，实测 ring 角点需要做单应。"""
    if corners is None:
        corners = find_anchor_corners(img_bgr)
    h, w = img_bgr.shape[:2]
    M = _anchor_transform(template, w, h, corners)
    out = []
    for region in template.get("regions", []):
        px = [_box_px(o, w, h, M) for o in region.get("options", [])]
        out.append((region, px))
    return out, M


def read_bubbles(corrected_img: np.ndarray, template: dict, corners=None, dark_thr=0.42):
    """只根据像素读涂，禁止用标准答案、文件名或目标成绩参与选择。"""
    gray = cv2.cvtColor(corrected_img, cv2.COLOR_BGR2GRAY)
    if corners is None:
        corners = find_anchor_corners(corrected_img)
    if corners is None or len(template.get("anchors", [])) != 4:
        raise ValueError("需要四角圆环和对应的选择题模板")
    # 仅在采样时拉正矩阵，反馈图和检测框继续使用原裁剪坐标。
    w, h = cg.CANVAS_W, cg.CANVAS_H
    M = _anchor_transform(template, w, h, corners)
    gray = cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderValue=255)
    norm = cg.flatten_light(gray)
    _, dark = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    result = {}
    for region in template.get("regions", []):
        opts = region.get("options", [])
        px = [_box_px(o, w, h, None) for o in opts]
        # region 内最小行距（气泡中心距 - 气泡高），用于约束环带 y 外扩
        min_ygap = None
        if len(px) >= 2:
            cys = sorted((b[1] + b[3]) / 2.0 for b in px)
            gaps = [cys[i + 1] - cys[i] for i in range(len(cys) - 1)]
            min_ygap = min(gaps)
        boxes, cons, brightness = [], [], []
        for (bx1, by1, bx2, by2) in px:
            x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
            bw_, bh_ = max(1, x2 - x1), max(1, y2 - y1)
            box = _box_dark(dark, x1, y1, x2, y2)
            # 环带：x 外扩 0.6 倍宽；y 外扩自适应（不覆盖相邻行气泡）
            ex = int(bw_ * 0.6)
            ey = int(bh_ * 0.6)
            if min_ygap:
                ey = min(ey, max(2, int((min_ygap - bh_) / 2)))
            rx1, ry1, rx2, ry2 = x1 - ex, y1 - ey, x2 + ex, y2 + ey
            outer = _box_dark(dark, rx1, ry1, rx2, ry2)
            outer_px = (rx2 - rx1) * (ry2 - ry1)
            ring = max(0.0, outer * outer_px - box * bw_ * bh_) / max(1, outer_px - bw_ * bh_)
            # 印刷边框本身可占近一半黑像素。以内区为主，保留偏涂证据。
            dx, dy = round(.16 * bw_), round(.14 * bh_)
            core = _box_dark(dark, x1 + dx, y1 + dy, x2 - dx, y2 - dy)
            ink = .7 * core + .3 * box
            boxes.append(ink)
            cons.append(ink - ring)
            # 浅铅笔可能完全高于 Otsu 阈值。取内区第 75 百分位，
            # 使印刷字母和局部越界笔迹对大面积灰度的影响较小。
            pixels = norm[y1+dy:y2-dy, x1+dx:x2-dx].ravel()
            if not pixels.size:
                raise ValueError("选项框超出模板范围")
            k = pixels.size * 3 // 4
            brightness.append(int(np.partition(pixels, k)[k]))

        # 将印刷纸白限制在合理范围，避免用整题都被涂黑的区域估计纸白。
        paper = max(230, min(245, max(brightness)))
        shade = [paper - b for b in brightness]
        strong = {i for i, ink in enumerate(boxes) if ink >= .62 and cons[i] >= .12}
        marks = strong | {i for i, gap in enumerate(shade) if gap >= 23}
        marginal = {i for i, gap in enumerate(shade)
                    if gap >= 14 or (boxes[i] >= dark_thr and cons[i] >= .12)} - marks
        multi = region.get("multi", False)
        ambiguous = bool(marginal)
        if len(marks) > 1 and not multi:
            # 次痕很浅时，压缩噪声、越界、擦痕都可能导致变灰。
            # 无法从一张照片断言是改选还是多涂，统一按两处笔迹记录。
            ambiguous = any(i not in strong and shade[i] < 35 for i in marks)
            reason = "unclear_secondary" if ambiguous else "multiple_or_residue"
        elif ambiguous:
            reason = "unclear"
        elif not marks:
            reason = "blank"
        elif marks - strong:
            reason = "light"
        else:
            reason = "filled"
        selected = [opts[i]["label"] for i in sorted(marks)]
        # 仅表示笔迹与背景的分离程度，不是正确概率。
        strength = max(max(cons), max(shade) / 120)
        result[region["qid"]] = {
            "selected": selected, "ambiguous": ambiguous, "multi": multi,
            "mark_reason": reason, "gray_gaps": shade,
            "confidence": round(max(0., min(1., strength)), 3) if not ambiguous else 0.,
        }
    return result
