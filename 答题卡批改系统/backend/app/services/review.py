"""选择题复核。机判原值、教师确认和参考答案分开保存。"""
from copy import deepcopy
import os
import time

import cv2
import numpy as np

from . import grader, sheet
from tools import choice_geometry as cg


def summarize(result):
    """存疑题暂按 0 分。上限只计算未决题全部给满分时的总分。"""
    pending = sorted((q for q in result["per_question"] if q["status"] == "ambiguous"),
                     key=lambda q: -q["score"])
    result["review"] = {
        "pending": [q["qid"] for q in pending],
        "upper": None if result.get("read_only") else round(result["total"] + sum(q["score"] - q["got"] for q in pending), 2),
        "confirmed": sum(q["status"] == "manual" for q in result["per_question"]),
    }
    return result


def apply(rec, q, *, kind, selected=None, points=None):
    """确认实际选项时按原试卷答案重算。仅调整分值时不制造作答标签。"""
    if kind == "points":
        if rec["result"].get("read_only"):
            raise ValueError("未设参考答案，仅支持核对作答")
        if type(points) not in (float, int) or not 0 <= points <= q["score"]:
            raise ValueError("改判分数必须在零分和题目满分之间")
    else:
        if kind not in ("choices", "blank", "erased"):
            raise ValueError("请确认选项、空白或擦不净")
        if not isinstance(selected, list) or not all(isinstance(x, str) for x in selected):
            raise ValueError("请提交选项列表")
        labels = q.get("labels", [])
        if (len(set(selected)) != len(selected) or not set(selected) <= set(labels)
                or bool(selected) != (kind == "choices")):
            raise ValueError("选项缺失、重复或与该题不符")
        selected = [x for x in labels if x in selected]
        answer = {"selected": selected, "erased": kind == "erased"}
        points = None if rec["result"].get("read_only") else grader.grade({q["qid"]: answer}, {"regions":[q]})["total"]
    if "machine_result" not in rec:
        rec["machine_result"] = deepcopy(rec["result"])
    entry = {"qid": q["qid"], "kind": kind, "selected": selected,
             "before": q["got"], "after": points, "time": time.time()}
    if selected is not None:
        q["selected"] = selected
    rec.setdefault("review_history", []).append(entry)
    q["review_kind"] = kind
    q["got"], q["status"] = points, "manual"
    result = rec["result"]
    result["total"] = None if result.get("read_only") else round(sum(item["got"] for item in result["per_question"]), 2)
    summarize(result)


def evidence(rec, qid):
    """按提交时留存的版面和角点采样，只返回当前题，不显示答案或彩色标注。"""
    tpl = rec.get("layout_snapshot")
    path = rec.get("corrected_path")
    if not tpl or not path or not os.path.isfile(path):
        return None
    region = next((r for r in tpl["regions"] if r["qid"] == qid), None)
    if not region:
        return None
    gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    if rec.get("template_id") == "wild_omr":
        h, w = gray.shape
        b = np.array([sheet._box_px(o,w,h,None) for o in region["options"]])
        x,y = np.floor(b[:,:2].min(axis=0)).astype(int)-5
        u,v = np.ceil(b[:,2:].max(axis=0)).astype(int)+5
        return gray[max(y,0):v,max(x,0):u]
    if not rec.get("corners"):
        return None
    w, h = cg.CANVAS_W, cg.CANVAS_H
    M = sheet._anchor_transform(tpl, w, h, rec["corners"])
    boxes = np.array([sheet._box_px(o, w, h, None) for o in region["options"]])
    x, y = np.floor(boxes[:, :2].min(axis=0)).astype(int) - [4, 6]
    u, v = np.ceil(boxes[:, 2:].max(axis=0)).astype(int) + [4, 6]
    if not (0 < u-x <= w and 0 < v-y <= h):
        return None
    transform = M @ np.array([[1,0,x], [0,1,y], [0,0,1.]])
    strip = cv2.warpPerspective(gray, transform, (int(u-x), int(v-y)),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    return cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE) if v-y > u-x else strip
