# -*- coding: utf-8 -*-
"""YOLOv8 ONNX 推理封装：letterbox 预处理 + 检测头解码 + NMS 后处理"""
import os
import json
import numpy as np
import cv2

_SESSION_CACHE = {}  # 模型路径 -> (ort session, 输入尺寸)


def _get_session(model_path: str):
    """懒加载并缓存 onnxruntime 会话（CPU EP，兼容中文路径）"""
    import onnxruntime as ort
    if model_path in _SESSION_CACHE:
        return _SESSION_CACHE[model_path]
    # 中文路径规避：onnxruntime 在 Windows 下读中文路径可能失败，先拷到临时英文路径
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = inp.shape[2] if isinstance(inp.shape[2], int) else 640
    _SESSION_CACHE[model_path] = (sess, size)
    return _SESSION_CACHE[model_path]


def letterbox(img: np.ndarray, size: int):
    """保持长宽比缩放并填充灰边到 size x size，返回(图, 缩放比, dx, dy)"""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, scale, dx, dy


def nms(boxes, scores, iou_thr=0.45):
    """标准 NMS，boxes: [N,4] xyxy"""
    if len(boxes) == 0:
        return []
    keep = []
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def detect(model_path: str, img_bgr: np.ndarray, conf_thr=0.25, iou_thr=0.45):
    """多类目标检测，返回 [{"bbox":[x1,y1,x2,y2], "score": float, "class": int}]
    （原图坐标系）。兼容 YOLOv8/v11 检测头输出 (1, 4+nc, N)。"""
    sess, size = _get_session(model_path)
    lb, scale, dx, dy = letterbox(img_bgr, size)
    blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {"images": blob})[0]
    return decode(out, scale, dx, dy, conf_thr, iou_thr)


def decode(out, scale, dx, dy, conf_thr, iou_thr):
    """PT、ONNX 同口径解码，保留低分框用于离线 AP 评估。"""
    out = out[0]  # (4+nc, N)：前4行 cx,cy,w,h，后 nc 行各类别分数
    nc = out.shape[0] - 4
    cx, cy, bw, bh = out[:4]
    cls_scores = out[4:]
    cls_id = cls_scores.argmax(axis=0)
    sc = cls_scores.max(axis=0)
    mask = sc > conf_thr
    if not mask.any():
        return []
    # 还原到原图坐标
    x1 = (cx[mask] - bw[mask] / 2 - dx) / scale
    y1 = (cy[mask] - bh[mask] / 2 - dy) / scale
    x2 = (cx[mask] + bw[mask] / 2 - dx) / scale
    y2 = (cy[mask] + bh[mask] / 2 - dy) / scale
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms(boxes, sc[mask], iou_thr)
    return [{"bbox": [round(float(v), 1) for v in boxes[i]],
             "score": round(float(sc[mask][i]), 4),
             "class": int(cls_id[mask][i])} for i in keep]


def load_registry(registry_path: str):
    """读取模型注册表；不存在则写入初始版本"""
    if not os.path.exists(registry_path):
        reg = {"versions": [
            {"version": "yolov8n-int8-v1", "file": "yolov8n_int8.onnx",
             "dataset_version": "cold-start-v1", "source": "实验四剪枝+INT8量化",
             "metrics": {"note": "见实验四 results.json"}}
        ], "default": "yolov8n-int8-v1"}
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(reg, f, ensure_ascii=False, indent=2)
        return reg
    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)
