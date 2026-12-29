# -*- coding: utf-8 -*-
"""本地存储：模板 / 识别记录 / 反馈队列（JSON 文件，含去重与优先级）"""
import os
import json
import time
from .. import config


def _path(d, name):
    if "/" in name or chr(92) in name or ":" in name:
        raise ValueError("无效文件名")
    return os.path.join(d, name)


def save_template(template: dict) -> str:
    """保存选择题矩阵模板（PDF 自动提取或外部写入），模板 id 即文件名"""
    tid = template.get("id") or f"tpl_{int(time.time())}"
    template["id"] = tid
    with open(_path(config.TEMPLATE_DIR, f"{tid}.json"), "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)
    return tid


def load_template(tid: str):
    p = _path(config.TEMPLATE_DIR, f"{tid}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return dict(json.load(f), id=tid)


def list_templates():
    out = []
    for fn in sorted(os.listdir(config.TEMPLATE_DIR)):
        if fn.endswith(".json") and not fn.endswith("_legacy.json"):
            tpl = load_template(fn[:-5])
            if tpl.get("regions") and all(r.get("options") and r.get("type", "choice") == "choice"
                                          for r in tpl["regions"]):
                out.append(tpl)
    return out


def save_record(record: dict) -> str:
    rid = record.get("id") or f"rec_{int(time.time() * 1000)}"
    record["id"] = rid
    with open(_path(config.RECORD_DIR, f"{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return rid


def load_record(rid: str):
    p = _path(config.RECORD_DIR, f"{rid}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def list_records():
    out = []
    for fn in sorted(os.listdir(config.RECORD_DIR)):
        if fn.endswith(".json"):
            with open(os.path.join(config.RECORD_DIR, fn), "r", encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def add_feedback(feedback: dict):
    """异常反馈入队：SHA1 去重；优先级 manual(人工上报)>ambiguous(存疑)>low_score"""
    key = feedback.get("image_hash")
    if key:
        dup = os.path.join(config.FEEDBACK_DIR, f"{key}.json")
        if os.path.exists(dup):                 # 重复上报：只追加计数
            with open(dup, "r", encoding="utf-8") as f:
                old = json.load(f)
            old["count"] = old.get("count", 1) + 1
            if feedback.get("record_id") == old.get("record_id"):
                old["review_history"] = feedback.get("review_history", [])
            else:
                old.setdefault("related_records", {})[feedback["record_id"]] = {
                    "model_version": feedback.get("model_version"),
                    "review_history": feedback.get("review_history", []),
                    "prediction_snapshot": feedback.get("prediction_snapshot"),
                }
            old.setdefault("reasons", []).append(feedback.get("reason", ""))
            old.setdefault("supplements", []).append({
                "record_id": feedback.get("record_id"), "note": feedback.get("note", ""),
                "time": time.time()})
            with open(dup, "w", encoding="utf-8") as f:
                json.dump(old, f, ensure_ascii=False, indent=2)
            return key, False                   # False = 非新任务
    priority = {"manual": 2, "ambiguous": 1, "low_score": 0}.get(feedback.get("reason"), 0)
    feedback["priority"] = priority
    feedback["created_at"] = time.time()
    feedback.setdefault("count", 1)
    with open(_path(config.FEEDBACK_DIR, f"{key or int(time.time()*1000)}.json"), "w",
              encoding="utf-8") as f:
        json.dump(feedback, f, ensure_ascii=False, indent=2)
    return key, True


def list_feedback():
    """按优先级降序返回待处理队列"""
    items = []
    for fn in os.listdir(config.FEEDBACK_DIR):
        if fn.endswith(".json"):
            with open(os.path.join(config.FEEDBACK_DIR, fn), "r", encoding="utf-8") as f:
                items.append(json.load(f))
    items.sort(key=lambda x: -x.get("priority", 0))
    return items


def update_feedback_status(image_hash: str, status: str, **fields) -> bool:
    """反馈状态机：queued -> imported -> annotated -> used_in_ds"""
    p = _path(config.FEEDBACK_DIR, f"{image_hash}.json")
    if not os.path.exists(p):
        return False
    with open(p, "r", encoding="utf-8") as f:
        fb = json.load(f)
    fb.update(fields)
    fb["status"] = status
    with open(p, "w", encoding="utf-8") as f:
        json.dump(fb, f, ensure_ascii=False, indent=2)
    return True


def feedback_stats():
    """待处理统计（考核⑤：前端同步展示）"""
    from collections import Counter
    c = Counter()
    for fb in list_feedback():
        c[fb.get("status", "queued")] += 1
    return dict(c)
