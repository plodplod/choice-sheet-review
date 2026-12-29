# -*- coding: utf-8 -*-
"""B1 错题率统计 + B2 批改稳定性增强"""

def question_error_stats(records: list):
    """按模板聚合所有批改记录，输出每题错误率排名（教师重点讲题依据）。
    返回 [{template_id, questions:[{qid, attempts, wrong, wrong_rate, error_types}]}]
    """
    by_tpl = {}
    for rec in records:
        if rec.get("result", {}).get("read_only"):
            continue
        tid = rec.get("template_id")
        by_tpl.setdefault(tid, []).append(rec)
    out = []
    for tid, recs in by_tpl.items():
        agg = {}
        for rec in recs:
            for q in rec.get("result", {}).get("per_question", []):
                if q["status"] == "ambiguous":
                    continue
                a = agg.setdefault(q["qid"], {"attempts": 0, "wrong": 0, "types": {}})
                a["attempts"] += 1
                if q["got"] < q["score"]:
                    a["wrong"] += 1
                    a["types"][q["status"]] = a["types"].get(q["status"], 0) + 1
        qs = []
        for qid, a in agg.items():
            qs.append({"qid": qid, "attempts": a["attempts"], "wrong": a["wrong"],
                       "wrong_rate": round(a["wrong"] / a["attempts"], 4) if a["attempts"] else 0,
                       "error_types": a["types"]})
        qs.sort(key=lambda q: -q["wrong_rate"])
        out.append({"template_id": tid, "records": len(recs), "questions": qs})
    return out
