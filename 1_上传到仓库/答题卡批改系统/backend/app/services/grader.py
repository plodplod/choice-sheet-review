# -*- coding: utf-8 -*-
"""评分器：按模板答案与学生作答计算得分（仅选择题，矩形裁+边距矩阵视图）。"""
def grade(answers_student: dict, template: dict):
    """answers_student: {qid: {"selected":[..], "ambiguous":bool}}
    template.regions 每题含: answer(正确答案列表), multi, score
    返回 {total, per_question: [{qid, selected, answer, score, got, status}]}
    """
    per = []
    total = 0.0
    for region in template.get("regions", []):
        qid = region["qid"]
        ans = region.get("answer") or []
        stu = answers_student.get(qid, {"selected": [], "ambiguous": False})
        sel = stu["selected"]
        full = region.get("score", 1.0)
        set_a, set_s = set(ans), set(sel)

        if stu.get("erased"):
            status, got = "erased", 0.0
        elif stu.get("ambiguous"):
            # 轻填涂 / 擦除不净 / 涂出框等低置信或边界情况 → 转人工复核
            status, got = "ambiguous", 0.0
        elif not set_s:
            status, got = "blank", 0.0
        elif set_s == set_a and (region.get("multi") or len(set_s) == 1):
            status, got = "correct", full
        elif len(set_s) > 1 and not region.get("multi", False):
            # 单选题涂了多个 → 多涂错误
            status, got = "multi-error", 0.0
        elif not region.get("multi", False):
            status, got = "wrong", 0.0
        else:
            # 部分漏选或多选均不得分。
            status, got = ("incomplete" if set_s < set_a else "multi-error"), 0.0
        total += got
        per.append({"qid": qid, "selected": sel, "answer": ans,
                    "labels": [o["label"] for o in region.get("options", [])],
                    "multi": bool(region.get("multi")), "machine_selected": sel,
                    "mark_reason": stu.get("mark_reason"), "gray_gaps": stu.get("gray_gaps"),
                    "confidence": stu.get("confidence"), "score": full, "got": got, "status": status})
    return {"total": round(total, 2), "per_question": per}
