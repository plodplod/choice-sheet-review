"""固定三题复核预算的合成压力测试。无需训练，不读取锁定测试集。"""
import json
import random

import cv2
import numpy as np

from app.services import grader, review, sheet, store
from tools.gen_synthetic_choice import PDF
from tools.pdf2template import clean_canonical_view


def paint(base, tpl, rng):
    # 先独立生成学生作答和笔迹深浅，生成阶段不查询标准答案。
    img = base.copy()
    h, w = img.shape[:2]
    truth = {}
    for q in tpl["regions"]:
        opts = q["options"]
        count = rng.choices([0,1,2],weights=[5,90,5])[0]
        chosen = rng.sample(opts,count)
        truth[q["qid"]] = {"selected":[o["label"] for o in chosen]}
        for o in chosen:
            x,y,u,v = map(round, sheet._box_px(o,w,h,None))
            shade = rng.choice([40,60,80,110,145,180,205,218,225,230,235])
            # 保留印刷字母及框，使用浅色铅笔覆盖，叠加偏移与灰度噪声。
            offset = rng.randint(-3,3)
            patch = img[y+2:v-2,x+offset:u+offset]
            patch[:] = np.minimum(patch,shade)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0,4,(h,w,1))
    img = np.clip(img+noise,0,255).astype(np.uint8)
    jpeg = cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,82])[1]
    return cv2.imdecode(jpeg,cv2.IMREAD_COLOR), truth


def run():
    tpl = store.load_template("english_midterm")
    base, _, _ = clean_canonical_view(PDF)
    rng = random.Random(42)
    budget = 3
    totals = dict(pages=30, rejected=0, inspected=0, pending=0, missed_points=0,
                  false_awards=0, priority_recovery=0, random_expected=0, pending_expected=0)
    for _ in range(totals["pages"]):
        image, truth = paint(base,tpl,rng)
        crop, corners = sheet.process_sheet(image)
        if crop is None:
            totals["rejected"] += 1
            continue
        marks = sheet.read_bubbles(crop,tpl,corners)
        estimated = review.summarize(grader.grade(marks,tpl))
        queue = estimated["review"]["pending"]
        verified = grader.grade(truth,tpl)["per_question"]
        losses = {q["qid"]: max(0, t["got"]-q["got"])
                  for t,q in zip(verified,estimated["per_question"])}
        totals["false_awards"] += sum(max(0,q["got"]-t["got"])
                                      for t,q in zip(verified,estimated["per_question"]))
        k = min(len(queue),budget)
        totals["inspected"] += k
        totals["pending"] += len(queue)
        totals["missed_points"] += sum(losses.values())
        totals["priority_recovery"] += sum(losses[qid] for qid in queue[:k])
        # 无放回随机抽样的精确期望，每题被选中的概率为 k/N。
        totals["random_expected"] += sum(losses.values()) * k / len(losses)
        if queue:
            totals["pending_expected"] += sum(losses[qid] for qid in queue) * k / len(queue)
    print(json.dumps(totals, indent=2))
    return totals


if __name__ == "__main__":
    run()
