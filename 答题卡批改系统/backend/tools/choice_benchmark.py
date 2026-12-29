"""只用验证集评估扰动一致性，不把原始识别当作人工真值。"""
from pathlib import Path
import json
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services import sheet, grader
from tools import choice_geometry as cg


def variants(img):
    h, w = img.shape[:2]
    yield "original", img
    yield "sideways", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    yield "shadow", (img * np.linspace(.32, 1, w, dtype=np.float32)[None, :, None]).astype('uint8')
    d = int(np.hypot(h, w))
    rot = cv2.getRotationMatrix2D((w/2, h/2), 44, 1)
    rot[:, 2] += [(d-w)/2, (d-h)/2]
    yield "rotate44", cv2.warpAffine(img, rot, (d, d), borderValue=(80,)*3)
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst = np.float32([[.13,0],[.86,.07],[1,.98],[0,1]]) * np.float32([w,h])
    yield "tilt", cv2.warpPerspective(img, cv2.getPerspectiveTransform(src,dst), (w,h), borderValue=(160,)*3)
    yield "small", cv2.resize(img, (480, 760), interpolation=cv2.INTER_AREA)


def run():
    tpl = json.loads((ROOT/'data/templates/english_midterm.json').read_text('utf8'))
    counts = {}
    for n in range(36, 41):
        img = cg.imread_unicode(ROOT/f'dataset_choice_v1/images/val/real_{n:03}.jpg')
        base = None
        for name, view in variants(img):
            c = counts.setdefault(name, Counter())
            crop, corners = sheet.process_sheet(view)
            if crop is None:
                c['reject'] += 1
                continue
            answers = sheet.read_bubbles(crop, tpl, corners)
            result = grader.grade(answers, tpl)
            rows = [(q['selected'], q['status']) for q in result['per_question']]
            c['accepted'] += 1
            c['review'] += sum(status == 'ambiguous' for _,status in rows)
            if name == 'original':
                base = rows
                print(n, result['total'], Counter(s for _,s in rows))
            elif base is not None:
                c['compared'] += len(rows)
                c['changed'] += sum(a != b for a,b in zip(rows,base))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    run()
