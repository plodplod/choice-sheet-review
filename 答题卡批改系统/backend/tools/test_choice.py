"""运行 python -m unittest tools.test_choice，使用临时目录隔离测试记录。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import config, main
from app.services import sheet, store, stats, grader
from tools import choice_geometry as cg
from tools.gen_synthetic_choice import PDF
from tools.pdf2template import clean_canonical_view
from tools.choice_benchmark import ROOT, variants


class ChoiceTests(unittest.TestCase):
    def test_known_marks(self):
        img, _, generated = clean_canonical_view(PDF)
        template = store.load_template("english_midterm")
        self.assertEqual(len(generated["regions"]), 60)
        h, w = img.shape[:2]
        expected = {}
        for i, q in enumerate(template["regions"]):
            opts = q["options"]
            chosen = [opts[i % len(opts)]]
            if i % 10 == 0:
                chosen = []
            elif i % 10 == 1:
                chosen = opts[:2]
            expected[q["qid"]] = [o["label"] for o in chosen]
            for opt in chosen:
                x, y, u, v = map(round, sheet._box_px(opt, w, h, None))
                cv2.rectangle(img, (x+2, y+2), (u-2, v-2), (20,)*3, -1)
        for name, view in variants(img):
            with self.subTest(name=name):
                crop, corners = sheet.process_sheet(view)
                self.assertIsNotNone(crop)
                result = sheet.read_bubbles(crop, template, corners)
                self.assertEqual({k:v["selected"] for k,v in result.items()}, expected)
                self.assertFalse(any(v["ambiguous"] for v in result.values()))

    def test_light_blank_multiple_erasure_and_overflow(self):
        # 人工总分只用于外部比对，以下作答均由独立绘制规则已知。
        img, _, tpl = clean_canonical_view(PDF)
        h,w = img.shape[:2]
        for q in tpl["regions"]:
            q["answer"] = ["A"]
        for index, label, intensity, pad in [(0,0,198,1), (1,0,30,0), (1,2,35,0),
                                              (3,0,55,-5), (4,0,30,0), (4,1,180,1),
                                              (5,2,198,1)]:
            opt = tpl["regions"][index]["options"][label]
            x,y,u,v = map(round, sheet._box_px(opt,w,h,None))
            cv2.rectangle(img,(x+pad,y+pad),(u-pad,v-pad),(intensity,)*3,-1)
        crop,corners = sheet.process_sheet(img)
        marks = sheet.read_bubbles(crop,tpl,corners)
        result = grader.grade(marks,tpl)["per_question"]
        self.assertEqual([q["got"] for q in result[:6]],[1,0,0,1,0,0])
        self.assertEqual(result[2]["status"],"blank")
        self.assertEqual(result[5]["selected"],["C"])
        marks["q1"]["erased"] = True
        self.assertEqual(grader.grade(marks,tpl)["per_question"][0]["got"],0)

    def test_teacher_review(self):
        client = TestClient(main.app)
        path = ROOT.parent.parent/"人工填涂答题卡"/"未裁剪版"/"004.jpg"
        if not path.is_file():
            path = ROOT/"dataset_choice_v1/images/train/real_004.jpg"
        with tempfile.TemporaryDirectory() as d, patch.object(main, "UPLOAD_DIR", d), \
                patch.object(config, "RECORD_DIR", d), patch.object(config, "FEEDBACK_DIR", Path(d)/"feedback"), \
                patch.object(main.labelstudio, "push_task", return_value=None):
            Path(config.FEEDBACK_DIR).mkdir()
            rec = client.post("/api/grade", files={"image": ("test.jpg",path.read_bytes(),"image/jpeg")},
                              data={"template_id":"english_midterm","compact":"true"}).json()
            orig = rec["result"]
            self.assertEqual(orig["review"]["pending"],["q64","q28"])
            self.assertEqual(orig["review"]["upper"],62)
            rid = rec["id"]
            url = f"/api/records/{rid}/questions/q64"
            pic = client.get(url+"/image")
            self.assertEqual(pic.status_code,200)
            strip = cv2.imdecode(np.frombuffer(pic.content,np.uint8),0)
            self.assertGreater(strip.shape[1],strip.shape[0]*5)
            for bad in (["Z"],["F","F"],[]):
                response = client.post(url+"/review",json={"kind":"choices","selected":bad})
                self.assertEqual(response.status_code,422)
            for kind, selected, total in [("choices",["F"],61), ("choices",["F","G"],59),
                                          ("erased",[],59), ("blank",[],59)]:
                res = client.post(url+"/review",json={"kind":kind,"selected":selected}).json()
                self.assertEqual(res["result"]["total"],total)
                self.assertEqual(res["result"]["review"]["pending"],["q28"])
            fb = {"rid":rid, "note":"test"}
            self.assertTrue(client.post("/api/feedback",data=fb).json()["new_task"])
            client.post(f"/api/records/{rid}/override",json={"q28":0})
            self.assertFalse(client.post("/api/feedback",data=fb).json()["new_task"])
            history = store.list_feedback()
            self.assertEqual(len(history),1)
            self.assertEqual(history[0]["prediction_snapshot"],orig)
            self.assertEqual(len(history[0]["review_history"]),5)
            self.assertEqual(history[0]["review_history"][0]["selected"],["F"])
            self.assertEqual(store.load_record(rid)["result"]["review"]["pending"],[])

    def test_api(self):
        client = TestClient(main.app)
        templates = client.get("/api/templates").json()
        self.assertIn("english_midterm", [t["id"] for t in templates])
        self.assertFalse(any(t["id"].endswith("_legacy") for t in templates))
        def upload(data):
            return client.post("/api/grade", files={"image": ("photo.jpg",data,"image/jpeg")},
                               data={"template_id": "english_midterm"})
        with tempfile.TemporaryDirectory() as d, patch.object(main, "UPLOAD_DIR", d), patch.object(config, "RECORD_DIR", d):
            self.assertEqual(upload(b"").status_code, 400)
            self.assertEqual(upload(cv2.imencode(".jpg", np.full((500,500),255,np.uint8))[1].tobytes()).status_code, 422)
            res = upload((ROOT/"dataset_choice_v1/images/val/real_039.jpg").read_bytes())
            self.assertEqual(res.status_code, 200, res.text[:180])
            rec = res.json()
            self.assertEqual(len(rec["result"]["per_question"]),60)
            self.assertTrue(rec["locate_confidence"]["consistent"])
            self.assertTrue(rec["pre_source"].startswith("model"))
            compact = client.post("/api/grade",
                files={"image": ("photo.jpg",(ROOT/"dataset_choice_v1/images/val/real_039.jpg").read_bytes(),"image/jpeg")},
                data={"template_id":"english_midterm","compact":"true"}).json()
            self.assertEqual(compact["result"], rec["result"])
            self.assertIn("locate",compact["timing_ms"])
            self.assertNotIn("pre_boxes",compact)
            self.assertIn("pre_boxes",store.load_record(compact["id"]))
            url = "/api/records/" + rec["id"]
            self.assertEqual(client.get(url).json()["result"], rec["result"])
            self.assertEqual(client.get(url+"/annotated").status_code, 200)
            self.assertEqual(client.post(url+"/override",json={"q1":-1}).status_code,422)
            changed = client.post(url+"/override",json={"q1":0}).json()
            changed["result"]["per_question"][1]["status"] = "ambiguous"
            questions = stats.question_error_stats([changed])[0]["questions"]
            self.assertEqual(next(q["wrong"] for q in questions if q["qid"]=="q1"),1)
            self.assertNotIn("q2", [q["qid"] for q in questions])


if __name__ == "__main__":
    unittest.main()
