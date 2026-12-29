# -*- coding: utf-8 -*-
"""FastAPI 主服务：识别/评分接口 + 模板管理 + 反馈回流 + 模型版本管理"""
import os
import math
import requests
from threading import RLock
queue_lock=RLock()
from tools import choice_geometry as cg
import time
import uuid
import json
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from . import config
from .services import capture, review, detector, sheet, grader, store, labelstudio, assets, stats as stats_svc

app = FastAPI(title="答题卡扫描批改后端", version="1.0")
# 允许小程序/H5 跨域
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

UPLOAD_DIR = os.path.join(config.DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _resolve_model(version: str = None) -> str:
    reg = detector.load_registry(config.MODEL_REGISTRY)
    ver = version or reg.get("default", config.DEFAULT_MODEL_VERSION)
    for v in reg["versions"]:
        if v["version"] == ver:
            return os.path.join(config.MODEL_DIR, v["file"])
    raise HTTPException(404, f"模型版本不存在: {ver}")


# ---------- 健康检查 ----------
@app.get("/api/health")
def health():
    reg = detector.load_registry(config.MODEL_REGISTRY)
    return {"status": "ok", "models": reg["versions"], "default": reg.get("default"),
            "labelstudio": labelstudio.ls_available()}


# ---------- 模板管理（选择题矩阵模板：PDF 自动提取 / 外部写入） ----------
@app.post("/api/templates")
def create_template(template: dict):
    """保存答题卡样式模板。字段: name, page{w,h}, regions[{qid,x,y,w,h,options,multi,answer,score}]
    坐标使用归一化 0-1，便于适配不同拍摄分辨率"""
    if template.get("id") == capture.WILD and not capture.valid(template):
        raise HTTPException(422, "Wild-OMR 需按题号配置 40 道 A–E 单选题的参考答案")
    for r in template.get("regions", []):
        score = r.get("score", 1)
        if type(score) not in (int, float) or not math.isfinite(score) or score <= 0:
            raise HTTPException(422, "每题分值必须为正数")
    template["score_total"] = sum(r.get("score", 1) for r in template.get("regions", []))
    tid = store.save_template(template)
    return {"id": tid}


@app.get("/api/templates")
def get_templates():
    items = store.list_templates()
    if not any(t["id"] == capture.WILD for t in items):
        items.append(capture.template())
    return items


@app.get("/api/templates/{tid}")
def get_template(tid: str):
    t = store.load_template(tid)
    if not t and tid == capture.WILD:
        return capture.template()
    if not t:
        raise HTTPException(404, "模板不存在")
    return t


# ---------- 核心识别与评分 ----------
@app.post("/api/grade")
def grade_sheet(image: UploadFile = File(...), template_id: str = Form("auto"),
                      model_version: str = Form(None), compact: bool = Form(False)):
    """完整流程：矩阵圆环定位 → 朝向判定/旋转 → 矩形裁+边距 → 气泡识别 → YOLO 检测 → 评分"""
    t0 = time.perf_counter()
    img_bytes = image.file.read()
    if not img_bytes:
        raise HTTPException(400, "上传图片为空")
    arr = np.frombuffer(img_bytes, np.uint8)
    if template_id in ("auto", capture.WILD):
        try:
            gray = capture.w.decode(img_bytes)
        except (ValueError, cv2.error):
            raise HTTPException(400, "无法解码图片")
        data = capture.inspect_wild(gray)
        if data is not None:
            quality = data["quality"]
            if quality["level"] == "retake":
                raise HTTPException(422, "请重拍：" + "".join(quality["reasons"]))
            return capture.save_wild(data, img_bytes, UPLOAD_DIR, compact, t0)
        if template_id == capture.WILD:
            raise HTTPException(422, "请重拍：未找到 Wild-OMR 四角方块与题行。" + capture.photo_hint(gray))
        template_id = capture.ENGLISH
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解码图片")

    decoded_at = time.perf_counter()
    template = store.load_template(template_id)
    if not template:
        raise HTTPException(404, "模板不存在")

    if len(template.get("anchors", [])) != 4 or not template.get("regions"):
        raise HTTPException(422, "请使用四角圆环选择题模板")
    for r in template["regions"]:
        labels = {o["label"] for o in r.get("options", [])}
        answer = r.get("answer")
        if (r.get("type", "choice") != "choice" or not answer or not isinstance(answer, list)
                or not set(answer) <= labels or (not r.get("multi") and len(answer) != 1)):
            raise HTTPException(422, f"请检查选择题模板和参考答案 {r.get('qid', '')}")
    corrected, corners = sheet.process_sheet(img)
    if corrected is None:
        raise HTTPException(422, "请重拍：无法确认版面，请拍全英语卡圆环或 Wild-OMR 四角方块。" + capture.photo_hint(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))

    located_at = time.perf_counter()
    model_path = _resolve_model(model_version)
    reg = detector.load_registry(config.MODEL_REGISTRY)
    version = model_version or reg.get("default")
    # 类别表：新轮选择题模型为两类（anchor/bubble），旧模型兼容缺省
    ver_meta = next((v for v in reg["versions"] if v["version"] == version), {})
    classes = ver_meta.get("classes", ["anchor", "bubble"])

    if classes != ["anchor", "bubble"]:
        raise HTTPException(422, "请选择两类选择题模型")
    bubbles = sheet.read_bubbles(corrected, template, corners)
    student_id = ""   # 本卡座号为手写，无考号涂卡区，按文件名/人工核对
    result = review.summarize(grader.grade(bubbles, template))

    # A2 模型接入主链路：v3+ 模型对校正图全量检测
    # 1) 锚点检测与 CV 定位交叉验证（定位可信度）
    # 2) 检测框直接作预标注（模型驱动，可量化可进化）
    graded_at = time.perf_counter()
    model_dets = []
    if classes and "anchor" in classes:
        try:
            model_dets = detector.detect(model_path, corrected, conf_thr=0.35)
        except Exception as e:
            print(f"[detect] 主链路检测失败，退化为纯CV: {e}")
    cls_idx = {c: i for i, c in enumerate(classes)}
    det_anchors = [d for d in model_dets if d.get("class") == cls_idx.get("anchor")]
    # 检测数量相等仍可能重复或错位，逐角核对中心距离。
    centers = np.array([[(x1+x2)/2, (y1+y2)/2]
                        for d in det_anchors for x1,y1,x2,y2 in [d["bbox"]]])
    tolerance = .04 * min(corrected.shape[:2])
    model_ok = len(centers) == 4 and all(
        np.min(np.linalg.norm(centers - pt, axis=1)) <= tolerance for pt in corners)
    detected_at = time.perf_counter()

    rec_id = f"rec_{uuid.uuid4().hex[:12]}"
    img_path = os.path.join(UPLOAD_DIR, f"{rec_id}.jpg")
    try:
        cv2.imencode(".jpg", img)[1].tofile(img_path)  # 中文路径下 imwrite 会失败
    except Exception:
        raise HTTPException(500, "图片保存失败")
    # 校正图单独落盘：反馈回流/LS 任务统一用校正图（坐标体系自洽）
    corrected_path = os.path.join(UPLOAD_DIR, f"{rec_id}_corrected.jpg")
    try:
        cv2.imencode(".jpg", corrected)[1].tofile(corrected_path)
    except Exception:
        corrected_path = None
    # 预标注快照（A2）：模型驱动——优先用检测框（含置信度）；
    # 模型不可用时回退模板几何框，并记录来源以便量化预标注价值
    ch, cw = corrected.shape[:2]
    pre_boxes, pre_source = [], "template_geometry"
    if model_ok and (det_bubbles := [d for d in model_dets if d.get("class") == cls_idx.get("bubble")]):
        ver_short = str(version or "").split("-")[-1]
        pre_source = f"model_{ver_short}" if ver_short.startswith("v") else "model"
        for d in model_dets:
            pre_boxes.append({"bbox": d["bbox"], "class": d["class"],
                              "score": d["score"]})
    else:
        # 模板几何回退：anchor(0) + bubble(1)，坐标经 ring 单应映射到裁剪视图
        for cls, *box in cg.template_to_yolo_boxes(template, cw, ch, corners):
            pre_boxes.append({"bbox": list(map(float, box)), "class": cls})
    prepared_at = time.perf_counter()
    stages = [t0, decoded_at, located_at, graded_at, detected_at, prepared_at]
    timing = {name: round((end-start)*1000, 1) for name, start, end in zip(
        ("decode", "locate", "read_grade", "detect", "images"), stages, stages[1:])}
    latency_ms = round((prepared_at - t0) * 1000, 1)
    record = {"quality": capture.english_quality(corrected, bubbles), "timing_ms": timing, "input_bytes": len(img_bytes), "id": rec_id, "template_id": template_id, "model_version": version,
              "student_id": student_id, "result": result,
              "layout_snapshot": {"anchors": template["anchors"], "regions": [
                  {"qid": r["qid"], "options": r["options"]} for r in template["regions"]]},
              "latency_ms": latency_ms, "created_at": time.time(), "image_path": img_path,
              "corrected_path": corrected_path, "corners": corners.tolist(), "pre_boxes": pre_boxes,
              "corrected_wh": [corrected.shape[1], corrected.shape[0]],   # [w,h] 显式宽高
              "locate_confidence": {"cv_corners": corners is not None,
                                    "model_anchors": len(det_anchors),
                                    "consistent": model_ok},
              "pre_source": pre_source}
    store.save_record(record)
    if compact:
        return {k: record[k] for k in ("id", "template_id", "quality", "result", "latency_ms", "model_version",
                                       "timing_ms", "input_bytes", "pre_source")}
    return record


# ---------- 人工改判 ----------
@app.post("/api/records/{rid}/override")
def override(rid: str, body: dict):
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    questions = {q["qid"]: q for q in rec["result"]["per_question"]}
    if not body or not body.keys() <= questions.keys():
        raise HTTPException(422, "缺少题号或题号不存在")
    try:
        for qid, value in body.items():
            review.apply(rec, questions[qid], kind="points", points=value)
    except ValueError as e:
        raise HTTPException(422, str(e))
    rec.pop("confirmed_at", None)
    store.save_record(rec)
    return rec


@app.get("/api/records/{rid}/questions/{qid}/image")
def question_image(rid: str, qid: str):
    rec = store.load_record(rid)
    strip = review.evidence(rec, qid) if rec else None
    if strip is None:
        raise HTTPException(404, "缺少该题截图，请查看整卡")
    return Response(content=cv2.imencode(".png", strip)[1].tobytes(), media_type="image/png",
                    headers={"Cache-Control": "private, no-store"})


@app.post("/api/records/{rid}/questions/{qid}/review")
def review_question(rid: str, qid: str, body: dict):
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    q = next((q for q in rec["result"]["per_question"] if q["qid"] == qid), None)
    if q is None:
        raise HTTPException(404, "题号不存在")
    if not q.get("labels"):
        raise HTTPException(409, "历史记录仅支持分数改判")
    try:
        review.apply(rec, q, kind=body.get("kind"), selected=body.get("selected", []))
    except ValueError as e:
        raise HTTPException(422, str(e))
    rec.pop("confirmed_at", None)
    store.save_record(rec)
    return {"id": rid, "result": rec["result"]}


# ---------- 异常反馈回流 ----------
@app.post("/api/feedback")
def feedback(rid: str = Form(...), reason: str = Form("manual"),
             note: str = Form("")):
    """用户上报识别错误 → 去重入队 → (若配置)回流 Label Studio"""
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    # 校正图为 LS 任务载体；缺失时回退原图
    img_path = rec.get("corrected_path") or rec.get("image_path")
    if img_path and os.path.exists(img_path):
        with open(img_path, "rb") as f:
            img_bytes = f.read()
    else:  # 图像缺失时以记录内容做哈希，反馈仍可入队
        import json as _j
        img_bytes = _j.dumps(rec.get("result", {})).encode()
        img_path = None
    fb = {"record_id": rid, "template_id": rec.get("template_id"), "reason": reason, "note": note,
          "status": "queued",
          "image_hash": labelstudio.image_hash(img_bytes),
          "model_version": rec.get("model_version"),
          "review_history": rec.get("review_history", []),
          "prediction_snapshot": rec.get("machine_result", rec["result"])}   # 留存当时预测快照
    with queue_lock:
        key, is_new = store.add_feedback(fb)
        queued = next(f for f in store.list_feedback() if f["image_hash"]==key)
        if queued.get("status","queued")=="queued" and rec.get("corrected_path"):
            _push(queued)
        queued=next(f for f in store.list_feedback() if f["image_hash"]==key)
        return {"status":queued.get("status","queued"),"priority":queued.get("priority",0),
                "queued":True,"new_task":is_new,"image_hash":key,
                "labelstudio_task":queued.get("task_id")}


def _push(fb):
    key=fb["image_hash"]
    rec=store.load_record(fb["record_id"])
    if not rec or rec.get("template_id") == capture.WILD or not rec.get("corrected_path"):
        return
    try:
        task=labelstudio.push_task(rec["corrected_path"],rec["pre_boxes"],rec["corrected_wh"],
            rec["model_version"]+"/"+rec.get("pre_source",""),task_id=fb.get("task_id"),
            remember=lambda t: store.update_feedback_status(key,"queued",task_id=t))
        if task:
            store.update_feedback_status(key,"imported",task_id=task,last_error=None)
    except (ValueError,requests.RequestException,OSError) as e:
        store.update_feedback_status(key,"queued",last_error=type(e).__name__)


@app.post("/api/feedback/{key}/sync")
def sync_feedback(key:str):
    with queue_lock:
        fb=next((f for f in store.list_feedback() if f.get("image_hash")==key),None)
        if not fb:
            raise HTTPException(404,"未知反馈")
        if fb["status"]=="queued":
            _push(fb)
        elif fb["status"] in ("imported","annotated"):
            rec=store.load_record(fb["record_id"])
            try:
                ann=labelstudio.approved(fb["task_id"],rec["corrected_wh"])
            except (ValueError,KeyError,requests.RequestException) as e:
                raise HTTPException(409,"请核实项目、标注内容及任务状态") from e
            store.update_feedback_status(key,"annotated",annotation=ann)
        return next(f for f in store.list_feedback() if f["image_hash"]==key)


@app.post("/api/records/{rid}/confirm")
def confirm(rid:str):
    rec=store.load_record(rid)
    if not rec:
        raise HTTPException(404,"记录不存在")
    if any(q["status"]=="ambiguous" for q in rec["result"]["per_question"]):
        raise HTTPException(409,"请先核对存疑题")
    rec["confirmed_at"]=time.time()
    store.save_record(rec)
    return {"confirmed":True}


@app.get("/api/records/{rid}/boxes")
def boxes(rid:str):
    rec=store.load_record(rid)
    if not rec or not rec.get("corrected_path"):
        raise HTTPException(404,"无校正图")
    img=cv2.imdecode(np.fromfile(rec["corrected_path"],np.uint8),1)
    for d in rec["pre_boxes"]:
        l,t,r,b=map(round,d["bbox"])
        cv2.rectangle(img,(l,t),(r,b),(0,170,255) if d["class"]==0 else (75,178,30),2)
    if rec.get("template_id") != capture.WILD:
        img=cv2.rotate(img,cv2.ROTATE_90_COUNTERCLOCKWISE)
    return Response(cv2.imencode(".jpg",img)[1].tobytes(),media_type="image/jpeg")


@app.get("/api/feedback")
def feedback_list():
    return store.list_feedback()


@app.get("/api/feedback/stats")
def feedback_stats():
    """待处理统计（小程序/前端同步展示）"""
    return store.feedback_stats()


# ---------- 数据资产化（P0-2） ----------
@app.post("/api/datasets/export")
def datasets_export(body: dict):
    """构建数据集版本快照。body: {name, sources:{synthetic:<dir>:1}}"""
    try:
        with queue_lock:
            manifest = assets.export_dataset(body["name"], body.get("sources", {}),body.get("feedback_hashes"))
    except (ValueError,KeyError,OSError) as e:
        raise HTTPException(409,"数据版本冲突、文件无效或标注未就绪") from e
    return manifest


@app.post("/api/datasets/{name}/lock-test")
def datasets_lock(name: str):
    """划出并锁定测试集（锁定后仅评估，不参与训练/调参）"""
    try:
        return assets.lock_test_split(name)
    except (ValueError,OSError) as e:
        raise HTTPException(409,"需要独立且完整的测试图片和标签") from e


@app.get("/api/datasets/{name}/verify")
def datasets_verify(name: str):
    manifest = datasets_get(name)
    ds_dir = assets.folder(name)
    return assets.verify_testset(ds_dir, manifest.get("locked_test_files", []))


@app.get("/api/datasets/{name}")
def datasets_get(name: str):
    try:
        return json.loads((assets.folder(name)/"manifest.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise HTTPException(404, "数据集版本不存在")


# ---------- 模型版本管理 ----------
@app.get("/api/models")
def list_models():
    return detector.load_registry(config.MODEL_REGISTRY)


# 准入门槛：新版本 mAP50 不得低于当前默认版本的 (1 - GAP) 倍，否则拒绝切换
ADMIT_GAP = 0.05


@app.post("/api/models/{version}/activate")
def activate_model(version: str):
    """上线准入校验 + 流量切换 + 回滚指针 + 审计历史（考核⑤）"""
    reg = detector.load_registry(config.MODEL_REGISTRY)
    ver = next((v for v in reg["versions"] if v["version"] == version), None)
    if not ver:
        raise HTTPException(404, "版本不存在")
    if ver.get("classes") != ["anchor", "bubble"] or not os.path.isfile(_resolve_model(version)):
        raise HTTPException(409, "只能激活已导出的两类选择题模型")
    # 准入校验：指标门槛
    cur = next((v for v in reg["versions"] if v["version"] == reg.get("default")), {})
    m_new = (ver.get("metrics") or {}).get("mAP50")
    m_cur = (cur.get("metrics") or {}).get("mAP50")
    if m_new is None:
        raise HTTPException(409, "缺少验证指标")
    if m_cur is not None and m_new < m_cur * (1 - ADMIT_GAP):
        raise HTTPException(409, f"准入拒绝: {version} mAP50={m_new} 低于当前默认 {m_cur} 的 {1-ADMIT_GAP:.0%}")
    prev = reg.get("default")
    reg["default"] = version
    reg.setdefault("history", []).append({
        "time": time.time(), "action": "activate", "version": version,
        "previous": prev, "actor": "api", "admitted": True})
    # 原子写（tempfile + replace），避免多 worker 写坏
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=config.MODEL_DIR, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, config.MODEL_REGISTRY)
    return {"default": version, "previous": prev,
            "rollback": f"POST /api/models/{prev}/activate 可一键回滚"}


@app.get("/api/models/history")
def model_history():
    return detector.load_registry(config.MODEL_REGISTRY).get("history", [])


# ---------- 数据集快照（数据资产化） ----------
@app.post("/api/snapshots")
def snapshot(body: dict):
    """body: {dataset_version, counts:{train,val,test}, sources:{...}} 记录数据集版本快照"""
    import json as _json
    name = f"snapshot_{body.get('dataset_version', int(time.time()))}.json"
    with open(os.path.join(config.SNAPSHOT_DIR, name), "w", encoding="utf-8") as f:
        _json.dump(body, f, ensure_ascii=False, indent=2)
    return {"saved": name}


@app.get("/api/records")
def records():
    return store.list_records()


@app.get("/api/records/{rid}/image")
def record_image(rid: str):
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    return FileResponse(rec["image_path"], media_type="image/jpeg")


@app.get("/api/records/{rid}/annotated")
def record_annotated(rid: str):
    """批改结果叠加图：气泡框按对错着色（小程序展示用），返回 JPEG"""
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    src = rec.get("corrected_path") or rec.get("image_path")
    if not src or not os.path.exists(src):
        raise HTTPException(404, "图像缺失")
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)  # 中文路径 imread 会失败
    tpl = rec.get("layout_snapshot") or store.load_template(rec["template_id"]) or {"regions": []}
    color = {"read": (165, 121, 64), "correct": (46, 164, 79), "wrong": (34, 34, 207),
             "blank": (150, 150, 150), "ambiguous": (0, 135, 191),
             "multi-error": (34, 34, 207), "erased": (34, 34, 207), "multi-partial": (0, 135, 191),
             "manual": (191, 135, 0)}
    h, w = img.shape[:2]
    status_map = {q["qid"]: q["status"] for q in rec["result"]["per_question"]}
    if rec.get("template_id") == capture.WILD:
        mapped = [(r, [sheet._box_px(o, w, h, None) for o in r["options"]]) for r in tpl["regions"]]
    else:
        mapped, _M = sheet.map_option_boxes(img, tpl, rec.get("corners") if rec.get("corrected_path") else None)
    for region, px in mapped:
        st = status_map.get(region["qid"])
        if not st:
            continue
        c = color.get(st, (150, 150, 150))
        for (x1, y1, x2, y2) in px:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3)
    if rec["template_id"] == "english_midterm" and rec.get("corrected_path"):
        # 该模板的规范矩阵为竖排，转回教师习惯的横排后再显示。
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    out = os.path.join(UPLOAD_DIR, f"{rid}_annotated.jpg")
    cv2.imencode(".jpg", img)[1].tofile(out)
    return FileResponse(out, media_type="image/jpeg")


@app.get("/api/stats/questions")
def question_stats():
    """B1 错题率统计：按模板聚合全部记录，每题错误率排名（教师重点讲题依据）"""
    return stats_svc.question_error_stats(store.list_records())


@app.get("/api/records/export.csv")
def records_csv():
    """成绩单 CSV 导出（考核⑤演示物）"""
    import csv as _csv
    import io
    buf = io.StringIO()
    writer = _csv.writer(buf)
    writer.writerow(["record_id", "template_id", "model_version",
                     "total", "latency_ms", "time", "pending_review"])
    for rec in store.list_records():
        if rec["result"].get("read_only"):
            continue
        writer.writerow([rec["id"], rec["template_id"],
                         rec.get("model_version", ""),
                         rec["result"]["total"], rec.get("latency_ms", ""),
                         time.strftime("%Y-%m-%d %H:%M:%S",
                                       time.localtime(rec.get("created_at", 0))),
                         sum(q["status"] == "ambiguous" for q in rec["result"]["per_question"])])
    return Response(content=buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=records.csv"})


@app.get("/api/records/{rid}")
def record_detail(rid: str):
    rec = store.load_record(rid)
    if not rec:
        raise HTTPException(404, "记录不存在")
    return {k: rec.get(k) for k in ("id", "result", "latency_ms", "model_version", "template_id", "quality", "pre_source", "confirmed_at")}
