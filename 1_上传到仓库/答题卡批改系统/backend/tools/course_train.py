"""Reproducible retrospective study. Run as python -m tools.course_train from backend."""
import hashlib, json, os, shutil
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'dataset_choice_v1'
LAB = ROOT / 'course'
START = [f'real_{i:03}' for i in range(8,20)] + [f'syn_train_{i:05}' for i in range(12)]
POOL = [f'real_{i:03}' for i in [*range(1,7), *range(20,32)]]
VAL = [f'real_{i:03}' for i in range(32,36)]
TEST = [f'real_{i:03}' for i in range(36,41)]
CONFIG = dict(imgsz=960, batch=4, workers=0, seed=42, optimizer='AdamW', lr0=.001,
              warmup_epochs=2, mosaic=0., fliplr=0., translate=.025, scale=.1,
              plots=False, device=0, amp=False, deterministic=True, patience=0)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2),encoding='utf8')

def source(stem, kind):
    return BASE/kind/('val' if stem in TEST else 'train')/(stem+('.jpg' if kind=='images' else '.txt'))

def freeze():
    groups = START+POOL+VAL+TEST
    assert len(groups)==len(set(groups)) and 'real_007' not in groups and len(START)<=30
    data = dict(start=START, pool=POOL, val=VAL, test=TEST, budget=6,
                selection='K0 count deviations + low-confidence sum, two successive batches of six',
                seed=42, truth='template projection (silver labels)', runs={'K0':24,'F':12,'R':12,'K2':12},
                config=CONFIG, pretrained=digest(ROOT/'yolov8n.pt'), code=digest(Path(__file__)),
                files={str(source(x,k).relative_to(BASE).as_posix()):digest(source(x,k))
                       for x in groups for k in ('images','labels')})
    path=LAB/'protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != data:
            raise ValueError('Protocol or files changed. Use a fresh study directory.')
    else:
        save(path,data)
    return data

def train(name, ids, parent):
    from ultralytics import YOLO
    ds=LAB/name
    pt=LAB/'runs'/name/'weights/best.pt'
    init=LAB/'runs'/parent/'weights/best.pt' if parent else ROOT/'yolov8n.pt'
    assert not set(ids)&set(TEST+VAL) and len(ids)==len(set(ids))
    manifest=dict(version=name,init=digest(init),parent=parent,train=ids,val=VAL,
                  protocol=digest(LAB/'protocol.json'),counts={'synthetic':12,'real':len(ids)-12})
    if (ds/'manifest.json').exists():
        assert json.loads((ds/'manifest.json').read_text(encoding='utf8'))==manifest
    save(ds/'manifest.json',manifest)
    for split,items in [('train',ids),('val',VAL)]:
        for k in ['images','labels']:
            d=ds/k/split
            d.mkdir(exist_ok=True,parents=True)
            for stem in items:
                shutil.copyfile(source(stem,k),d/source(stem,k).name)
            assert len(list(d.iterdir()))==len(items)
    cfg=ds/'data.yaml'
    cfg.write_text(f"path: {ds.as_posix()}\ntrain: images/train\nval: images/val\nnames: [anchor, bubble]\n",encoding='utf8')
    if not (ds/'finished.json').exists():
        YOLO(str(init)).train(data=str(cfg),epochs=freeze()['runs'][name],project=str(LAB/'runs'),
                              name=name,exist_ok=True,**CONFIG)
        YOLO(str(pt)).export(format='onnx',opset=17,simplify=False,imgsz=CONFIG['imgsz'],device='cpu')
        save(ds/'finished.json',{'weights':digest(pt),'onnx':digest(pt.with_suffix('.onnx'))})
    for suffix,key in [('.pt','weights'),('.onnx','onnx')]:
        assert digest(pt.with_suffix(suffix))==json.loads((ds/'finished.json').read_text())[key]
    return pt

def select(pt):
    from ultralytics import YOLO
    model=YOLO(str(pt))
    queue=[]
    for stem in POOL:
        boxes=model.predict(str(source(stem,'images')),imgsz=960,conf=.35,iou=.45,device=0,verbose=False)[0].boxes
        n=int((boxes.cls==0).sum())
        difficulty=abs(n-4)*10+abs(len(boxes)-n-235)+float((1-boxes.conf).sum())
        queue.append(dict(id=stem,anchors=n,bubbles=len(boxes)-n,priority=difficulty))
    queue.sort(key=lambda x:-x['priority'])
    order=[x['id'] for x in queue]
    selection=dict(queue=queue,F=order[:6],R=Random(42).sample(POOL,6),K2=order[:12])
    save(LAB/'selection.json',selection)
    return selection

if __name__=='__main__':
    os.environ['YOLO_OFFLINE']='true'
    import torch
    torch.set_num_threads(4)
    freeze()
    baseline=train('K0',START,None)
    selection=select(baseline)
    for key in ('F','R','K2'):
        train(key, START+selection[key], 'F' if key=='K2' else 'K0')
