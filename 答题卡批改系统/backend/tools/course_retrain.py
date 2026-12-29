"""Consume an exported Label Studio increment, evaluate on validation, switch & roll back in isolated registry."""
from tools.course_train import LAB, START, VAL, CONFIG, save, digest, source
import json, shutil, os, csv
from pathlib import Path

def main():
    from ultralytics import YOLO
    from app import config
    from app.services import detector
    from fastapi.testclient import TestClient
    import torch
    torch.set_num_threads(4)
    os.environ['YOLO_OFFLINE']='true'
    home=LAB/'local'
    demo=home/'data/datasets/loop1'
    info=json.loads((demo/'manifest.json').read_text(encoding='utf8'))
    entry,=info['files']
    assert entry['origin']=='geometry_demo'
    for field in ['file','label']:
        assert digest(demo/entry[field])==entry['sha256' if field=='file' else 'label_sha256']
    ds=LAB/'L1'
    for split,stems in [('train',START),('val',VAL)]:
        for kind in ('images','labels'):
            out=ds/kind/split
            out.mkdir(parents=True,exist_ok=True)
            for stem in stems:
                shutil.copyfile(source(stem,kind),out/source(stem,kind).name)
    for field in ['file','label']:
        shutil.copyfile(demo/entry[field],ds/entry[field])
    assert len(list((ds/'images/train').glob('*')))==25
    data=ds/'data.yaml'
    data.write_text(f'path: {ds.as_posix()}\ntrain: images/train\nval: images/val\nnames: [anchor, bubble]\n',encoding='utf8')
    model=LAB/'runs/K0/weights/best.pt'
    final=LAB/'runs/L1/weights/best.pt'
    if not final.with_suffix('.onnx').exists():
        YOLO(str(model)).train(data=str(data),epochs=6,project=str(LAB/'runs'),name='L1',exist_ok=True,**CONFIG)
        YOLO(str(final)).export(format='onnx',imgsz=960,opset=17,simplify=False,device='cpu')
    config.DATA_DIR=str(home/'data')
    config.MODEL_DIR=str(home/'models')
    config.MODEL_REGISTRY=str(home/'models/registry.json')
    from app import main as service
    reg=detector.load_registry(config.MODEL_REGISTRY)
    baseline=reg['default']
    assert baseline=='K0'
    rows=list(csv.DictReader((LAB/'runs/L1/results.csv').read_text().splitlines()))
    best=max(rows,key=lambda row:float(row['metrics/mAP50-95(B)']))
    entry_model=dict(version='L1',file='L1.onnx',classes=['anchor','bubble'],dataset_version='K0+loop1',
              metrics={'mAP50':float(best['metrics/mAP50(B)'])},eval_split='val 032-035')
    shutil.copyfile(final.with_suffix('.onnx'),home/'models/L1.onnx')
    reg['versions']=[v for v in reg['versions'] if v['version']!='L1']+[entry_model]
    save(Path(config.MODEL_REGISTRY),reg)
    client=TestClient(service.app)
    acts=[]
    for key in ['L1','K0']:
        response=client.post(f'/api/models/{key}/activate')
        response.raise_for_status()
        rec=client.post('/api/grade',files={'image':('loop.jpg',source('real_002','images').read_bytes(),'image/jpeg')},data={'template_id':'english_midterm'}).json()
        assert rec['model_version']==key
        acts.append(dict(default=key,previous=response.json()['previous'],boxes=len(rec['pre_boxes']),score=rec['result']['total']))
    save(ds/'report.json',dict(training_size=25,validation_size=4,init=digest(model),increment=entry,
        new_weight=digest(final),deployment=entry_model,history=acts,epochs=6))
if __name__=='__main__':
    main()
