"""Local integration demo with explicit machine-generated fixtures. Never submit as human labels."""
import os, json, csv, argparse, time, shutil
from pathlib import Path
from tools.course_train import LAB, ROOT, save, source, digest, START
from tools import choice_geometry as cg
from app import config
import cv2,numpy as np

def setup(private,home):
    info=json.loads(Path(private).read_text(encoding='utf-8-sig'))
    assert info['LABEL_STUDIO_URL'].startswith('http://127.0.0.1:')
    for k,v in info.items():
        if k.startswith('LABEL_STUDIO_'):
            setattr(config,k,v)
    config.DATA_DIR=str(home/'data')
    config.MODEL_DIR=str(home/'models')
    config.MODEL_REGISTRY=str(home/'models/registry.json')
    for s in ['records','feedback','snapshots']:
        path=home/'data'/s
        path.mkdir(exist_ok=True,parents=True)
        setattr(config,s.rstrip('s').upper()+'_DIR',str(path))
    (home/'models').mkdir(exist_ok=True)
    versions=[]
    for k in ['K0','F','R','K2']:
        weights=LAB/'runs'/k/'weights/best.onnx'
        assert digest(weights)==json.loads((LAB/k/'finished.json').read_text())['onnx']
        shutil.copyfile(weights,home/'models'/(k+'.onnx'))
        rows=list(csv.DictReader((LAB/'runs'/k/'results.csv').read_text().splitlines()))
        best=max(rows,key=lambda row:float(row['metrics/mAP50-95(B)']))
        versions.append(dict(version=k,file=k+'.onnx',classes=['anchor','bubble'],dataset_version=k,
              metrics={'mAP50':float(best['metrics/mAP50(B)'])},eval_split='val 032-035'))
    if not Path(config.MODEL_REGISTRY).exists():
        save(Path(config.MODEL_REGISTRY),{'default':'K0','versions':versions,'history':[]})
    from app.services import labelstudio as ls
    if not (home/'project.json').exists():
        pid=ls.create_project('MCQ-loop-'+str(int(time.time())))
        save(home/'project.json',dict(project=pid))
    config.LABEL_STUDIO_PROJECT=json.loads((home/'project.json').read_text())['project']
    return ls

def auto_annotation(rec,ls):
    # Explicit fixture generated independently from template geometry, not an annotator.
    w,h=rec['corrected_wh']
    tpl=json.loads((ROOT/'data/templates/english_midterm.json').read_text(encoding='utf8'))
    boxes=cg.template_to_yolo_boxes(tpl,w,h,rec['corners'])
    rs=ls.rectangles([dict(bbox=list(map(float,b)),**{'class':k}) for k,*b in boxes],w,h)
    for r in rs:
        r['id']='auto_'+r['id']
    M=cv2.getPerspectiveTransform(np.float32([[a['x']*1135,a['y']*1807] for a in tpl['anchors']]),np.float32(rec['corners']))
    for q in tpl['regions']:
        a=q['options'][0]
        x,y=(a['x']+a['w']/2)*1135,a['y']*1807
        pts=cv2.perspectiveTransform(np.float32([[[x+i,y+j] for i in (-16,16) for j in (-40,0)]]),M)[0]
        box=[*pts.min(0).tolist(),*pts.max(0).tolist()]
        r=ls.rectangles([{'bbox':box,'class':1}],w,h)[0]
        r['id']='auto_'+q['qid']
        r['value']['rectanglelabels']=['number']
        rs.extend([r,dict(id=r['id'],from_name='text',to_name='image',type='textarea',
                          value={'text':[q['qid'][1:]]})])
    return rs

def trial_pool(ls,home):
    """Two projects with equal sized groups. No annotations are submitted by this script."""
    from app.services import detector
    import random
    if (home/'trial.json').exists():
        return
    old=config.LABEL_STUDIO_PROJECT
    ids=[f'real_{n:03}' for n in [*range(1,7),*range(8,22)]]
    random.Random(42).shuffle(ids)
    trials=[]
    for i,mode in enumerate(['manual','assisted']):
        pid=ls.create_project('MCQ-'+mode+'-'+str(int(time.time())))
        config.LABEL_STUDIO_PROJECT=pid
        items=ids[i::2]
        tasks=ls.upload_many([source(s,'images') for s in items])
        for task in tasks:
            obj=ls.api('GET',f'tasks/{task}/')
            s=next(s for s in items if s+'.jpg' in json.dumps(obj['data']))
            if i:
                im=cg.imread_unicode(str(source(s,'images')))
                boxes=detector.detect(str(home/'models/K0.onnx'),im,conf_thr=.35)
                ls.predict(task,boxes,im.shape[1::-1],'K0')
            trials.append(dict(mode=mode,project=pid,task=task,stem=s))
    config.LABEL_STUDIO_PROJECT=old
    save(home/'trial.json',trials)

def demo(ls,home):
    from fastapi.testclient import TestClient
    from app import main
    client=TestClient(main.app)
    def post(path,**kw):
        r=client.post('/api/'+path,**kw)
        r.raise_for_status()
        return r.json()
    def grade(stem):
        return post('grade',files={'image':('demo.jpg',source(stem,'images').read_bytes(),'image/jpeg')},
                    data={'template_id':'english_midterm'})
    evidence={'project':config.LABEL_STUDIO_PROJECT,'annotation_method':'geometry_demo','switch':[]}
    for model in ('K2','K0'):
        act=post(f'models/{model}/activate')
        rec=grade('real_002')
        assert rec['model_version']==model
        evidence['switch'].append(dict(version=model,previous=act['previous'],score=rec['result']['total']))
    rid=rec['id']
    assert client.get('/api/records/'+rid+'/boxes').status_code==200
    fb=post('feedback',data=dict(rid=rid,reason='low_score',note='geometry_demo'))
    again=post('feedback',data=dict(rid=rid,reason='low_score',note='duplicate fixture'))
    assert not again['new_task'] and fb['labelstudio_task']==again['labelstudio_task']
    task=fb['labelstudio_task']
    print('feedback',fb,flush=True)
    assert task
    obj=ls.api('GET',f'tasks/{task}/')
    assert obj['predictions']
    if not obj['annotations']:
        ls.api('POST',f'tasks/{task}/annotations/',json={'result':auto_annotation(rec,ls)})
    h=fb['image_hash']
    if fb['status']!='used_in_ds':
        item=post('feedback/'+h+'/sync')
        assert item['status']=='annotated'
        post('datasets/export',json=dict(name='loop1',sources={'feedback':[h]}))
    path=home/'data/datasets/loop1'
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf8'))
    entry=manifest['files'][0]
    labels=np.loadtxt(path/entry['label'])
    assert len(labels)==239 and manifest['counts']['ocr']==60
    evidence.update(task=task,predictions=len(obj['predictions'][0]['result']),source=rec['pre_source'],
                    feedback=h,annotation=entry['annotation'],boxes=len(labels),ocr=manifest['counts']['ocr'],
                    stats=client.get('/api/feedback/stats').json(),duplicates=int(not again['new_task']))
    save(home/'evidence.json',evidence)
    print(evidence)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('private')
    p.add_argument('action',choices=['demo','trials','serve'])
    a=p.parse_args()
    home=LAB/'local'
    ls=setup(a.private,home)
    if a.action=='serve':
        import uvicorn
        uvicorn.run('app.main:app',host='127.0.0.1',port=8100)
    elif a.action=='trials':
        trial_pool(ls,home)
    else:
        demo(ls,home)
