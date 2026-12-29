"""Locked detector replay and paired CPU benchmark. No training or tuning."""
from tools.course_train import LAB, BASE, digest, source, TEST, save, ROOT
from app.services import detector, sheet, grader
from time import perf_counter
import cv2, numpy as np, json, argparse

def match(gt,dets,thr):
    results=[]
    used=set()
    for det in sorted(dets,key=lambda d:-d['score']):
        a=np.array(det['bbox'])
        overlap=np.maximum(0,np.minimum(a[2:],gt[:,2:])-np.maximum(a[:2],gt[:,:2])).prod(1)
        ratios=overlap/((gt[:,2:]-gt[:,:2]).prod(1)+(a[2:]-a[:2]).prod()-overlap+1e-9)
        if used:
            ratios[list(used)]=0
        i=ratios.argmax()
        hit=ratios[i]>=thr
        if hit:
            used.add(i)
        results.append((det['score'],int(hit)))
    return results

def ap(rows,n):
    tp=np.cumsum([ok for _,ok in sorted(rows,key=lambda x:-x[0])])
    p=tp/np.arange(1,len(tp)+1)
    return float(np.mean([p[tp/n>=t].max(initial=0) for t in np.linspace(0,1,101)]))

def verify():
    protocol=json.loads((LAB/'protocol.json').read_text())
    assert protocol['test']==TEST
    for s in TEST:
        for kind in ['images','labels']:
            path=source(s,kind)
            if digest(path)!=protocol['files'][path.relative_to(BASE).as_posix()]:
                raise ValueError('Locked test mismatch '+s)
    return protocol

def measure(k,fmt,imgs):
    import onnxruntime as ort
    path=LAB/'runs'/k/'weights'/('best.'+fmt)
    key='onnx' if fmt=='onnx' else 'weights'
    assert digest(path)==json.loads((LAB/k/'finished.json').read_text())[key]
    if fmt=='pt':
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4)
        net=YOLO(str(path)).model.float().eval().fuse(verbose=False)
        @torch.inference_mode()
        def forward(x):
            return net(torch.from_numpy(x))[0].numpy()
    else:
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        sess=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        def forward(x):
            return sess.run(None,{'images':x})[0]
    def infer(img,threshold):
        lb,scale,dx,dy=detector.letterbox(img,960)
        x=np.ascontiguousarray(lb[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
        return detector.decode(forward(x),scale,dx,dy,threshold,.45)
    counts=[0,0]
    rows={(c,t):[] for c in [0,1] for t in [.5,.75]}
    times=[]
    samples=[]
    for _ in range(3):
        infer(imgs[0],.35)
    for _ in range(5):
        for img in imgs:
            start=perf_counter()
            infer(img,.35)
            times.append((perf_counter()-start)*1000)
    for stem,img in zip(TEST,imgs):
        gt=np.loadtxt(source(stem,'labels'))
        dets=infer(img,.001)
        for c in [0,1]:
            boxes=gt[gt[:,0]==c,1:]*([img.shape[1],img.shape[0]]*2)
            boxes[:,:2]-=boxes[:,2:]/2
            boxes[:,2:]+=boxes[:,:2]
            counts[c]+=len(boxes)
            for t in [.5,.75]:
                ms=match(boxes,[d for d in dets if d['class']==c],t)
                rows[c,t].extend(ms)
                if t==.5:
                    hits=[v for score,v in ms if score>=.35]
                    samples.append(dict(id=stem,cls=c,miss=len(boxes)-sum(hits),extra=len(hits)-sum(hits)))
    out=dict(version=k,format=fmt,bytes=path.stat().st_size,sha256=digest(path),
             p50=float(np.median(times)),p95=float(np.percentile(times,95)),ms=times,
             errors=samples,miss=sum(d['miss'] for d in samples),extra=sum(d['extra'] for d in samples))
    for t in [.5,.75]:
        out[f'mAP{int(t*100)}']=float(np.mean([ap(rows[c,t],counts[c]) for c in [0,1]]))
    print(k,fmt,out['mAP50'],out['mAP75'],out['p50'],out['miss'],out['extra'],flush=True)
    return out

def run(keys,bench,output):
    verify()
    imgs=[cv2.imdecode(np.fromfile(source(s,'images'),np.uint8),1) for s in TEST]
    scores=[]
    tpl=json.loads((ROOT/'data/templates/english_midterm.json').read_text(encoding='utf8'))
    for s,img in zip(TEST,imgs):
        crop,corners=sheet.process_sheet(img)
        if crop is None:
            scores.append(dict(id=s,rejected=True))
            continue
        result=grader.grade(sheet.read_bubbles(crop,tpl,corners),tpl)
        scores.append(dict(id=s,total=result['total'],pending=sum(q['status']=='ambiguous' for q in result['per_question'])))
    metrics=[measure(k,'onnx',imgs) for k in keys]
    if bench:
        metrics.append(measure('K2','pt',imgs))
    save(output,dict(metrics=metrics,scores=scores,protocol=digest(LAB/'protocol.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--versions',nargs='+',choices=['K0','F','R','K2'],default=['K0','F','R','K2'])
    p.add_argument('--bench',action='store_true')
    p.add_argument('--out',default='replay.json')
    a=p.parse_args()
    run(a.versions,a.bench,LAB/a.out)
