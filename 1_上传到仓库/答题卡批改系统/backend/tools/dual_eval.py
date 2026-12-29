"""Re-evaluate on historical photos, never use feedback or public truth to choose the layout."""
import csv, json, sys, time, hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import cv2
from app.services import capture,sheet,wild_omr
from tools.wild_data import ZIP, OUT, records,verify,frame,split,table,read,dump

def route(raw):
    start=time.perf_counter()
    g=wild_omr.decode(raw)
    data=capture.inspect_wild(g)
    if data is not None:
        status=data['quality']['level']
    else:
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        crop,_=sheet.process_sheet(img)
        status='english' if crop is not None else 'reject'
    return data,status,round((time.perf_counter()-start)*1000,2)

def run(dev):
    cv2.setNumThreads(1)
    rows=[]
    with ZipFile(ZIP) as z:
        verify(z)
        keys=json.loads(read(z,'protocol/answer_keys.json'))
        for r in records(z):
            if dev!=(split(r)=='dev'):
                continue
            raw=frame(z,r)
            d,status,ms=route(raw)
            pre=np.array([ord(t)-65 for t in keys[r['sheet_id']]['gt']])
            hit=d['choice']==pre if d else np.zeros(40,bool)
            auto=~d['pending'] if d and status!='retake' else np.zeros(40,bool)
            rows.append(dict(file=r['filename'],condition=r['condition'],status=status,ms=ms,
                        raw_hit=int(hit.sum()),auto=int(auto.sum()),correct=int((hit&auto).sum()),
                        review=40-int(auto.sum()) if status in ('ok','review') else 0))
    name='dual_dev' if dev else 'dual_replay'
    table(OUT/(name+'.csv'),rows)
    summary={}
    for cond in ['all',*sorted(set(r['condition'] for r in rows))]:
        group=[r for r in rows if cond=='all' or r['condition']==cond]
        summary[cond]=dict(n=len(group),**{k:sum(r['status']==k for r in group) for k in ('english','retake','reject')},
                      **{k:sum(r[k] for r in group) for k in ('raw_hit','auto','correct','review')},
                      p50=round(float(np.median([r['ms'] for r in group])),2))
    print(json.dumps(summary))
    dump(OUT/(name+'.json'),dict(metrics=summary,source=hashlib.sha256(Path(capture.__file__).read_bytes()).hexdigest()))
def english():
    from tools.wild_data import ROOT
    rows=[]
    for p in sorted((ROOT.parents[1]/'人工填涂答题卡/未裁剪版').glob('*.jpg')):
        _,status,ms=route(p.read_bytes())
        rows.append(dict(file=p.name,status=status,ms=ms))
    if not rows:
        raise FileNotFoundError('需要本地原始英语照片')
    table(OUT/'english_route.csv',rows)
    print(sum(r['status']=='english' for r in rows),len(rows))

if __name__=='__main__':
    if '--english' in sys.argv:
        english()
    else:
        run('--dev' in sys.argv)
