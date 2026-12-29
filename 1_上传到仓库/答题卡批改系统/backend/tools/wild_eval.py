"""Run the same two readers on the same already placed images. Blank/rejected = miss."""
import csv
import time
import hashlib
import json
import platform
import cv2
import numpy as np
from tools.wild_data import ZIP, ZipFile, OUT, read, records, manifest, verify, table, frame, dump, split, CONDITIONS, GROUPS, Path
from app.services import wild_omr as omr

def signature():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(omr.__file__),Path(__file__),Path(__file__).with_name('wild_data.py')]}

def predict(z,meta):
    rows={}
    for i,row in enumerate(meta):
        data=frame(z,row)
        start=time.perf_counter()
        image=omr.decode(data)
        decoded=time.perf_counter()
        result=omr.read(image)
        end=time.perf_counter()
        rows[row['filename']]=(result,round((end-start)*1000,2),round((end-decoded)*1000,2))
        if i%100==0:
            print(i,'/',len(meta),flush=True)
    return rows

def review(z,meta,preds):
    # Only the evaluator has access to the transcribed key, after predictions finish.
    answers=json.loads(read(z,'protocol/answer_keys.json'))
    photos=[]
    questions=[]
    for r in meta:
        fn=r['filename']
        res,total,ms=preds[fn]
        key=answers[r['sheet_id']]
        photo=dict(split=split(r),card=r['sheet_id'],device=r['device'],condition=r['condition'],
                   filename=fn,readable=int(res is not None),time_ms=total,reader_ms=ms)
        rows=[]
        for j,truth in enumerate(key['gt']):
            tag=key['notes'].get(str(j+1),{}).get('type','clean')
            ref=chosen=gap=quality=''
            state='重拍'
            if res is not None:
                ref='ABCDE'[res['fixed'][j]]
                chosen='ABCDE'[res['choice'][j]]
                gap=round(float(res['margin'][j]),4)
                quality=round(float(res['quality'][j]),4)
                state='复核' if res['review'][j] else '自动'
            rows.append(dict(filename=fn,question=j+1,kind=tag,gt=truth,fixed=ref,
                             candidate=chosen,status=state,margin=gap,quality=quality,
                             fixed_hit=int(ref==truth),hit=int(chosen==truth),
                             auto_hit=int(state=='自动' and chosen==truth)))
        photo.update(fixed=sum(q['fixed_hit'] for q in rows),hit=sum(q['hit'] for q in rows),
                     pending=sum(q['status']=='复核' for q in rows),
                     auto=sum(q['status']=='自动' for q in rows),auto_hit=sum(q['auto_hit'] for q in rows))
        photos.append(photo)
        questions.extend(rows)
    table(OUT/'逐图识别.csv',photos)
    table(OUT/'逐题识别.csv',questions)
    return photos,questions

def stats(rows):
    n=len(rows)
    auto=sum(r['auto'] for r in rows)
    correct=sum(r['auto_hit'] for r in rows)
    placed=sum(r['readable'] for r in rows)
    return dict(images=n,cards=len(set(r['card'] for r in rows)),readable=placed,
                rejects=n-placed,questions=40*n,fixed=sum(r['fixed'] for r in rows),
                hit=sum(r['hit'] for r in rows),perfect=sum(r['hit']==40 for r in rows),
                pending=sum(r['pending'] for r in rows),auto=auto,auto_hit=correct,auto_wrong=auto-correct,
                p50=round(float(np.median([r['time_ms'] for r in rows])),2),
                p95=round(float(np.percentile([r['time_ms'] for r in rows],95)),2))

def main():
    cv2.setNumThreads(1)
    with ZipFile(ZIP) as z:
        verify(z)
        params=dict(algorithms=signature(),comparison='same pose; fixed centers vs locally corrected centers',
                    loss='rejected page counts as 40 missed questions',split=manifest(z))
        lock=OUT/'reader_lock.json'
        if lock.exists() and json.loads(lock.read_text(encoding='utf8'))!=params:
            raise ValueError('Reader or protocol changed. Use a new study folder.')
        dump(lock,params)
        meta=records(z)
        # Warm up on development data only.
        warm=next(r for r in meta if split(r)=='dev')
        omr.read(omr.decode(frame(z,warm)))
        preds=predict(z,meta)
        photos,questions=review(z,meta,preds)
    test=[p for p in photos if p['split']=='test']
    ids={p['filename'] for p in test}
    summary=dict(opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),
                 development=stats([p for p in photos if p['split']=='dev']),test=stats(test),
                 phone=stats([p for p in test if p['device']!='scan']))
    for dim in ['condition','device','card']:
        summary[dim]={v:stats([p for p in test if p[dim]==v]) for v in sorted(set(p[dim] for p in test))}
    summary['kind']={}
    for tag in GROUPS:
        q=[r for r in questions if r['filename'] in ids and r['kind']==tag]
        summary['kind'][tag]=dict(questions=len(q),hit=sum(r['hit'] for r in q),
            fixed=sum(r['fixed_hit'] for r in q),auto=sum(r['status']=='自动' for r in q),
            auto_hit=sum(r['auto_hit'] for r in q),pending=sum(r['status']=='复核' for r in q))
    dump(OUT/'summary.json',summary)
    table(OUT/'拍摄条件对照.csv',[dict(场景=CONDITIONS[k],**summary['condition'][k]) for k in CONDITIONS])
    table(OUT/'复核候选.csv',sorted([dict(**p,wrong_auto=p['auto']-p['auto_hit']) for p in photos
              if p['pending'] or p['auto_hit']<p['auto'] or not p['readable']],
              key=lambda p:(p['split'],p['readable'],-p['wrong_auto'],-p['pending'])))
    print(summary['test'])
if __name__=='__main__':
    main()
