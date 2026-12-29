"""Two known layouts. No answer files, filenames, QR content or course data used for routing."""
from pathlib import Path
import time
import uuid
import cv2
import numpy as np
from . import wild_omr as w, grader, store, review

WILD='wild_omr'
ENGLISH='english_midterm'
VERSION='wild-grid-v2'

def template():
    return dict(id=WILD,name='Wild-OMR · 40 题五选一',page=dict(w=w.W,h=w.H),score_total=40,
                regions=[dict(qid=f'q{i+1}',score=1,multi=False,answer=[],
                              options=[dict(label=x) for x in 'ABCDE']) for i in range(40)])

def valid(t):
    return len(t.get('regions',[]))==40 and all(
        r.get('qid')==f'q{i+1}' and not r.get('multi') and
        [o.get('label') for o in r.get('options',[])]==list('ABCDE') and
        isinstance(r.get('answer'),list) and len(r['answer'])==1 and r['answer'][0] in list('ABCDE')
        for i,r in enumerate(t['regions']))

def photo_hint(g):
    sample=g[::6,::6]
    if np.percentile(sample,85)<130:
        return '环境偏暗，请开灯补光，保持手机稳定。'
    if np.mean(sample>=250)>.16:
        return '画面较亮，请避开直射光和反光区域。'
    return '请铺平纸张，拍全四角标记，靠近对焦后重拍。'

def quality(reasons,critical=False):
    return dict(level='retake' if critical else ('review' if reasons else 'ok'),
                reasons=list(dict.fromkeys(reasons)))

def english_quality(img,bubbles):
    small=cv2.resize(img,(430,620),interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    reasons=[]
    if np.percentile(g,85)<112:
        reasons.append('光线偏暗，补光后拍摄更容易分辨浅涂。')
    if cv2.Laplacian(g,cv2.CV_32F).var()<18:
        reasons.append('画面模糊，请对焦并保持手机稳定。')
    if sum(v['ambiguous'] for v in bubbles.values())>=5:
        reasons.append('多处笔迹不确定，请检查整页光照与对齐。')
    return quality(reasons)

def recover_markers(gray):
    """Repair narrow gaps in solid squares only for pose estimation."""
    k=max(3,round(max(gray.shape)*.0035)|1)
    fixed=cv2.morphologyEx(gray,cv2.MORPH_OPEN,np.ones((k,k),np.uint8))
    # Remove thin type that may have joined a marker after gap repair.
    fixed=cv2.morphologyEx(fixed,cv2.MORPH_CLOSE,np.ones((k+2,k+2),np.uint8))
    target=np.float32([[0,0],[w.W,0],[w.W,w.H],[0,w.H]])
    for quad in w.frames(fixed,True)[:2]:
        for rot in range(4):
            M=cv2.getPerspectiveTransform(np.roll(quad,rot,axis=0),target)
            page=cv2.warpPerspective(gray,M,(w.W,w.H),borderValue=255)
            offsets,confidence=w.row_offsets(page)
            signal=float(np.median(confidence))
            if signal>.32 and abs(np.median(offsets[::10,1]))<=56:
                return signal,page,offsets,confidence
    return None

def pose(gray):
    # Recover contrast before locating markers in dark scenes. The normal route
    # never pays for a second pass unless the geometry looks unreliable.
    if min(gray.shape)<260:
        return None
    small=gray[::8,::8]
    lo,hi=np.percentile(small,[1,95])
    if hi<35 or hi-lo<10:
        return None
    dim=hi<154
    def stretch():
        return np.clip((gray.astype(np.float32)-lo)*220/max(hi-lo,30)+18,0,255).astype(np.uint8)
    first=w.locate(stretch() if dim else gray)
    if first is None or first[0]<.30:
        second=w.locate(gray if dim else stretch())
        if second is not None and (first is None or second[0]>first[0]):
            first=second
    if first is None:
        first=recover_markers(gray)
    return first

def samples(page,offsets):
    """Fit neighbouring row slopes, then align bubble centres to printed rings."""
    x=np.clip(w.X+offsets[:,0,None],13,w.W-14)
    shift=offsets[:,1].reshape(4,10)
    slope=np.gradient(shift,axis=0).reshape(40,1)
    y=w.Y+offsets[:,1,None]+np.rint(slope*np.arange(-2,3)*32/180).astype(int)
    y=np.clip(y,29,w.H-30)
    response=cv2.matchTemplate(page.astype('float32'),-w.RING,cv2.TM_CCOEFF_NORMED)
    response=np.pad(response,13,constant_values=-1)
    v,u=np.mgrid[-14:15,-9:10]
    around=response[y[:,:,None,None]+v,np.clip(x[:,:,None,None]+u,0,w.W-1)]
    k=(around-.008*np.hypot(u,v)).reshape(40,5,-1).argmax(-1)
    x=np.clip(x+u.ravel()[k],13,w.W-14)
    y=y+v.ravel()[k]
    patches=page[y[:,:,None,None]+w.YY,x[:,:,None,None]+w.XX]
    core=patches[:,:,w.CORE]
    paper=np.median(patches[:,:,w.EDGE],axis=2)
    ink=(paper-np.median(core,axis=2))/np.maximum(paper,35)
    # Saturated paper next to a faded printed outline can erase the visible mark.
    contrast=paper-np.percentile(patches[:,:,w.D<11],10,axis=2)
    glare=((paper>243)&(contrast<22)).any(axis=1)
    return x,y,ink,glare

def inspect_wild(gray):
    placed=pose(gray)
    if placed is None:
        return None
    signal,page,offsets,confidence=placed
    if np.max(np.abs(offsets[:,1]))>150:
        return None
    x,y,ink,glare=samples(page,offsets)
    sorted_ink=np.sort(ink,axis=1)
    high,runner=sorted_ink[:,-1],sorted_ink[:,-2]
    weak=(high-runner<.085)|(high<.115)|(runner>.18)|(confidence<.16)
    shaky=(confidence<.23).reshape(4,10)
    slope=np.abs(np.diff(offsets.reshape(4,10,2),axis=1))
    unstable=(slope[:,:,0]>14).any(1)|(slope[:,:,1]>29).any(1)|(shaky.sum(1)>=4)
    pending=weak|glare|np.repeat(unstable,10)
    reasons=[]
    if glare.any():
        reasons.append('局部高光可能遮住笔迹，请调整光源方向。')
    if signal<.34 or unstable.any():
        reasons.append('检测到题行弯曲或错位，建议铺平纸张并垂直重拍。')
    if weak.sum()>=4:
        reasons.append('多题墨迹或行位置不确定，建议检查整张照片。')
    critical=bool(signal<.245 or unstable.sum()>=2 or glare.sum()>=6 or weak.sum()>=9)
    return dict(page=page,x=x,y=y,ink=ink,choice=ink.argmax(1),pending=pending,
                quality=quality(reasons,critical),glare=glare,weak=weak)

def save_wild(data,raw,folder,compact,start):
    """Keep the registered image for evidence. Never use the public transcription to grade."""
    tpl=store.load_template(WILD) or template()
    scored=valid(tpl)
    answers={}
    regions=[]
    boxes=[]
    for i,r in enumerate(tpl['regions']):
        options=[]
        for j,label in enumerate('ABCDE'):
            x,y=int(data['x'][i,j]),int(data['y'][i,j])
            options.append(dict(label=label,x=(x-11)/w.W,y=(y-11)/w.H,w=22/w.W,h=22/w.H))
            boxes.append({'bbox':[x-11,y-11,x+11,y+11],'class':1})
        regions.append(dict(qid=r['qid'],options=options))
        strengths=data['ink'][i]
        marks=['ABCDE'[int(data['choice'][i])]]
        if strengths.max()<.05:
            marks=[]
        elif (strengths>.22).sum()>1:
            marks=[c for c,a in zip('ABCDE',strengths) if a>.22]
        answers[r['qid']]=dict(selected=marks,ambiguous=bool(data['pending'][i]),
            mark_reason='glare' if data['glare'][i] else ('unclear' if data['weak'][i] else ('alignment' if data['pending'][i] else 'filled')))
    result=grader.grade(answers,tpl)
    result['read_only']=not scored
    if not scored:
        result['total']=None
        for q in result['per_question']:
            q['got']=None
            if q['status']!='ambiguous':
                q['status']='read'
    review.summarize(result)
    rid='rec_'+uuid.uuid4().hex[:12]
    orig=Path(folder)/(rid+'.jpg')
    crop=Path(folder)/(rid+'_corrected.jpg')
    orig.write_bytes(raw if raw.startswith(b'\xff\xd8') else cv2.imencode('.jpg',cv2.imdecode(np.frombuffer(raw,np.uint8),1))[1].tobytes())
    cv2.imencode('.jpg',data['page'],[cv2.IMWRITE_JPEG_QUALITY,96])[1].tofile(crop)
    ms=round(1000*(time.perf_counter()-start),1)
    rec=dict(id=rid,template_id=WILD,model_version=VERSION,quality=data['quality'],result=result,
           latency_ms=ms,timing_ms={'reader_and_save':ms},input_bytes=len(raw),pre_source='local_grid',
           created_at=time.time(),image_path=str(orig),corrected_path=str(crop),corrected_wh=[w.W,w.H],
           layout_snapshot={'regions':regions},pre_boxes=boxes)
    store.save_record(rec)
    return {k:rec[k] for k in ('id','template_id','quality','model_version','latency_ms','timing_ms',
                                 'input_bytes','result','pre_source')} if compact else rec
