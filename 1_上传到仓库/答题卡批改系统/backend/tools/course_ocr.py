"""Extract printed numbers, fine-tune the digit columns of PP-OCRv6's CTC head."""
from tools.course_train import LAB, ROOT, source, freeze, digest, save, TEST, VAL, START, POOL
import numpy as np
import cv2, os, json
from pathlib import Path
from time import perf_counter
import yaml

OCR = LAB/'ocr'
P = Path(os.getenv('COURSE_OCR',Path.home()/'.paddlex/official_models/PP-OCRv6_medium_rec'))/'inference'

def strips(img,corners,tpl):
    """Corners in template order, in source pixels. Numbers sit just before A."""
    points=np.float32([[a['x']*1135,a['y']*1807] for a in tpl['anchors']])
    M=cv2.getPerspectiveTransform(np.float32(corners),points)
    card=cv2.rotate(cv2.warpPerspective(img,M,(1135,1807)),cv2.ROTATE_90_COUNTERCLOCKWISE)
    for region in tpl['regions']:
        opt=region['options'][0]
        x=round(opt['y']*1807)
        y=round((1-opt['x']-opt['w']/2)*1135)
        yield region['qid'][1:],card[y-16:y+16,x-40:x]

def input_tensor(patch):
    inp=np.zeros((3,48,80),np.float32)
    inp[:,:,:60]=(cv2.resize(patch,(60,48)).transpose(2,0,1)/127.5-1)
    return inp

def dataset():
    tpl=json.loads((ROOT/'data/templates/english_midterm.json').read_text(encoding='utf8'))
    (OCR/'numbers').mkdir(exist_ok=True,parents=True)
    names=START+POOL+VAL+TEST
    labels={}
    for stem in names:
        im=cv2.imdecode(np.fromfile(source(stem,'images'),np.uint8),1)
        gt=np.loadtxt(source(stem,'labels'))[:4]
        assert (gt[:,0]==0).all()
        corners=gt[:,1:3]*[im.shape[1],im.shape[0]]
        lines=[]
        for num,patch in strips(im,corners,tpl):
            file=f'numbers/{stem}_{num}.png'
            cv2.imencode('.png',patch)[1].tofile(OCR/file)
            lines.append(f'{file}\t{num}\n')
        labels[stem]=lines
    splits={k:json.loads((LAB/k/'manifest.json').read_text())['train'] for k in ('K0','F','R','K2')}
    for key,stems in dict(splits,val=VAL,test=TEST).items():
        (OCR/f'{key}.txt').write_text(''.join(l for stem in stems for l in labels[stem]),encoding='utf8')
    return labels,splits

def encode(labels):
    import paddle
    model=paddle.jit.load(str(P))
    model.eval()
    state=model.state_dict()
    W,B=state['param_160'],state['param_159']
    assert list(W.shape)==[192,18710] and list(B.shape)==[18710]
    cols=[0]+[1+yaml_dict.index(str(i)) for i in range(10)]
    w,b=W.numpy()[:,cols].copy(),B.numpy()[cols].copy()
    # The exported graph exposes only softmax. Project hidden features onto
    # the first 192 logits and recover them relative to a zero reference logit.
    # This in-memory probe leaves the stored pretrained parameters intact.
    probe=np.zeros_like(W.numpy())
    probe[:,:192]=np.eye(192,dtype='float32')*.25
    W.set_value(probe)
    B.set_value(np.zeros_like(B.numpy()))
    @paddle.no_grad()
    def extract(batch):
        probs=model(paddle.to_tensor(batch)).numpy()
        return np.log(probs[:,:,:192]/probs[:,:,192:193])*4
    features={}
    for stem,lines in labels.items():
        batch=np.stack([input_tensor(cv2.imdecode(np.fromfile(OCR/l.split('\t')[0],np.uint8),1)) for l in lines])
        ts=perf_counter()
        arr=np.concatenate([extract(batch[i:i+5]) for i in range(0,len(batch),5)])
        features[stem]=[arr,(perf_counter()-ts)*1000]
        print(stem,arr.shape,features[stem][1],flush=True)
    return w,b,features

def run():
    import paddle
    freeze()
    paddle.set_device('cpu')
    paddle.seed(42)
    labels,splits=dataset()
    w,b,features=encode(labels)
    def batch(stems):
        x=np.concatenate([features[s][0] for s in stems])
        words=[l.strip().split('\t')[1] for s in stems for l in labels[s]]
        y=np.array([[int(i)+1 for i in v.ljust(2,'0')] for v in words],'int32')
        return x,words,y,np.array(list(map(len,words)),dtype='int64')
    weights={'base':(w,b)}
    data={}
    for k,parent in [('K0','base'),('F','K0'),('R','K0'),('K2','F')]:
        x,_,y,length=batch(splits[k])
        a=paddle.to_tensor(weights[parent][0].copy(),stop_gradient=False)
        c=paddle.to_tensor(weights[parent][1].copy(),stop_gradient=False)
        opt=paddle.optimizer.Adam(learning_rate=.002,parameters=[a,c])
        rng=np.random.default_rng(42)
        for epoch in range(8):
            for ids in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/64))):
                logits=paddle.to_tensor(x[ids])@a+c
                loss=paddle.nn.functional.ctc_loss(logits.transpose([1,0,2]),paddle.to_tensor(y[ids]),
                    paddle.full([len(ids)],x.shape[1],dtype='int64'),paddle.to_tensor(length[ids]))
                loss.backward()
                opt.step()
                opt.clear_grad()
        weights[k]=(a.numpy(),c.numpy())
        np.savez(OCR/(k+'.npz'),w=a.numpy(),b=c.numpy())
    for k,(a,c) in weights.items():
        x,truth,_,_=batch(TEST)
        ids=(x@a+c).argmax(-1)
        pred=[''.join(str(int(v)-1) for i,v in enumerate(row) if v and (not i or v!=row[i-1])) for row in ids]
        bad=[(i,t,r) for i,(t,r) in enumerate(zip(truth,pred)) if t!=r]
        data[k]=dict(correct=len(pred)-len(bad),total=len(pred),accuracy=1-len(bad)/len(pred),errors=bad)
        print(k,data[k]['accuracy'])
    save(OCR/'results.json',dict(results=data,feature_ms_per_page=[features[s][1] for s in TEST],
        model_bytes=sum(P.with_suffix(ext).stat().st_size for ext in ['.json','.pdiparams']),
        source=digest(P.with_suffix('.pdiparams')),protocol=digest(LAB/'protocol.json')))
if __name__=='__main__':
    yaml_dict=yaml.safe_load(P.with_suffix('.yml').read_text(encoding='utf8'))['PostProcess']['character_dict']
    run()

