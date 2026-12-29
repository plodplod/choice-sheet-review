"""Read-only N001–N008 benchmark. Run in backend using python -B -m tools.independent_eval."""
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,json,os
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app import config,main
from app.services import sheet
from tools import choice_geometry as cg

ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT.parents[1]/'待补充数据/新拍独立卡'
SRC=HOME/'N001_N008.zip'
OUT=HOME/'首轮评估'
VERSION='yolov8n-sheet-v5'
def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')

def evaluate():
    names=[f'N{i:03}_{j:02}.jpg' for i in range(1,9) for j in range(1,4)]
    files=['app/main.py','app/config.py','tools/choice_geometry.py',
           'data/templates/english_midterm.json','data/templates/english_midterm_ref.jpg',
           f'models/{VERSION}.onnx','tools/independent_eval.py']
    files+=['app/services/'+x+'.py' for x in 'sheet review detector capture wild_omr grader store'.split()]
    with ZipFile(SRC) as z:
        assert sorted(z.namelist())==names
        hashes={k:sha(z.read(k)) for k in names}
        assert len(set(hashes.values()))==24
        lock=dict(version=VERSION,photos=hashes,source={s:sha((ROOT/s).read_bytes()) for s in files})
        OUT.mkdir(exist_ok=True)
        p=OUT/'lock.json'
        if p.exists():
            if lock!=json.loads(p.read_text(encoding='utf8')):
                raise RuntimeError('输入或代码与首轮锁定清单不一致，请另建实验目录')
        else:
            save(p,lock)
        target=OUT/('replay' if (OUT/'first.json').exists() else 'first')
        (target/'选区').mkdir(exist_ok=True,parents=True)
        records={}
        with TemporaryDirectory() as tmp, patch.object(main,'UPLOAD_DIR',tmp),patch.object(config,'RECORD_DIR',tmp):
            client=TestClient(main.app)
            for k in names:
                response=client.post('/api/grade',files={'image':('photo.jpg',z.read(k),'image/jpeg')},
                                     data=dict(template_id='auto',model_version=VERSION))
                res=response.json()
                if response.status_code!=200:
                    records[k]={'error':res['detail']}
                    print(k,res['detail'],flush=True)
                    continue
                records[k]={s:res[s] for s in ('template_id','model_version','quality','latency_ms','timing_ms','pre_source','result')}
                print(k,res['template_id'],res['latency_ms'],flush=True)
                if res['template_id']!='english_midterm':
                    continue
                img=cv2.imdecode(np.fromfile(res['corrected_path'],np.uint8),0)
                w,h=cg.CANVAS_W,cg.CANVAS_H
                m=sheet._anchor_transform(res['layout_snapshot'],w,h,res['corners'])
                flat=cv2.warpPerspective(img,m,(w,h),flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,borderValue=255)
                flat=cv2.rotate(flat,cv2.ROTATE_90_COUNTERCLOCKWISE)
                cv2.imencode('.jpg',flat,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tofile(target/'选区'/k)
        save(target.with_suffix('.json'),records)
if __name__=='__main__':
    evaluate()
