"""Wild-OMR dataset contract. Run from backend. Never extract or execute archive code."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[1]/'待补充数据'/'Wild-OMR'
ZIP=BASE/'wild-omr-release.zip'
OUT=BASE/'实验结果'
PREFIX='wild-omr-release/'
DEV={'WOMR-%04d'%i for i in [1,2,3,4,5,7]}  # four clean, one faint and one erase
CONDITIONS=dict(duz='平放',losuk='弱光',parlama='反光',egik='倾斜30°',elde='手持',scan='扫描')
GROUPS={'clean':'普通题','erase':'擦改题','faint':'浅涂题'}

def read(z,path):
    return z.read(PREFIX+path).decode('utf-8-sig').replace('\r','')

def records(z,path='metadata.csv'):
    return list(csv.DictReader(io.StringIO(read(z,path))))

def split(row):
    return 'dev' if row['sheet_id'] in DEV else 'test'

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')

def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def frame(z,row):
    data=z.read(PREFIX+'images/'+row['filename'])
    if hashlib.sha256(data).hexdigest()!=row['sha256']:
        raise ValueError('Hash mismatch '+row['filename'])
    return data

def manifest(z):
    rows=records(z)
    keys=json.loads(read(z,'protocol/answer_keys.json'))
    ns=[PREFIX+'images/'+r['filename'] for r in rows]
    if len(ns)!=len(set(ns)) or sorted(ns)!=sorted(p for p in z.namelist() if p.endswith('.jpg')):
        raise ValueError('Unexpected image set')
    if set(r['sheet_id'] for r in rows)!=set(keys) or not DEV.issubset(keys):
        raise ValueError('Unexpected sheet IDs')
    for v in keys.values():
        if len(v['gt'])!=40 or not set(v['gt'])<=set('ABCDE'):
            raise ValueError('Invalid answer key')
    if set(r['condition'] for r in rows)!=set(CONDITIONS):
        raise ValueError('Unexpected condition')
    meta={k:hashlib.sha256(z.read(PREFIX+k)).hexdigest() for k in
          ['metadata.csv','protocol/answer_keys.json','protocol/template_geometry.json']}
    return dict(images=len(ns),sheets=len(keys),development=sorted(DEV),test=sorted(set(keys)-DEV),hashes=meta)

def verify(z):
    expected=json.loads((OUT/'split.json').read_text(encoding='utf8'))
    if manifest(z)!=expected:
        raise ValueError('Data or split changed. Do not reuse this evaluation.')

def audit():
    with ZipFile(ZIP) as z:
        spec=manifest(z)
        if (OUT/'split.json').exists():
            verify(z)
        else:
            dump(OUT/'split.json',spec)
        meta=records(z)
        keys=json.loads(read(z,'protocol/answer_keys.json'))
        for row in meta:
            frame(z,row)
            row.update(split=split(row),scenario=keys[row['sheet_id']]['scenario'])
        table(OUT/'样本清单.csv',meta)
        print(len(meta),'image hashes OK')
if __name__=='__main__':
    audit()
