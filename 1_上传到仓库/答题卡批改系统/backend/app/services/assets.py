"""Create immutable dataset versions. Only corrected annotations enter training."""
import cv2
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import numpy as np
from .. import config
from . import store, labelstudio

def folder(name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',name):
        raise ValueError('无效数据版本')
    return Path(config.DATA_DIR)/'datasets'/name

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def export_dataset(name,sources,feedback_hashes=None):
    dst=folder(name)
    if dst.exists():
        raise ValueError('已有版本不能覆盖')
    dst.parent.mkdir(parents=True,exist_ok=True)
    entries,ocr,used=[],[],[]
    seen=set()
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        base=Path(temp)/'dataset'
        for kind in ('images','labels'):
            for split in ('train','val'):
                (base/kind/split).mkdir(parents=True)
        def add(img,labels,stem,split,source,**extra):
            sig=sha(img)
            if sig in seen or not labels.strip():
                raise ValueError('图片重复或缺少标签')
            seen.add(sig)
            image=base/'images'/split/(stem+img.suffix)
            label=base/'labels'/split/(stem+'.txt')
            if image.exists() or label.exists():
                raise ValueError('数据文件名冲突')
            shutil.copyfile(img,image)
            label.write_text(labels.strip()+'\n',encoding='utf8')
            entries.append(dict(file=image.relative_to(base).as_posix(),label=label.relative_to(base).as_posix(),
                                split=split,source=source,sha256=sig,label_sha256=sha(label),**extra))
        for key,val in sources.items():
            if key.startswith('synthetic:'):
                src=Path(key.partition(':')[2]).resolve()
                if not src.is_relative_to(Path(config.BASE_DIR).resolve()):
                    raise ValueError('合成数据源须在项目内')
                pairs=sorted(p for p in (src/'images').rglob('*') if p.suffix.lower() in ('.jpg','.png'))
                for i,p in enumerate(pairs):
                    sub=p.relative_to(src/'images')
                    if len(sub.parts)>1 and sub.parts[0] not in ('train','val'):
                        continue
                    split=sub.parts[0] if len(sub.parts)>1 else ('train' if i<len(pairs)*.7 else 'val')
                    add(p,(src/'labels'/sub.with_suffix('.txt')).read_text(encoding='utf8'),p.stem,split,'synthetic')
            elif key=='feedback':
                pick=feedback_hashes or (val if isinstance(val,list) else None)
                for fb in store.list_feedback():
                    h=fb['image_hash']
                    if fb.get('status')!='annotated' or not fb.get('annotation') or (pick and h not in pick):
                        continue
                    ann=fb['annotation']
                    rec=store.load_record(fb['record_id'])
                    p=Path(rec['corrected_path'])
                    if labelstudio.image_hash(p.read_bytes())!=h:
                        raise ValueError('校正图已变化，需重新审核')
                    stem='fb_'+h[:16]
                    add(p,'\n'.join(ann['yolo']),stem,'train','feedback',feedback=h,
                        task=fb['task_id'],annotation=ann['annotation_id'],origin=ann['origin'])
                    img=cv2.imdecode(np.fromfile(p,np.uint8),1)
                    height,width=img.shape[:2]
                    for i,num in enumerate(ann['numbers']):
                        x,y,w,b=num['box']
                        crop=img[round(y*height):round((y+b)*height),round(x*width):round((x+w)*width)]
                        if not crop.size:
                            raise ValueError('空白题号框')
                        patch=cv2.rotate(crop,cv2.ROTATE_90_COUNTERCLOCKWISE)
                        target=base/'numbers'/f'{stem}_{i}.png'
                        target.parent.mkdir(exist_ok=True)
                        cv2.imencode('.png',patch)[1].tofile(target)
                        ocr.append(f"{target.relative_to(base).as_posix()}\t{num['text']}\n")
                    used.append(h)
                if not used or (pick and set(used)!=set(pick)):
                    raise ValueError('请先同步选定任务的人工修正标签')
            else:
                raise ValueError('未知来源')
        if not entries:
            raise ValueError('数据集为空')
        (base/'ocr_train.txt').write_text(''.join(ocr),encoding='utf8')
        (base/'data.yaml').write_text(f'path: {dst.as_posix()}\ntrain: images/train\nval: images/val\nnames: [anchor, bubble]\n',encoding='utf8')
        from collections import Counter
        counts=dict(Counter(e['split'] for e in entries))
        counts.update(total_images=len(entries),ocr=len(ocr))
        manifest=dict(dataset_version=name,created_at=time.time(),files=entries,counts=counts,
                      source_composition=dict(Counter(e['source'] for e in entries)),
                      code_version=sha(Path(__file__)),ocr_sha256=sha(base/'ocr_train.txt'),
                      ocr_files={p.name:sha(p) for p in (base/'numbers').glob('*.png')},
                      test_locked=False,usage='训练增量包须搭配独立验证集，裁片须人工检查隐私')
        dump(base/'manifest.json',manifest)
        base.rename(dst)
    dump(Path(config.SNAPSHOT_DIR)/('snapshot_'+name+'.json'),manifest)
    for h in used:
        store.update_feedback_status(h,'used_in_ds',dataset_version=name)
    return manifest

def verify_testset(ds_dir,test_files):
    base=Path(ds_dir)
    file=base/'test_lock.json'
    if not file.is_file():
        return {'locked':False}
    hashes=json.loads(file.read_text(encoding='utf8'))
    actual={p.relative_to(base).as_posix():sha(p) for k in ('images','labels') for p in (base/k/'test').glob('*') if p.is_file()}
    diffs=sorted(p for p in set(hashes)|set(actual)|set(test_files) if actual.get(p)!=hashes.get(p) or p not in test_files)
    return dict(locked=True,intact=not diffs and bool(hashes),modified=diffs)

def lock_test_split(name,ratio=.15):
    """Only freeze an explicitly separate holdout. Never repurpose previously trained samples."""
    base=folder(name)
    if not (base/'test_lock.json').exists():
        files={p.relative_to(base).as_posix():sha(p) for k in ('images','labels') for p in (base/k/'test').glob('*') if p.is_file()}
        ids=lambda k:{Path(n).stem for n in files if n.startswith(k+'/')}
        if not ids('images') or ids('images')!=ids('labels'):
            raise ValueError('仅可锁定独立的 images/test 和 labels/test 图片标签对')
        training={sha(p) for split in ('train','val') for p in (base/'images'/split).glob('*') if p.is_file()}
        if training.intersection(files.values()):
            raise ValueError('测试图片与开发集重复')
        manifest=json.loads((base/'manifest.json').read_text(encoding='utf8'))
        manifest.update(test_locked=True,locked_test_files=list(files))
        dump(base/'test_lock.json',files)
        dump(base/'manifest.json',manifest)
        dump(Path(config.SNAPSHOT_DIR)/('snapshot_'+name+'.json'),manifest)
    files=json.loads((base/'manifest.json').read_text(encoding='utf8'))['locked_test_files']
    return dict(locked=len(files)//2,verify=verify_testset(base,files))
