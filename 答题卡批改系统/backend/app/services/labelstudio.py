"""Label Studio public REST adapter. Never treats predictions as approved annotations."""
import hashlib
from pathlib import Path
import requests
from .. import config

CLASS_NAMES = ["anchor", "bubble"]
LAYOUT = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="anchor" background="#e53935"/>
    <Label value="bubble" background="#43a047"/>
    <Label value="number" background="#095ebe"/>
  </RectangleLabels>
  <TextArea name="text" toName="image" perRegion="true" whenLabelValue="number" rows="1"/>
</View>"""

def ls_available():
    return bool(config.LABEL_STUDIO_URL and config.LABEL_STUDIO_TOKEN)

def image_hash(img_bytes):
    return hashlib.sha1(img_bytes).hexdigest()

def api(method, path, **kw):
    token=config.LABEL_STUDIO_TOKEN
    if not ls_available():
        raise ValueError("未配置 Label Studio")
    if token.count('.')==2:
        r=requests.post(config.LABEL_STUDIO_URL.rstrip('/')+'/api/token/refresh/',
                        json={'refresh':token}, timeout=10)
        r.raise_for_status()
        auth='Bearer '+r.json()['access']
    else:
        auth='Token '+token
    r=requests.request(method,config.LABEL_STUDIO_URL.rstrip('/')+'/api/'+path,
                       headers={'Authorization':auth},timeout=30,**kw)
    r.raise_for_status()
    return r.json()

def create_project(title):
    return api('POST','projects/',json={'title':title,'label_config':LAYOUT})['id']

def upload_many(paths):
    """Request actual task IDs. Import IDs cannot be substituted for task IDs."""
    paths=list(map(Path,paths))
    data=api('POST',f'projects/{config.LABEL_STUDIO_PROJECT}/import?return_task_ids=true',
             files=[(p.name,(p.name,p.read_bytes(),'image/jpeg')) for p in paths])
    ids=[v['id'] for v in data] if isinstance(data,list) else data.get('task_ids',[])
    if len(ids)!=len(paths):
        raise ValueError('标注服务未返回完整任务编号，请检查导入结果')
    return ids

def rectangles(boxes,w,h):
    results=[]
    for i,box in enumerate(boxes):
        x,y,r,b=box['bbox']
        x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
        if r<=x or b<=y:
            continue
        results.append(dict(id=f'r{i}',type='rectanglelabels',from_name='label',to_name='image',
            original_width=w,original_height=h,image_rotation=0,
            value=dict(x=x*100/w,y=y*100/h,width=(r-x)*100/w,height=(b-y)*100/h,
                       rotation=0,rectanglelabels=[CLASS_NAMES[box['class']]])))
    return results

def predict(task,boxes,wh,model):
    return api('POST','predictions/',json=dict(task=task,model_version=model,
            result=rectangles(boxes,*wh)))['id']

def push_task(img_path,boxes,img_size,model_version,task_id=None,remember=None):
    if not ls_available():
        return None
    if not task_id:
        task_id=upload_many([img_path])[0]
        if remember:
            remember(task_id)
    predict(task_id,boxes,img_size,model_version)
    return task_id

def approved(task,wh):
    """Convert a single completed annotation. Refuse ambiguous revisions and rotated boxes."""
    data=api('GET',f'tasks/{int(task)}/')
    if int(data['project'])!=config.LABEL_STUDIO_PROJECT:
        raise ValueError('任务所属项目不匹配')
    annotations=[a for a in data['annotations'] if not a.get('was_cancelled') and a.get('result')]
    if len(annotations)!=1:
        raise ValueError('请先提交并保留一份有效校正结果')
    ann=annotations[0]
    texts={r['id']:r['value']['text'][0].strip() for r in ann['result']
           if r['type']=='textarea' and r['value'].get('text')}
    lines,numbers=[],[]
    for r in ann['result']:
        if r['type']!='rectanglelabels':
            continue
        v=r['value']
        if r.get('image_rotation',0) or v.get('rotation',0) or [r['original_width'],r['original_height']]!=list(wh):
            raise ValueError('标注旋转或尺寸不匹配')
        x,y,w,h=[float(v[k])/100 for k in ('x','y','width','height')]
        if not (0<=x<x+w<=1.000001 and 0<=y<y+h<=1.000001):
            raise ValueError('标注越界')
        name,=v['rectanglelabels']
        if name=='number':
            text=texts.get(r['id'],'')
            if not (text.isascii() and text.isdigit()):
                raise ValueError('印刷题号缺少有效转写')
            numbers.append(dict(box=[x,y,w,h],text=text))
        else:
            lines.append(f'{CLASS_NAMES.index(name)} {x+w/2:.8f} {y+h/2:.8f} {w:.8f} {h:.8f}')
    if not lines:
        raise ValueError('没有检测标签')
    return dict(annotation_id=ann['id'],yolo=lines,numbers=numbers,
                origin='geometry_demo' if ann.get('result') and ann.get('result')[0]['id'].startswith('auto_') else 'studio')

