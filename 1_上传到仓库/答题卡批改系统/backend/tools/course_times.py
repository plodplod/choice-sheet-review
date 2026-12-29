"""Read real Label Studio annotations and lead_time. Never impute unsubmitted trials."""
from tools.course_loop import setup
from tools.course_train import LAB,save,source
import numpy as np
import sys,statistics
from tools.course_eval import match
from app import config
import json
from tools import choice_geometry as cg

def collect(private):
    home=LAB/'local'
    ls=setup(private,home)
    trials=json.loads((home/'trial.json').read_text(encoding='utf8'))
    rows=[]
    for item in trials:
        config.LABEL_STUDIO_PROJECT=item['project']
        task=ls.api('GET',f"tasks/{item['task']}/")
        annotations=[a for a in task['annotations'] if not a.get('was_cancelled') and a.get('result')]
        if len(annotations)!=1 or not annotations[0].get('lead_time'):
            continue
        stem=item['stem']
        ref=np.loadtxt(source(stem,'labels'))
        img=cg.imread_unicode(str(source(stem,'images')))
        data=ls.approved(item['task'],img.shape[1::-1])
        if data['origin']=='geometry_demo':
            raise ValueError('非人工样本')
        obs=np.array([list(map(float,line.split())) for line in data['yolo']])
        for boxes in (obs,ref):
            boxes[:,1:3]-=boxes[:,3:5]/2
            boxes[:,3:5]+=boxes[:,1:3]
        hits=0
        for c in (0,1):
            rows_c=match(ref[ref[:,0]==c,1:],[{'score':1,'bbox':v[1:]} for v in obs if v[0]==c],.5)
            hits+=sum(val for _,val in rows_c)
        rows.append(dict(**item,seconds=annotations[0]['lead_time'],reference=len(ref),miss=len(ref)-hits,extra=len(obs)-hits))
    out=dict(completed=len(rows),assigned=len(trials),rows=rows,summary={})
    for mode in ('manual','assisted'):
        group=[r for r in rows if r['mode']==mode]
        if group:
            out['summary'][mode]=dict(n=len(group),median_seconds=statistics.median(i['seconds'] for i in group),
                miss_rate=sum(i['miss'] for i in group)/sum(i['reference'] for i in group))
    save(home/'timing.json',out)
    print(out['completed'], '/',out['assigned'],out['summary'])

if __name__=='__main__':
    collect(sys.argv[1])
