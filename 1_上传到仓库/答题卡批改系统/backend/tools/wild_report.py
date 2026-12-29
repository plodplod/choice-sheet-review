"""Generate an offline, self-contained results viewer. No image data is embedded."""
import csv
import json
from collections import defaultdict
from tools.wild_data import OUT, CONDITIONS, GROUPS, Path, table

def load(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def create():
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
    pages={r['filename']:r for r in load('逐图识别.csv') if r['split']=='test'}
    groups=defaultdict(list)
    for q in load('逐题识别.csv'):
        if q['filename'] in pages:
            groups[q['filename']].append([q['gt'],q['fixed'],q['candidate'],q['status'],q['kind']])
    flat={(p['card'],p['device']):p for p in pages.values() if p['condition']=='duz'}
    paired=[]
    for p in pages.values():
        if p['condition'] in ['scan','duz']:
            continue
        other=flat[p['card'],p['device']]
        paired.append(dict(photo=p['filename'],condition=CONDITIONS[p['condition']],flat=other['filename'],
                      flat_hit=int(other['hit']),hit=int(p['hit']),change=int(p['hit'])-int(other['hit'])))
    table(OUT/'同卡同设备平放对照.csv',paired)
    data=dict(summary=summary,photos=pages,questions=groups,conditions=CONDITIONS,tags=GROUPS)
    tpl=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    (OUT/'Wild-OMR 实验看板.html').write_text(tpl.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,
        separators=(',',':')).replace('</','<\\/')),encoding='utf8')
if __name__=='__main__':
    create()
