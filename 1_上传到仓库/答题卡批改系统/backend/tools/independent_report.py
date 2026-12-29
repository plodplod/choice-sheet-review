"""Derive per-card and per-photo stability from the stored first pass, without inference."""
import csv, json, statistics, hashlib
from pathlib import Path
from collections import Counter

BASE=Path(__file__).resolve().parents[3]/'待补充数据/新拍独立卡/首轮评估'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write_csv(name,rows):
    with (BASE/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run():
    rec=read(BASE/'first.json')
    lock=read(BASE/'lock.json')
    assert set(rec)==set(lock['photos']) and len(rec)==24
    # Do not silently exclude a failed page or a changed answer key.
    assert all(v.get('template_id')=='english_midterm' and v['model_version']==lock['version'] for v in rec.values())
    cards,photos,details,review=[],[],[],[]
    key=None
    for i in range(1,9):
        card=f'N{i:03d}'
        pages=[]
        totals=[]
        for j in range(1,4):
            name=f'{card}_{j:02}.jpg'
            v=rec[name]
            res=v['result']
            questions=res['per_question']
            current=[(q['qid'],q['score'],q['answer']) for q in questions]
            if key is None:
                key=current
            assert current==key and len(current)==60 and sum(q['got'] for q in questions)==res['total']
            totals.append(int(res['total']))
            pages.append(questions)
            photos.append(dict(照片=name,暂计分=int(res['total']),待核题数=len(res['review']['pending']),
                待核题号=' '.join(res['review']['pending']),整卷质检=v['quality']['level'],
                预标注来源=v['pre_source'],后端毫秒=v['latency_ms']))
            for q in questions:
                details.append(dict(照片=name,题号=q['qid'],识别选项=''.join(q['selected']) or '未选出',
                    判定=q['status'],判定原因=q['mark_reason'],暂计分=q['got'],参考答案=''.join(q['answer']),分值=q['score']))
        group=[]
        for triplet in zip(*pages):
            q=triplet[0]
            selected=[''.join(a['selected']) or '—' for a in triplet]
            points=[a['got'] for a in triplet]
            pending=[a['status']=='ambiguous' for a in triplet]
            group.append(dict(card=card,q=q['qid'],key=q['answer'][0],score=int(q['score']),labels=q['labels'],
                selected=selected,points=points,pending=pending,diff=len(set(selected))>1,change=len(set(points))>1))
        review.extend(group)
        cards.append(dict(编号=card,首拍=totals[0],二拍=totals[1],三拍=totals[2],极差=max(totals)-min(totals),
            选项不一致题数=sum(x['diff'] for x in group),计分变化题号=' '.join(x['q'] for x in group if x['change']) or '无',
            待核题次=sum(sum(x['pending']) for x in group),涉及待核题数=sum(any(x['pending']) for x in group)))
    write_csv('每卡稳定性.csv',cards)
    write_csv('逐图成绩.csv',photos)
    write_csv('机判明细.csv',details)
    summary=dict(cards=cards,photos=len(photos),stable=sum(c['极差']==0 for c in cards),
        selected_same=sum(not x['diff'] for x in review),points_same=sum(not x['change'] for x in review),
        pending=sum(sum(x['pending']) for x in review),unique_pending=sum(any(x['pending']) for x in review),
        quality_review=sum(v['quality']['level']=='review' for v in rec.values()),
        model_boxes=sum(v['pre_source']=='model_v5' for v in rec.values()),
        pending_by_question=Counter(q['题号'] for q in details if q['判定']=='ambiguous'),
        median_ms=round(statistics.median(x['后端毫秒'] for x in photos),2),
        first_sha256=hashlib.sha256((BASE/'first.json').read_bytes()).hexdigest())
    (BASE/'统计.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print({k:v for k,v in summary.items() if k!='cards'})
    return review

if __name__=='__main__':
    run()
