"""Compare the frozen English predictions to one adjudicated record per physical question."""
from collections import Counter
from statistics import mean
from tools.independent_report import BASE, read, write_csv
from tools.independent_score import compare
import csv,hashlib,json

def evaluate():
    src=BASE.parent/'N001_N008_人工核验.csv'
    raw=BASE/'first.json'
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=read(BASE/'统计.json')['first_sha256']:
        raise ValueError('首轮机判摘要不匹配')
    with src.open(encoding='utf-8-sig',newline='') as f:
        truth={(v['实体卡编号'],v['题号']):v for v in csv.DictReader(f)}
    if len(truth)!=480:
        raise ValueError('请先核验全部题位。部分核验请运行 tools.independent_score')
    compare(src)  # also checks duplicate IDs, allowed options and assigned marks
    detail=[]
    for name,rec in read(raw).items():
        card=name.split('_')[0]
        for q in rec['result']['per_question']:
            v=truth[card,q['qid']]
            sel=''.join(q['selected']) or '空'
            pending=q['status']=='ambiguous'
            # Strict equality of recorded marks, including multiple/empty selections.
            detail.append(dict(照片=name,编号=card,题号=q['qid'],类型=v['异常类型'],核验作答=v['实际作答'],
                机读作答=sel,作答一致=int(set(sel)==set(v['实际作答'])),待核=int(pending),
                人工分=int(float(v['应得分'])),暂计分=int(q['got']),分差=int(q['got']-float(v['应得分'])),
                备注=v['复议结果']))
    assert len(detail)==1440
    write_csv('逐题人工对照.csv',detail)
    write_csv('判分偏差.csv',[v for v in detail if v['分差']])
    groups=[]
    for kind in ['正常','浅涂','出框','多涂','漏涂','擦不净','总体']:
        g=[v for v in detail if kind=='总体' or v['类型']==kind]
        groups.append(dict(类型=kind,题位=len(g)//3,题次=len(g),作答一致=sum(v['作答一致'] for v in g),
            得分一致=sum(v['分差']==0 for v in g),待核=sum(v['待核'] for v in g),
            多给分题次=sum(v['分差']>0 for v in g),少给分题次=sum(v['分差']<0 for v in g)))
    write_csv('分类核验统计.csv',groups)
    cards=[]
    for card in sorted({v['编号'] for v in detail}):
        g=[v for v in detail if v['编号']==card]
        assert len(g)==180
        ref=sum(v['人工分'] for v in g)//3
        totals=[sum(v['暂计分'] for v in g if v['照片']==f'{card}_{j:02}.jpg') for j in range(1,4)]
        cards.append(dict(编号=card,人工分=ref,三拍=totals,总分误差=[s-ref for s in totals],
            存疑题次=sum(v['待核'] for v in g),判分不一致题次=sum(v['分差']!=0 for v in g)))
    diff=[x for v in cards for x in v['总分误差']]
    wrong=[v for v in detail if v['分差']]
    assert sum(diff)==sum(v['分差'] for v in wrong)
    summary=dict(分组=groups,成绩=cards,平均绝对误差=mean(map(abs,diff)),总分完全一致=diff.count(0),
        判分偏差题号=dict(Counter(v['题号'] for v in wrong).most_common()),
        存疑中判分不一致=sum(v['待核'] for v in wrong),
        判分不一致题位=len(set((v['编号'],v['题号']) for v in wrong)),
        真值摘要=hashlib.sha256(src.read_bytes()).hexdigest())
    (BASE/'人工核验汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(groups)
    print({k:v for k,v in summary.items() if k not in ('分组','成绩')})

if __name__=='__main__':
    evaluate()
