"""Validate exported human labels. Refuse conflicting inputs and separate partial results."""
from tools.independent_report import BASE,run,write_csv
import csv,statistics,sys

def compare(path):
    qs={(t['card'],t['q']):t for t in run()}
    checked={}
    with open(path,encoding='utf-8-sig',newline='') as f:
        for line,v in enumerate(csv.DictReader(f),2):
            key=(v['实体卡编号'],v['题号'])
            if key not in qs or key in checked or not v['核验人'].strip():
                raise ValueError(f'第{line}行的卡号、题号或核验人有误，或存在重复记录')
            t=qs[key]
            s=v['实际作答'].strip()
            kind=v['异常类型']
            if kind not in ['正常','出框','浅涂','漏涂','多涂','擦不净']:
                raise ValueError(f'第{line}行的笔迹类型不合法')
            if s not in ['空','擦不净'] and (not s or len(set(s))!=len(s) or not set(s)<=set(t['labels'])):
                raise ValueError(f'第{line}行请核对选项')
            if kind!='擦不净' and (s=='擦不净' or (kind=='漏涂')!=(s=='空') or (kind=='多涂')!=(len(s)>1)):
                raise ValueError(f'第{line}行请核对选项与笔迹类型')
            pts=t['score'] if kind in ('正常','出框','浅涂') and s==t['key'] else 0
            if pts!=float(v['应得分']):
                raise ValueError(f'第{line}行分值不符合判分规则')
            checked[key]=pts
    if not checked:raise ValueError('尚无真人提交')
    rows=[]
    for c in sorted(set(k[0] for k in checked)):
        ks=[k for k in checked if k[0]==c]
        ref=sum(checked[k] for k in ks)
        for i in range(3):
            scores=[qs[k]['points'][i] for k in ks]
            rows.append(dict(编号=c,拍次=i+1,已核题数=len(ks),核验范围='全卷' if len(ks)==60 else '部分题',
                范围内人工分=ref,范围内暂计分=sum(scores),绝对分差=abs(sum(scores)-ref),
                得分不同题数=sum(p!=checked[k] for k,p in zip(ks,scores))))
    write_csv('人工对照结果.csv',rows)
    print(f'已核 {len(checked)} / 480 题位。仅比较已核题目。')
    if len(checked)==480:
        print('8组24张照片暂计分的平均绝对误差',round(statistics.mean(x['绝对分差'] for x in rows),3))
    else:
        print('核验未完成，暂不报告整卷平均绝对误差。')

if __name__=='__main__':
    compare(sys.argv[1] if len(sys.argv)>1 else BASE.parent/'N001_N008_人工核验.csv')
