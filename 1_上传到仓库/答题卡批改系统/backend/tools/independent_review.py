"""Local-only assistant review worksheet. AI observations are never human labels."""
from tools.independent_report import BASE, read, run, write_csv
from pathlib import Path
from PIL import Image
from io import BytesIO
import base64,json

# Visual reading of first photos with comparison of difficult marks across repeats.
# A question mark leaves a disputed attribution unresolved.
baseline='BBBBA CBBAB ABACB CBCAB ECFBD ACBCB CBABC BBCDA BACBC AACDB ACADC CBGEA'.replace(' ','')
edits={
    1:{},2:{2:'C',12:'C',32:'B',53:'D'},3:{},
    4:{1:'BC',7:'BC',8:'ABC',14:'BC',16:'BC',38:'AB',51:'AB',65:'AB'},
    5:dict.fromkeys([1,8,11,15,33,35,51,62],'空'),
    6:{4:'BC',20:'AB',26:'EF',34:'BC',57:'AC'},
    7:{},8:{2:'C',11:'AB',12:'BC',18:'空',19:'空',26:'EF',41:'?'}
}
def note(i,n,s):
    if s=='?':return 'B、C 交界，待判归属'
    if s=='空':return '漏涂'
    if i==6 and n in (4,20,26,34,57):return '疑似擦痕或多涂'
    if len(s)>1:return '多处笔迹'
    if i==3 and n in (1,3,5,6,8,10,11,12,14,15,16,17,27,28,32,46,51,53,54):return '浅涂'
    if i==7 and n in (1,5,6,9,11,14,18,31,45,52,59,65):return '疑似出框'
    if i==8 and n in (32,36,38,52,54,65):return '疑似出框'
    return '单选'
def run_review():
    tasks=run()
    template=read(Path('data/templates/english_midterm.json'))['regions']
    assert len(baseline)==60
    results=[]
    cards=[]
    for i in range(1,9):
        group=tasks[(i-1)*60:i*60]
        pages=[Image.open(BASE/f'first/选区/N{i:03}_{j:02}.jpg') for j in range(1,4)]
        for t,region,letter in zip(group,template,baseline):
            assert region['qid']==t['q']
            n=int(t['q'][1:])
            s=edits[i].get(n,letter)
            reason=note(i,n,s)
            got=None if s=='?' else int(t['key']==s)*t['score']
            assert s in ('空','?') or set(s)<=set(t['labels'])
            priority=got is None or any(z!=got for z in t['points']) or t['change']
            t.update(guess=s,reason=reason,guess_pts=got,priority=priority)
            results.append(dict(编号=t['card'],题号=t['q'],首拍=t['selected'][0],二拍=t['selected'][1],三拍=t['selected'][2],
                存疑次数=sum(t['pending']),AI看图初读=s,笔迹提示=reason,参考答案=t['key'],AI估分=got,
                优先核对='是' if priority else '否',人工核验='待核'))
            opts=region['options']
            left=round(opts[0]['y']*1807)-48
            right=round((opts[-1]['y']+opts[-1]['h'])*1807)+20
            y=round((1-opts[0]['x']-opts[0]['w']/2)*1135)
            # Allow room for strokes crossing the printed border.
            t['imgs']=[]
            for page in pages:
                buf=BytesIO()
                page.crop((left,y-29,right,y+29)).save(buf,'JPEG',quality=94)
                t['imgs'].append(base64.b64encode(buf.getvalue()).decode())
        low=sum(t['guess_pts'] or 0 for t in group)
        high=low+sum(t['score'] for t in group if t['guess_pts'] is None)
        cards.append(dict(编号=group[0]['card'],AI估分下界=low,AI估分上界=high,
            优先复核=' '.join(t['q'] for t in group if t['priority']),人工结论='待核'))
        for p in pages:p.close()
    write_csv('AI初读明细.csv',results)
    write_csv('AI估分待确认.csv',cards)
    print(cards)
    html=Path(__file__).with_name('independent_review.html').read_text(encoding='utf8')
    (BASE/'三拍核验.html').write_text(html.replace('/*DATA*/',json.dumps(tasks,ensure_ascii=False)),encoding='utf8')

if __name__=='__main__':
    run_review()
