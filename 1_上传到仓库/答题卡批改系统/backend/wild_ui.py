"""Run from backend with python -m streamlit run wild_ui.py --server.address 127.0.0.1."""
import json
import csv
import streamlit as st
from app.services import wild_omr as reader
from tools.wild_data import ZIP, OUT, ZipFile, read, records, frame, CONDITIONS

st.set_page_config(page_title='Wild-OMR 选择题实验',layout='wide')
st.title('四角方块答题卡 · 识别实验')
st.caption('适用 Wild-OMR 40 题五选一版式。仅识别填涂，未连接学校计分服务。')
@st.cache_data
def available():
    with ZipFile(ZIP) as z:
        rows=records(z)
    with (OUT/'逐图识别.csv').open(encoding='utf-8-sig') as f:
        results={r['filename']:r for r in csv.DictReader(f)}
    return {r['filename']:{**r,**results[r['filename']]} for r in rows}

with st.sidebar:
    source=st.radio('图片来源',['公开样例','本机照片'])
    if source=='公开样例':
        entries=available()
        view=st.selectbox('选择分组',['开发样本','留出组 · 自动错题','留出组 · 重拍','留出组 · 全部'])
        def applies(p):
            if view=='开发样本':
                return p['split']=='dev'
            if p['split']!='test':
                return False
            if view.endswith('自动错题'):
                return int(p['auto'])>int(p['auto_hit'])
            if view.endswith('重拍'):
                return not int(p['readable'])
            return True
        current=[p for p in entries.values() if applies(p)]
        keys=[k for k in CONDITIONS if any(p['condition']==k for p in current)]
        condition=st.selectbox('拍摄条件',keys,format_func=CONDITIONS.get)
        name=st.selectbox('照片',[p['filename'] for p in current if p['condition']==condition])
        row=entries[name]
        st.caption('实体卡 '+row['sheet_id']+'　设备 '+row['device'])
        with ZipFile(ZIP) as z:
            raw=frame(z,row)
    else:
        file=st.file_uploader('上传同版式图片',type=['jpg','jpeg','png'])
        if not file:
            st.info('请上传完整单页，四个方块需清晰可见。')
            st.stop()
        raw=file.getvalue()
    st.caption('本页面在本机处理图片，不写入线上反馈队列。')
    st.markdown('Kutlu, Agca, Emiroglu & Akgul · [Wild-OMR](https://zenodo.org/records/21710005) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)')

try:
    gray=reader.decode(raw)
    result=reader.read(gray)
except (ValueError,reader.cv2.error):
    st.error('图像无法解码，请换一张照片。')
    st.stop()
left,right=st.columns([5,6])
with left:
    st.image(raw,width='stretch',caption='输入照片')
with right:
    if result is None:
        st.warning('定位不可靠，请铺平纸张，补光并避开反光，确保四角入镜后重拍。')
        st.stop()
    # Reference data is used after the reader produces its candidate values.
    truth=None
    if source=='公开样例':
        with ZipFile(ZIP) as z:
            truth=json.loads(read(z,'protocol/answer_keys.json'))[row['sheet_id']]['gt']
    pending=int(result['review'].sum())
    if pending:
        st.warning(f'有 {pending} 题需要核对。若纸张弯曲或多行错位，请先检查整张照片。')
    data=[]
    for i in range(40):
        selected='ABCDE'[result['choice'][i]]
        item={'题号':i+1,'固定坐标':'ABCDE'[result['fixed'][i]],'校正候选':selected,
              '建议':'复核' if result['review'][i] else '自动'}
        if truth is not None:
            item['真值']=truth[i]
            item['比对']='一致' if selected==truth[i] else '有差异'
        data.append(item)
    if truth is not None:
        a,b,c=st.columns(3)
        a.metric('固定坐标命中',str(sum(i['固定坐标']==i['真值'] for i in data))+'/40')
        b.metric('校正后命中',str(sum(i['比对']=='一致' for i in data))+'/40')
        c.metric('待复核',pending)
    if st.checkbox('只看待复核或有差异的题'):
        data=[i for i in data if i['建议']=='复核' or i.get('比对')=='有差异']
    if data:
        st.dataframe(data,hide_index=True,width='stretch',height=476)
    else:
        st.info('没有符合条件的题目。')
    st.caption('每题取笔迹最强的一个候选，空白、多涂和擦改均需核对。本数据集的真值为志愿者抄写目标，并非考试标准答案。')
