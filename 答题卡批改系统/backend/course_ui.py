"""Optional local open-source presentation client for the FastAPI service."""
import streamlit as st
import requests
from pathlib import Path

API='http://127.0.0.1:8100/api/'
st.set_page_config(page_title='选择题批改与复核',layout='wide')

def call(method,endpoint,**kwargs):
    try:
        r=requests.request(method,API+endpoint,timeout=50,**kwargs)
        if not r.ok:
            st.error(r.json().get('detail','接口未返回结果'))
            st.stop()
        return r.json()
    except requests.RequestException:
        st.error('请先启动 8100 端口的课程后端。')
        st.stop()

st.title('选择题批改与复核')
health=call('GET','health')
stats=call('GET','feedback/stats')
with st.sidebar:
    st.header('版本与标注')
    st.write('当前模型',health['default'])
    version=st.selectbox('选择上线版本',[v['version'] for v in health['models'] if v.get('classes')==['anchor','bubble']])
    if st.button('校验并切换',disabled=version==health['default']):
        st.session_state.previous=call('POST',f'models/{version}/activate')['previous']
        st.rerun()
    if st.session_state.get('previous') and st.button('回滚到 '+st.session_state.previous):
        call('POST',f'models/{st.session_state.previous}/activate')
        del st.session_state.previous
        st.rerun()
    st.metric('待处理',stats.get('queued',0)+stats.get('imported',0))
    st.caption('已标注 '+str(stats.get('annotated',0))+'　已入数据集 '+str(stats.get('used_in_ds',0)))
    if st.button('刷新统计'):
        st.rerun()
    st.caption('仅使用已脱敏的选择题照片。标注平台单独运行。')
left,right=st.columns([3,2],gap='large')
with left:
    sample=st.selectbox('演示照片',['英语 004','flat','dim','glare','retake'])
    file=st.file_uploader('上传选择题区域照片',type=['jpg','jpeg','png'])
    if st.button('开始批改' if file else '自动识别样例',type='primary'):
        data=file.getvalue() if file else (Path('dataset_choice_v1/images/train/real_004.jpg') if sample=='英语 004' else Path('course/dual_samples')/(sample+'.jpg')).read_bytes()
        st.session_state.rec=call('POST','grade',files={'image':('card.jpg',data,'image/jpeg')},data={'template_id':'auto','compact':'true'})
        for key in ['feedback','confirmed','exported']:
            st.session_state.pop(key,None)
    if 'rec' not in st.session_state:
        st.info('选择一张试卷，或直接运行样例。')
        st.stop()
    rec=st.session_state.rec
    rid=rec['id']
    view=st.radio('查看图层',['批改结果','模型检测框' if rec.get('pre_source','').startswith('model') else '模板回退框'],horizontal=True)
    url=API+'records/'+rid+('/annotated' if view=='批改结果' else '/boxes')
    st.image(url,width='stretch')
    st.caption('批改层显示判分状态，检测层显示标注候选区域。')
with right:
    result=rec['result']
    if result.get('read_only'):
        st.info('Wild-OMR · 只读作答，未配置参考答案')
        st.write('　'.join(q['qid']+' '+(''.join(q['selected']) or '空') for q in result['per_question']))
    else:
        st.metric('暂计得分',str(result['total'])+' / '+str(sum(q['score'] for q in result['per_question'])))
    for reason in rec.get('quality',{}).get('reasons',[]):
        st.warning(reason)
    st.caption(f"{rec['model_version']}　后端 {rec['latency_ms']} ms")
    pending=[q['qid'] for q in rec['result']['per_question'] if q['status']=='ambiguous']
    if pending:
        st.warning('请在小程序逐题核对 '+'、'.join(pending))
    if st.button('确认结果正确',disabled=bool(pending or st.session_state.get('feedback'))):
        st.session_state.confirmed=call('POST',f'records/{rid}/confirm')['confirmed']
    if st.session_state.get('confirmed'):
        st.success('已确认')
    kind=st.selectbox('错误类型',['定位错误','漏题','涂卡识别错误','批改错误'],key='type'+rid)
    note=st.text_input('更正说明（可选）',key='note'+rid)
    if st.button('上报至本地队列' if rec['template_id']=='wild_omr' else '上报并送标注',disabled=bool(st.session_state.get('confirmed'))):
        st.session_state.feedback=call('POST','feedback',data=dict(rid=rid,reason='manual',note=kind+'|'+note))
        st.rerun()
    if fb:=st.session_state.get('feedback'):
        key=fb['image_hash']
        st.write('任务',fb.get('labelstudio_task') or fb.get('task_id') or '本地队列',fb['status'])
        if rec['template_id']!='wild_omr' and st.button('同步标注或重试导入'):
            st.session_state.feedback=call('POST','feedback/'+key+'/sync')
            st.rerun()
        if fb['status']=='annotated':
            name=st.text_input('新数据版本','review_'+key[:10])
            if st.button('导出校正样本'):
                st.session_state.exported=call('POST','datasets/export',json={'name':name,'sources':{'feedback':[key]}})['counts']
                fb['status']='used_in_ds'
                st.rerun()
        if st.session_state.get('exported'):
            st.success('已生成增量包')
            st.json(st.session_state.exported)
