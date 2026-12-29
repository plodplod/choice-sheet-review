"""Offline API tests, isolated from grade records and Label Studio."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
import cv2
import numpy as np

from app import config, main
from app.services import capture, store, grader

ROOT=Path(__file__).resolve().parents[1]
SAMPLES=ROOT/'course/dual_samples'

class Dual(TestCase):
    def setUp(self):
        self.client=TestClient(main.app)
        tpl=store.load_template(capture.ENGLISH)
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for k in ['TEMPLATE_DIR','RECORD_DIR','FEEDBACK_DIR','UPLOAD_DIR']:
            d=Path(self.temp.name)/k
            d.mkdir()
            p=patch.object(main if k=='UPLOAD_DIR' else config,k,str(d))
            p.start()
            self.addCleanup(p.stop)
        store.save_template(tpl)
        ref="english_midterm_ref.jpg"
        (Path(config.TEMPLATE_DIR)/ref).write_bytes((ROOT/"data/templates"/ref).read_bytes())

    def upload(self,name,template_id='auto'):
        raw=name if isinstance(name,bytes) else (SAMPLES/(name+'.jpg')).read_bytes()
        return self.client.post('/api/grade',files={'image':('unknown.jpg',raw,'image/jpeg')},
                                data=dict(template_id=template_id,compact='true'))

    def test_read_review_and_grade(self):
        item=self.upload('flat').json()
        self.assertEqual(item['template_id'],'wild_omr')
        self.assertIsNone(item['result']['total'])
        self.assertNotIn('image_path',item)
        url='/api/records/'+item['id']
        for suffix in ['/questions/q1/image','/annotated','/boxes']:
            response=self.client.get(url+suffix)
            self.assertEqual(response.status_code,200)
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(response.content,np.uint8),0))
        self.assertEqual(self.client.post(url+'/override',json={'q1':1}).status_code,422)
        q=self.client.post(url+'/questions/q1/review',json=dict(kind='choices',selected=['B'])).json()
        self.assertIsNone(q['result']['per_question'][0]['got'])
        self.assertEqual(self.client.get('/api/stats/questions').json(),[])
        self.assertNotIn(item['id'],self.client.get('/api/records/export.csv').text)
        with patch.object(main.labelstudio,'push_task') as push:
            self.assertTrue(self.client.post('/api/feedback',data={'rid':item['id']}).json()['queued'])
            push.assert_not_called()
        tpl=self.client.get('/api/templates/wild_omr').json()
        self.assertEqual(self.client.post('/api/templates',json=tpl).status_code,422)
        for r in tpl['regions']:
            r['answer']=['A']
        self.assertEqual(self.client.post('/api/templates',json=tpl).status_code,200)
        result=self.upload('flat','wild_omr').json()['result']
        self.assertEqual(result['total'],sum(q['selected']==['A'] and q['status']!='ambiguous' for q in result['per_question']))
        self.assertFalse(result['read_only'])
        self.assertIsNone(self.client.get(url).json()['result']['total'])
        self.assertEqual(len(self.client.get('/api/stats/questions').json()),1)

    def test_quality(self):
        for name in ['retake',cv2.imencode('.jpg',np.zeros((600,500),np.uint8))[1].tobytes()]:
            res=self.upload(name)
            self.assertEqual(res.status_code,422)
            self.assertIn('请重拍',res.json()['detail'])
        self.assertFalse(store.list_records())
        self.assertEqual(self.upload('dim').json()['template_id'],capture.WILD)
        glare=self.upload('glare').json()
        self.assertEqual(glare['quality']['level'],'review')
        self.assertTrue(glare['result']['review']['pending'])
        self.assertEqual(self.upload(b'bad').status_code,400)

    def test_english(self):
        img=(ROOT/'dataset_choice_v1/images/train/real_004.jpg').read_bytes()
        self.assertEqual(self.upload(img,'wild_omr').status_code,422)
        result=self.upload(img).json()
        self.assertEqual(result['template_id'],capture.ENGLISH)
        self.assertEqual(len(result['result']['per_question']),60)
        self.assertIn('level',result['quality'])

    def test_missing_multi(self):
        self.assertEqual(grader.grade({'q':{'selected':['A']}},{'regions':[dict(
            qid='q',answer=['A','B'],multi=True,score=4)]})['total'],0)
