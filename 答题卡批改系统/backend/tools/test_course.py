"""Regression tests against a temporary directory, no private service or student data."""
import tempfile, unittest, json
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import numpy as np
import cv2
import requests
from app import main,config
from app.services import assets,store,labelstudio as ls

class CourseTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base=Path(d.name)
        for name in ['DATA_DIR','SNAPSHOT_DIR','RECORD_DIR','FEEDBACK_DIR']:
            folder=self.base/name
            folder.mkdir()
            p=patch.object(config,name,str(folder))
            p.start()
            self.addCleanup(p.stop)
        self.path=self.base/'record.jpg'
        self.path.write_bytes(cv2.imencode('.jpg',np.full((80,100,3),100,np.uint8))[1].tobytes())
        self.client=TestClient(main.app)
        self.rec=dict(id='a',result={'per_question':[]},corrected_path=str(self.path),
            model_version='K0',pre_boxes=[{'bbox':[10,20,50,60],'class':1}],corrected_wh=[100,80])
        store.save_record(self.rec)

    def test_conversion_export_and_lock(self):
        with patch.object(ls,'push_task',return_value=21):
            r=self.client.post('/api/feedback',data={'rid':'a'}).json()
        key=r['image_hash']
        boxes=ls.rectangles(self.rec['pre_boxes'],100,80)
        boxes[0]['value']['x']=20
        ann={'project':config.LABEL_STUDIO_PROJECT,'annotations':[{'id':1,'result':boxes}]}
        with patch.object(ls,'api',return_value=ann):
            self.assertEqual(self.client.post('/api/feedback/'+key+'/sync').json()['status'],'annotated')
        response=self.client.post('/api/datasets/export',json={'name':'x','sources':{'feedback':[key]}})
        self.assertEqual(response.status_code,200)
        base=assets.folder('x')
        f=response.json()['files'][0]
        self.assertTrue(np.allclose(np.loadtxt(base/f['label']),[1,.4,.5,.4,.5]))
        self.assertEqual(store.list_feedback()[0]['status'],'used_in_ds')
        with self.assertRaises(ValueError):
            assets.export_dataset('x',{})
        with self.assertRaises(ValueError):
            assets.lock_test_split('x')
        for kind in ['images','labels']:
            (base/kind/'test').mkdir()
        image=base/'images/test/sample.jpg'
        image.write_bytes(self.path.read_bytes())
        label=base/'labels/test/sample.txt'
        label.write_text('0 .2 .2 .1 .1')
        with self.assertRaises(ValueError):
            assets.lock_test_split('x')
        image.write_bytes(b'unseen')
        self.assertTrue(assets.lock_test_split('x')['verify']['intact'])
        label.write_text('0 .5 .5 .1 .1')
        self.assertFalse(self.client.get('/api/datasets/x/verify').json()['intact'])

    def test_retry_after_prediction_failure(self):
        with patch.object(ls,'ls_available',return_value=True),patch.object(ls,'upload_many',return_value=[5]) as upload,patch.object(ls,'predict',side_effect=[requests.Timeout(),19]):
            self.assertEqual(self.client.post('/api/feedback',data={'rid':'a'}).json()['status'],'queued')
            self.assertEqual(self.client.post('/api/feedback',data={'rid':'a'}).json()['status'],'imported')
            self.assertEqual(upload.call_count,1)
        self.assertEqual(len(store.list_feedback()),1)
        self.assertEqual(self.client.post('/api/records/a/confirm').status_code,200)
        self.assertEqual(self.client.get('/api/records/a/boxes').status_code,200)

    def test_no_silent_approval(self):
        for annotations in [[],[{'id':1,'was_cancelled':True,'result':[{}]}]]:
            with patch.object(ls,'api',return_value={'project':config.LABEL_STUDIO_PROJECT,'annotations':annotations}):
                with self.assertRaises(ValueError):
                    ls.approved(1,[100,80])
        for name in ['../x','', 'x/y']:
            with self.assertRaises(ValueError):
                assets.folder(name)

if __name__=='__main__':
    unittest.main()
