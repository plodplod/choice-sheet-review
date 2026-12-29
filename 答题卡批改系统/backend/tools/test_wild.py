"""Run after wild_eval. Test only structural invariants, do not tune on these results."""
import unittest, csv, json
import numpy as np
from app.services import wild_omr as reader
from tools.wild_data import ZIP, ZipFile, OUT, verify, read, records
from tools.wild_eval import signature

def loadrows(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

class PublicStudy(unittest.TestCase):
    def test_data_and_protocol(self):
        with ZipFile(ZIP) as z:
            verify(z)
            self.assertEqual(len(records(z)),769)
            layout=json.loads(read(z,'protocol/template_geometry.json'))
            self.assertEqual(layout['options'],list('ABCDE'))
            xy=np.array([[layout['bubbles'][f'q{n}'][x] for x in 'ABCDE'] for n in range(1,41)])
            np.testing.assert_allclose(xy*[reader.W,reader.H],np.stack([reader.X,reader.Y],axis=2),atol=.01)
        lock=json.loads((OUT/'reader_lock.json').read_text(encoding='utf8'))
        self.assertEqual(signature(),lock['algorithms'])

    def test_no_cross_split(self):
        pages=loadrows('逐图识别.csv')
        ds,ts=[{p['card'] for p in pages if p['split']==s} for s in ['dev','test']]
        self.assertEqual((len(ds),len(ts),len(ds&ts)),(6,24,0))
        self.assertEqual(len({p['filename'] for p in pages}),769)
        self.assertEqual(len([p for p in pages if p['split']=='test']),614)

    def test_counts_and_accuracy(self):
        pages=loadrows('逐图识别.csv')
        qs=loadrows('逐题识别.csv')
        self.assertEqual(len(qs),len(pages)*40)
        for i,p in enumerate(pages):
            part=qs[i*40:i*40+40]
            self.assertEqual({q['filename'] for q in part},{p['filename']})
            self.assertEqual(int(p['hit']),sum(q['gt']==q['candidate'] for q in part))
            self.assertEqual(int(p['auto_hit']),sum(q['gt']==q['candidate'] and q['status']=='自动' for q in part))
            self.assertEqual(int(p['pending'])+int(p['auto']),40*int(p['readable']))
        summary=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
        self.assertEqual(summary['test']['questions'],sum(v['questions'] for v in summary['kind'].values()))
        self.assertEqual(summary['test']['hit'],sum(v['hit'] for v in summary['condition'].values()))

    def test_reject_empty(self):
        self.assertIsNone(reader.read(np.full((800,640),215,np.uint8)))
        with self.assertRaises(ValueError):
            reader.decode(b'not a jpeg')
if __name__=='__main__':
    unittest.main()
