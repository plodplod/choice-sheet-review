"""Optional Streamlit checks using the same isolated API as test_dual."""
from streamlit.testing.v1 import AppTest
from unittest.mock import patch
import unittest
from tools.test_dual import Dual, ROOT

class Frontend(unittest.TestCase):
    def test_local(self):
        from app import main
        case=Dual()
        case.setUp()
        self.addCleanup(case.doCleanups)
        def local(method,url,**kw):
            kw.pop('timeout',None)
            response=case.client.request(method,'/api/'+url.split('/api/',1)[1],**kw)
            response.ok=response.is_success
            return response
        with patch('requests.request',local), patch.object(main.labelstudio,'ls_available',return_value=False):
            page=AppTest.from_file(str(ROOT/'course_ui.py'),default_timeout=25).run()
            self.assertFalse(page.exception)
            for name in ['英语 004','flat','dim','glare','retake']:
                next(o for o in page.selectbox if o.label=='演示照片').select(name).run()
                next(b for b in page.button if b.label=='自动识别样例').click().run()
                self.assertFalse(page.exception)
                if name=='retake':
                    self.assertIn('重拍',page.error[0].value)
                elif name=='英语 004':
                    self.assertFalse(page.error)
                    self.assertTrue(any(o.label=='暂计得分' for o in page.metric))
                else:
                    self.assertIn('Wild-OMR',page.info[0].value)
                    if name=='glare':
                        self.assertTrue(page.warning)
