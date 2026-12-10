import unittest
import numpy as np
from compositional_captions import FlexibleCaptions
from tm_caption_repair import rotated_geometry,plan

def caption(tokens):
    c=FlexibleCaptions()
    for t in tokens:c.push(t,'six',.9)
    return c

class CompositionTests(unittest.TestCase):
    def test_location_subject_time_modifier(self):
        self.assertEqual(caption(['ME','AT_LOCATION','COLLEGE']).snapshot()['caption'],'I am at college.')
        self.assertEqual(caption(['TODAY','ME','AT_LOCATION','COLLEGE']).snapshot()['caption'],'Today I am at college.')
        self.assertEqual(caption(['YOU','AT_LOCATION','HOME']).snapshot()['caption'],'You are at home.')
    def test_names_need_no_location_or_dictionary(self):
        for name in ['BMSIT','TMMBSI','SIBMT']:
            c=FlexibleCaptions();c.push(name,'letters',.9)
            self.assertEqual(c.snapshot()['recognized_name'],name);self.assertIn(name,c.snapshot()['caption'])
        c=FlexibleCaptions();c.push('B','letter',.9);c.push('M','letter',.9)
        self.assertEqual(c.snapshot()['caption'],'BM.');self.assertTrue(c.snapshot()['partial'])
    def test_supported_variable_times_no_invented_minutes(self):
        self.assertEqual(caption(['EIGHT','THIRTY','MORNING']).snapshot()['recognized_time'],'8:30 AM')
        self.assertEqual(caption(['THREE','THIRTY','MORNING']).snapshot()['recognized_time'],'3:30 AM')
        self.assertIsNone(caption(['EIGHT']).snapshot()['recognized_time'])
        self.assertEqual(caption(['EIGHT','MORNING']).snapshot()['partial_time'],'8 AM')
        self.assertNotIn('AM',caption(['EIGHT','THIRTY']).snapshot()['caption'])
    def test_fragments_and_other_vocabulary(self):
        self.assertEqual(caption(['ME','NEED','WATER']).snapshot()['caption'],'I need water.')
        self.assertTrue(caption(['HELLO']).snapshot()['caption'])
        self.assertTrue(caption(['ME']).snapshot()['partial'])
        self.assertEqual(caption([]).snapshot()['caption'],'')
        self.assertNotIn('BMSIT',caption(['ME','AT_LOCATION','COLLEGE']).snapshot()['caption'])
    def test_tm_views_preserve_shape_and_no_mirroring(self):
        rng=np.random.default_rng(3);g=rng.normal(size=(4,21,3)).astype(np.float32);g-=g[:,0:1]
        a=rotated_geometry(g.reshape(-1,63),12).reshape(-1,21,3)
        self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(a[:,0],0)
        self.assertTrue(any(t.get('prompt')=='BMSIT' for t in plan()))
        self.assertTrue(any(t.get('prompt') not in ('BMSIT','AT BMSIT','8:30 AM',None) for t in plan()))
        self.assertFalse(any(t['phase']=='train' for t in plan()))

if __name__=='__main__':unittest.main()
