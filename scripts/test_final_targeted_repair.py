import unittest
from types import SimpleNamespace
from collections import deque
from concurrent.futures import Future
import numpy as np
from clause_stream_engine import ClauseEngine
from compositional_captions import FlexibleCaptions
from final_targeted_repair import motion_gate,blend,plan
from unittest.mock import patch

class FinalTests(unittest.TestCase):
    def test_idle_does_not_run_models_or_emit_delayed_result(self):
        q=object.__new__(ClauseEngine);q.word=SimpleNamespace(observation=lambda *a:dict(hand_geometry_valid=np.zeros(2,bool)))
        q.five=SimpleNamespace(predict=lambda *a:self.fail('Classifier must not run without a hand'))
        q.frames=deque([1]);q.events=[];q.future=Future();q.future.set_result(dict(kind='segment',start_ms=0,end_ms=100,routed=dict(accepted=True,token='M')))
        q.caption=FlexibleCaptions();q.caption.push('COLLEGE','six',.9);before=q.caption.snapshot()['caption']
        q.observe({},200,True,640,480)
        self.assertTrue(q.input_idle);self.assertFalse(q.frames);self.assertEqual(q.latest_letter['confidence'],0)
        self.assertFalse(q.events[-1]['emitted']);self.assertEqual(q.caption.snapshot()['caption'],before)
    def test_class_specific_motion_static_wrist_motion_not_thirty(self):
        config=dict(motion_floors={'THIRTY':[1.,.5,.1],'AT_LOCATION':[1.,.6,.5]},circle_floor=.4)
        m=np.asarray([.1,.2,.1,.2,.1,2.,1,1])
        self.assertFalse(motion_gate('THIRTY',m,config,2))
        self.assertFalse(motion_gate('AT_LOCATION',m,config,2))
        m[3]=1.;self.assertFalse(motion_gate('AT_LOCATION',m,config,.1))
        self.assertTrue(motion_gate('AT_LOCATION',m,config,1.))
    def test_pair_redistributes_mass_without_changing_other_winners(self):
        base=np.asarray([[.01,.01,.01,.5,.01,.01,.45],[.01,.01,.92,.01,.01,.01,.03]],np.float32)
        pair=np.asarray([[.95,.04,.01],[.01,.98,.01]],np.float32);result=blend(base,pair)
        self.assertEqual(result[0].argmax(),3);np.testing.assert_array_equal(result[1],base[1]);np.testing.assert_allclose(result.sum(1),1)
    def test_required_compositions_no_missing_minutes_or_names(self):
        c=FlexibleCaptions()
        for t in ['ARRIVE','AT','8','30','MORNING']:c.push(t,'six',.9)
        self.assertEqual(c.snapshot()['caption'],'Arrival at 8:30 AM.')
        c=FlexibleCaptions()
        for t in ['ME','AT_LOCATION']:c.push(t,'six',.9)
        c.push('SIBMT','letters',.9);self.assertEqual(c.snapshot()['caption'],'I am at SIBMT.')
    def test_train_and_eval_separate(self):
        p=plan();self.assertEqual(sum(t['phase']=='train' for t in p),10)
        self.assertEqual(len({t['trial_id'] for t in p}),len(p))
        self.assertTrue(any(t.get('prompt')=='MSTTBI' for t in p))
    def test_stale_worker_cannot_reopen_letter_gate(self):
        from final_targeted_repair import make_engine
        from clause_stream_engine import StableEvidence
        with patch.object(ClauseEngine,'__init__',lambda *a,**kw:None):q=make_engine(None,None,None)
        q.input_idle=False;q.discard_before=200;q.fspell_ready_until=-1;q.letter_lock=False;q.events=[];q.latch=StableEvidence()
        q.future=Future();q.future.set_result(dict(start_ms=100,end_ms=300,routed=dict(accepted=False),contrast=dict(accepted=True,predicted_label='M')))
        q.poll(350);self.assertEqual(q.fspell_ready_until,-1);self.assertFalse(q.events[-1]['emitted'])
    def test_active_fingerspelling_conflict_cannot_emit_number(self):
        from final_targeted_repair import make_engine
        with patch.object(ClauseEngine,'__init__',lambda *a,**kw:None),patch('quick_six_webcam.make_payload',lambda *a:{}):q=make_engine(None,None,None)
        q.letter_lock=True;q.contrast={};q.contrast_config={}
        c=dict(accepted=True,predicted_label='THIRTY',confidence=1.)
        with patch('final_targeted_repair.event',lambda *a:c):e=q.infer(dict(segment_id=1,start_ms=0,end_ms=1000,frames=[]),640,480)
        self.assertFalse(e['routed']['accepted']);self.assertEqual(e['routed']['status'],'ACTIVE_FINGERSPELLING_CONFLICT')

if __name__=='__main__':unittest.main()
