"""Synthetic contract tests only: these are NOT recordings or recognition results."""
import unittest
import numpy as np
import reference_preprocessing as r

def raw(count=4):
    arrays=dict(frame_indices=np.arange(count,dtype=np.int64),timestamps_ms=np.arange(count,dtype=np.int64)*50,
        inference_ok=np.ones(count,dtype=bool))
    for name,n in (('left_hand',21),('right_hand',21),('pose',33)):
        arrays[name+'_landmarks']=np.tile(np.asarray([.5,.6,-.1],np.float32),(count,n,1))
        arrays[name+'_present']=np.ones(count,dtype=bool)
    arrays['pose_landmarks'][:,11]=[.7,.6,-.3]
    arrays['pose_landmarks'][:,12]=[.3,.6,-.2]
    return arrays

class ReferenceTests(unittest.TestCase):
    def test_layout_and_flags(self):
        a=raw();a['left_hand_landmarks'][0,20]=[.1,.2,.3]
        stages=r.preprocess(a);x=stages['pre_resampling']
        np.testing.assert_array_equal(x[0,60:63],a['left_hand_landmarks'][0,20])
        np.testing.assert_array_equal(x[0,126:129],a['pose_landmarks'][0,11])
        np.testing.assert_array_equal(x[0,129:132],a['pose_landmarks'][0,12])
        np.testing.assert_array_equal(x[0,144:],[1,1,1,1,1])

    def test_missing_hand_failed_inference_and_padding_are_distinct(self):
        a=raw();a['left_hand_present'][0]=False;a['left_hand_landmarks'][0]=0
        a['inference_ok'][1]=False
        for n in ('left_hand','right_hand','pose'):a[n+'_present'][1]=False;a[n+'_landmarks'][1]=0
        x=r.preprocess(a)['final']
        np.testing.assert_array_equal(x[0,144:],[0,1,1,1,1])
        self.assertTrue(np.all(x[0,:63]==0))
        np.testing.assert_array_equal(x[1,144:],[0,0,0,0,1])
        self.assertTrue(np.all(x[4:]==0))

    def test_nearest_timestamp_earlier_tie(self):
        times=np.asarray([0,9,11]+list(range(20,591,10)),np.int64)
        slots=r.resample_slots(times)
        self.assertEqual(slots[1],1);self.assertEqual((slots[0],slots[-1]),(0,len(times)-1))

    def test_short_clip_is_not_stretched(self):
        x=r.preprocess(raw(1))
        np.testing.assert_array_equal(x['source_slots'],[0]+[-1]*59)
        self.assertTrue(np.all(x['final'][1:]==0))

    def test_invalid_duplicate_nonmonotonic_or_empty_timestamps_rejected(self):
        for t in (np.array([],np.int64),np.array([0,0],np.int64),np.array([2,1],np.int64),np.array([-1,2],np.int64)):
            with self.assertRaises(ValueError):r.resample_slots(t)

    def test_shoulder_xy_and_unchanged_z_flags(self):
        x=r.preprocess(raw());a=x['pre_normalization'];b=x['final']
        np.testing.assert_allclose(b[0,126:128],[.5,0],atol=1e-6)
        np.testing.assert_allclose(b[0,129:131],[-.5,0],atol=1e-6)
        columns=list(range(2,144,3))+list(range(144,149))
        np.testing.assert_array_equal(a[:,columns].copy().view(np.uint32),b[:,columns].copy().view(np.uint32))

    def test_missing_pose_and_degenerate_scale_identity_fallback(self):
        a=raw();a['pose_present'][0]=False;a['pose_landmarks'][0]=0
        a['pose_landmarks'][1,12]=a['pose_landmarks'][1,11]
        x=r.preprocess(a)
        np.testing.assert_array_equal(x['final'][:2],x['pre_normalization'][:2])
        self.assertEqual((x['fallback_counts']['missing_pose_fallback'],x['fallback_counts']['invalid_scale_fallback']),(1,1))

    def test_deterministic_and_input_preserved(self):
        a=raw(80);before={k:v.tobytes() for k,v in a.items()}
        x=r.preprocess(a);y=r.preprocess(a)
        for k in ('pre_resampling','pre_normalization','final','source_slots'):
            self.assertEqual(x[k].tobytes(),y[k].tobytes())
        self.assertEqual(x['final'].shape,(60,149));self.assertEqual(x['final'].dtype,np.float32)
        self.assertTrue(np.isfinite(x['final']).all())
        self.assertEqual(before,{k:v.tobytes() for k,v in a.items()})

    def test_nonfinite_and_flag_corruption_rejected(self):
        x=r.preprocess(raw())['final'];x[0,0]=np.nan
        with self.assertRaises(ValueError):r.validate_features(x)
        x=r.preprocess(raw())['final'];x[0,144]=.5
        with self.assertRaises(ValueError):r.validate_features(x)

if __name__=='__main__':unittest.main(verbosity=2)
