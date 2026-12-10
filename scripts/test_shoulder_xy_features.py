"""Synthetic transform tests: no dataset, TEST contents or training."""

import unittest
import numpy as np
import shoulder_xy_features as t


def fixture():
    x = np.zeros((60,149),np.float32)
    x[:2,144:149] = 1
    x[:2,:144] = np.tile([.5,.6,-.1],48)
    x[:2,126:129] = [.7,.6,-.3]
    x[:2,129:132] = [.3,.6,-.2]
    return x


class TransformTests(unittest.TestCase):
    def test_center_and_scale(self):
        x = fixture();y,stats = t.transform_sequence(x)
        np.testing.assert_allclose(y[0,126:128],[.5,0],atol=1e-6)
        np.testing.assert_allclose(y[0,129:131],[-.5,0],atol=1e-6)
        self.assertEqual(stats["transformed_frames"],2)

    def test_translation_and_scale_invariance(self):
        x = fixture();moved = x.copy()
        moved[:2,:144].reshape(2,48,3)[:,:,:2] = x[:2,:144].reshape(2,48,3)[:,:,:2]*2 + [.2,-.3]
        a,_ = t.transform_sequence(x);b,_ = t.transform_sequence(moved)
        np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)

    def test_missing_hands_and_zero_coordinate_validity(self):
        x = fixture();x[0,144] = 0;x[0,:63] = 0
        x[1,:2] = 0  # Present wrist at zero must still be transformed.
        y,_ = t.transform_sequence(x)
        self.assertTrue(np.all(y[0,:63] == 0))
        self.assertFalse(np.all(y[1,:2] == 0))

    def test_z_flags_padding_and_source_are_bit_identical(self):
        x = fixture();x[0,2] = -0.;before = x.tobytes()
        y,_ = t.transform_sequence(x)
        self.assertEqual(x.tobytes(),before)
        t.validate_transform(x,y)
        self.assertTrue(np.all(y[2:] == 0))

    def test_missing_pose_and_degenerate_scale_fall_back_to_identity(self):
        x = fixture();x[0,146] = 0;x[0,126:144] = 0
        x[1,129:131] = x[1,126:128]
        y,stats = t.transform_sequence(x)
        self.assertEqual(y.tobytes(),x.tobytes())
        self.assertEqual((stats["missing_pose_fallback"],stats["invalid_scale_fallback"]),(1,1))

    def test_determinism_float32_shape_and_threshold(self):
        x = fixture();a,sa = t.transform_sequence(x);b,sb = t.transform_sequence(x)
        self.assertEqual(a.tobytes(),b.tobytes());self.assertEqual(sa,sb)
        self.assertEqual((a.shape,a.dtype),((60,149),np.dtype('float32')))
        x[0,129:131] = x[0,126:128]+[.0001,0]
        y,stats = t.transform_sequence(x)
        np.testing.assert_array_equal(y[0],x[0]);self.assertEqual(stats["invalid_scale_fallback"],1)

    def test_nonfinite_source_is_rejected(self):
        x = fixture();x[0,126] = np.nan
        with self.assertRaises(ValueError):t.transform_sequence(x)

    def test_unrepresentable_transformed_xy_uses_finite_identity_fallback(self):
        x = fixture();x[0,0] = np.float32(3e38)
        y,stats = t.transform_sequence(x)
        np.testing.assert_array_equal(y[0],x[0])
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(stats["overflow_fallback"],1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
