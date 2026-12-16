"""Dense pixels are adjacent samples; they are not duplicate endpoint seeds."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ez2rc.v2.config import EvidenceConfig
from ez2rc.v2.decode import BodyCells


def dense_fixture(root, rows, scrolls, *, groups=None, tile=32, cap=1., status=1):
    rows=np.asarray(rows,float);n,height=rows.shape
    groups=list(range(n)) if groups is None else groups
    profile={'judge_y':32.,'effect_top':height-4.,'lanes':[{'roi':[0,0,10,height]}],
             'calibration':{k:{'status':'unverified'} for k in ('tap','head','tail')}}
    body = BodyCells(profile, EvidenceConfig(repeat_group_cap=cap))
    for i, image in enumerate(rows):
        body.add(image[None], i, groups[i], scrolls[i], 0., .25 if status == 2 else 1.)
    return body.lane(0)


class DenseBodySplatTest(unittest.TestCase):
    def test_fractional_translation_preserves_total_dense_sample_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            for height in (16,33,64):
                for shift in (0.,.125,.5,.875,1.,32.5):
                    with self.subTest(height=height,shift=shift):
                        a=dense_fixture(Path(tmp),np.full((1,height),153.),[shift])
                        expected=.25+.5*(height-5)
                        self.assertAlmostEqual(a['weight_sum'].sum(),expected)
                        self.assertAlmostEqual(a['score_sum'].sum(),expected*.6)

    def test_uniform_interior_support_is_independent_of_grid_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            for shift in (0.,.25,.5,.75):
                with self.subTest(shift=shift):
                    a=dense_fixture(Path(tmp),np.full((1,32),153.),[shift])
                    at=(a['index']>=10)&(a['index']<25)
                    np.testing.assert_allclose(a['weight_sum'][at],.5)
                    np.testing.assert_allclose(a['score_sum'][at],.3)

    def test_adjacent_distinct_brightness_samples_are_interpolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            row=np.arange(32)*4.
            a=dense_fixture(Path(tmp),row[None],[.25])
            for q in range(10,25):
                i=np.flatnonzero(a['index']==q)[0]
                expected=(.75*row[32-q]+.25*row[33-q])/255
                self.assertAlmostEqual(a['score_sum'][i]/a['weight_sum'][i],expected)

    def test_visibility_mass_survives_clipped_unknown_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=dense_fixture(Path(tmp),np.full((1,32),153.),[.5])
            i=np.flatnonzero(a['index']==32)[0]
            self.assertAlmostEqual(a['weight_sum'][i] - a['usable_weight'][i],.125)
            self.assertAlmostEqual(a['usable_weight'][i],.25)
            self.assertTrue((a['usable_weight'] <= a['weight_sum']).all())

    def test_repeated_display_group_does_not_multiply_dense_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            one=dense_fixture(Path(tmp)/'one',np.full((1,32),153.),[.5])
            repeated=dense_fixture(Path(tmp)/'repeat',np.full((4,32),153.),[.5]*4,groups=[0]*4)
            for k in ('index','score_sum','weight_sum','usable_weight'):
                np.testing.assert_allclose(one[k],repeated[k],err_msg=k)

    def test_group_cap_scales_mixed_visibility_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=dense_fixture(Path(tmp),np.full((1,32),153.),[.5],cap=.2)
            self.assertLessEqual(a['weight_sum'].max(),.2)
            self.assertTrue((a['usable_weight'] <= a['weight_sum']).all())

    def test_single_lane_weight_preserves_relative_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=dense_fixture(Path(tmp)/'full',np.full((1,32),153.),[.5])
            b=dense_fixture(Path(tmp)/'single',np.full((1,32),153.),[.5],status=2)
            for k in ('score_sum','weight_sum','usable_weight'):np.testing.assert_allclose(b[k],a[k]*.25)

    def test_integer_origin_and_tile_layout_preserve_interpolated_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline=None
            for shift,tile in [(0,16),(32,32),(2048,2048)]:
                a=dense_fixture(Path(tmp)/str(shift),np.full((130,32),153.),np.arange(130)*.25+shift,tile=tile)
                a['index']-=shift
                if baseline is None:baseline=a
                else:
                    for k in ('index','score_sum','weight_sum','usable_weight'):
                        np.testing.assert_allclose(a[k],baseline[k],err_msg=k)

    def test_dark_rows_are_observed_and_effect_rows_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=dense_fixture(Path(tmp),np.zeros((1,32)),[.5])
            self.assertTrue((a['weight_sum']>0).all())
            self.assertEqual(a['score_sum'].sum(),0)
            np.testing.assert_array_equal(a['usable_weight'] <= a['weight_sum'], True)

if __name__=='__main__':unittest.main()
