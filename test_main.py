import unittest, json
import numpy as np
from main import ROOT, W, H, IDS, REGIONS, make_masks, enrichment, title_margin, spectral_residual, frequency_tuned

class TestPipeline(unittest.TestCase):
    def test_uniform_enrichment(self):
        s=np.ones((4,4));m=np.zeros((4,4),bool);m[:2,:2]=True
        self.assertAlmostEqual(enrichment(s,m),1.)
        s[:2,:2]=4; self.assertGreater(enrichment(s,m),1.)
    def test_title_priority(self):
        self.assertGreater(title_margin([1.5,1.2,1.3]),0)
        self.assertLess(title_margin([1.5,1.2,1.6]),0)
        self.assertEqual(title_margin([1.5,1.2,1.5]),0)
    def test_masks(self):
        spec=json.loads((ROOT/'roi_coordinates.json').read_text())
        for pid in IDS:
            ms=make_masks(spec[pid]); self.assertTrue(all(ms[k].shape==(H,W) and ms[k].any() for k in REGIONS))
            self.assertTrue((sum(ms[k].astype(int) for k in REGIONS)<=1).all())
    def test_algorithm_maps(self):
        img=np.zeros((H,W,3),np.uint8);img[200:500,150:400]=[240,120,20]
        for fn in [spectral_residual,frequency_tuned]:
            s=fn(img);self.assertEqual(s.shape,(H,W));self.assertTrue(np.isfinite(s).all());self.assertGreaterEqual(s.min(),0);self.assertGreater(s.mean(),0)
if __name__=='__main__': unittest.main()
