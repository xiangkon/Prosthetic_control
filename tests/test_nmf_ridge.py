"""Numerical and isolation checks for the NMF angle decoder."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.motion_decoding.models.nmf_ridge import (
    NmfRidgeDecoder, WeightedScaler, activation, fit_dictionary, load_models, save_models)
from src.motion_decoding.models.ridge import trial_weights
from src.motion_decoding.nmf_pipeline import dictionary_match, summarize_seeds, vaf


class NmfTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(7)
        self.w=rng.uniform(.1,1,(10,3));self.w/=np.linalg.norm(self.w,axis=0)
        self.h=rng.uniform(0,2,(120,3))
        self.x=self.h@self.w.T
        self.groups=np.array(['a']*40+['b']*80)
        self.y=self.h@rng.normal(size=(3,4))-2

    def test_weighted_scaling_and_objective(self):
        weights=trial_weights(self.groups)
        self.assertAlmostEqual(weights[:40].sum(),.5)
        scale=WeightedScaler.fit(self.x,weights)
        np.testing.assert_allclose(weights@scale.transform(self.x),0,atol=1e-14)
        residual=self.x-self.h@self.w.T+.01
        self.assertAlmostEqual(float(weights@np.sum(residual**2,axis=1)),
            float(np.sum((residual*np.sqrt(weights[:,None]))**2)))

    def test_nnls_and_vaf(self):
        h,residual=activation(self.x,np.ones(10),self.w)
        np.testing.assert_allclose(h,self.h,atol=1e-10)
        self.assertLess(np.max(abs(residual)),1e-10)
        zeros,_=activation(np.zeros((2,10)),np.ones(10),self.w)
        self.assertFalse(zeros.any())
        self.assertAlmostEqual(vaf(self.x,np.ones(10),self.w,self.groups)['global_vaf'],1)
        self.assertIsNone(vaf(np.zeros((2,10)),np.ones(10),self.w,['a','a'])['global_vaf'])
        hand=vaf(np.array([[1.,1.]]),np.ones(2),np.array([[1.],[0.]]),['a'])
        self.assertAlmostEqual(hand['global_vaf'],.5)
        with self.assertRaises(ValueError):activation(-self.x,np.ones(10),self.w)

    def test_fit_and_reload_negative_targets(self):
        scale,dictionary,h,info=fit_dictionary(self.x,self.groups,3,42,10000)
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(np.linalg.norm(dictionary,axis=0),1)
        self.assertTrue((dictionary>=0).all())
        self.assertLess(info['weighted_sse'],.002)
        model=NmfRidgeDecoder.fit_regression(self.x,self.y,self.groups,scale,dictionary,1e-4,h)
        prediction=model.predict(self.x)
        self.assertTrue((prediction<0).any())
        self.assertTrue(np.isfinite(prediction).all())
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'model.npz'
            save_models(path,[model]*3,[42,2026,3407],['a','b','c','d'],list('abcdefghij'))
            loaded=load_models(path)
            for item in loaded:np.testing.assert_allclose(item.predict(self.x),prediction,atol=1e-10,rtol=1e-8)

    def test_held_out_inputs_do_not_change_parameters(self):
        model=NmfRidgeDecoder.fit_regression(self.x,self.y,self.groups,np.ones(10),self.w,1e-4)
        snapshots=[a.copy() for a in [model.dictionary,model.rms_scale,model.coefficient,model.y_scaler.scale]]
        model.predict(self.x*100)
        for a,b in zip(snapshots,[model.dictionary,model.rms_scale,model.coefficient,model.y_scaler.scale]):
            np.testing.assert_array_equal(a,b)

    def test_matching_and_seed_summary(self):
        matched=dictionary_match(self.w,self.w[:,[2,0,1]])
        self.assertAlmostEqual(matched['mean'],1)
        self.assertAlmostEqual(matched['minimum'],1)
        seeds=[{'nmf_ridge':{'a':{k:v for k in ('rmse_deg','mae_deg','r2','pearson','bias_deg')}}} for v in (1.,2.,3.)]
        result=summarize_seeds(seeds,['a'])['a']['rmse_deg']
        self.assertEqual(result['mean'],2.)
        self.assertEqual(result['std'],1.)


if __name__=='__main__':unittest.main()
