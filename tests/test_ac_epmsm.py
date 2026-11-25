"""Discrete adjoint, EMG-only state evolution, segmentation and prior checks."""
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative

from src.motion_decoding.ac_epmsm_anatomy import reference_matrix,GOLD_MM
from src.motion_decoding.models.ac_epmsm import objective,rollout,coefficients
from src.motion_decoding.ac_epmsm_data import weighted_quantile,Sequence,fit_statistics,pack,predictions
from types import SimpleNamespace


class TestAC(unittest.TestCase):
    def setUp(self):
        self.r=np.diag([1,-1,1,1])@reference_matrix()/30
        rng=np.random.default_rng(9)
        self.a=rng.uniform(0,1,(9,2,8));self.y=rng.normal(0,.2,(9,2,4))
        self.w=np.full((9,2,4),1/72);self.w[2,0,1]=0;self.y[2,0,1]=np.nan
        self.p=np.r_[np.full(8,3.),np.full(8,2.),np.full(4,3.),np.zeros(4)]

    def test_golden_matrix_and_positive_definiteness(self):
        np.testing.assert_allclose(reference_matrix(),GOLD_MM,atol=1e-3,rtol=0)
        _,k=coefficients(self.a,self.p,self.r)
        self.assertGreaterEqual(np.linalg.eigvalsh(k).min(),3.-1e-12)

    def test_gradient_static_and_dynamic_with_nan(self):
        for static in (False,True):
            fun=lambda p:objective(p,self.a,self.y,self.w,self.r,np.zeros(4),np.ones(4),static=static)
            analytic=fun(self.p)[1]
            numeric=approx_derivative(lambda p:fun(p)[0],self.p,method='3-point').ravel()
            np.testing.assert_allclose(analytic,numeric,atol=2e-7,rtol=2e-5)

    def test_implicit_update_and_first_velocity(self):
        _,z,b,k,_=rollout(self.a,self.p,self.r)
        np.testing.assert_allclose(b[0]-np.einsum('bij,bj->bi',k[0],z[0]),0,atol=1e-12)
        np.testing.assert_allclose((z[1:]-z[:-1])/.01,b[:-1]-np.einsum('tbij,tbj->tbi',k[:-1],z[1:]),atol=1e-12)

    def test_truth_is_not_a_state_input(self):
        q=rollout(self.a,self.p,self.r)[0]
        self.y[:]=999
        np.testing.assert_array_equal(q,rollout(self.a,self.p,self.r)[0])
        one=rollout(self.a[:,:1],self.p,self.r)[0]
        np.testing.assert_allclose(one[:,0],q[:,0],atol=1e-14)

    def test_masked_values_do_not_change_loss_or_gradient(self):
        first=objective(self.p,self.a,self.y,self.w,self.r,np.zeros(4),np.ones(4))
        self.y[2,0,1]=1e6
        second=objective(self.p,self.a,self.y,self.w,self.r,np.zeros(4),np.ones(4))
        self.assertEqual(first[0],second[0]);np.testing.assert_array_equal(first[1],second[1])

    def test_trial_weighted_quantile(self):
        self.assertEqual(weighted_quantile(np.array([0.,100.,100.]),np.array([1.,.5,.5]),.5),0.)

    def test_missing_labels_preserve_sequence_and_segment_resets(self):
        rms=np.arange(100,dtype=float).reshape(10,10)+1
        y=np.ones((10,4));y[3,2]=np.nan
        s=Sequence(SimpleNamespace(key='one'),rms,y,np.r_[np.arange(5)*20,np.arange(5)*20+200],
                   [np.arange(5),np.arange(5,10)],np.array([0,1,2,4,5,6,7,8,9]))
        stats=fit_statistics([s]);a,q,w,groups=pack([s],stats)
        self.assertEqual(a.shape,(5,2,8));self.assertEqual(w[3,0,2],0)
        self.assertTrue(np.isfinite(a).all());self.assertTrue(np.isnan(q[3,0,2]))
        np.testing.assert_allclose(w.sum((0,1)),np.full(4,.25))
        output=rollout(a,self.p,self.r)[0]
        result=predictions([s],output)['one']
        np.testing.assert_array_equal(result[4],output[0,1])
        s.q[3,2]=123
        np.testing.assert_array_equal(a,pack([s],stats)[0])

if __name__=='__main__':unittest.main()
