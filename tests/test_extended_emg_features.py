"""Difference features against direct definitions, parameter policies and old defaults."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np

from src.motion_decoding.features import extract_features,feature_names,validate_feature_parameters
from src.motion_decoding.data import validate_config,load_trial,SourceTracker
from src.motion_decoding.models.ridge import RidgeDecoder
from tests.test_motion_decoding import DecoderDataTests


class DifferenceFeatureTests(unittest.TestCase):
    def test_known_difference_geometry_threshold_and_no_outside_edges(self):
        signal=np.column_stack([[999.,999.,1.,2.,4.,8.,-999.],np.full(7,3.)])
        values=extract_features(signal,np.array([2]),4,['DLD','RSM4','WAMP'],{'WAMP':{'threshold':2.}})
        np.testing.assert_allclose(values,[[2.,1e-12,np.sqrt(5),0.,1.,0.]],rtol=1e-10,atol=1e-12)
        transformed=extract_features(signal,np.array([2]),4,['RSM4'],{'RSM4':{'power_lambda':.1}})
        np.testing.assert_allclose(transformed,[[np.sqrt(5)**.1/.1,0.]])

    def test_prefix_matches_direct_windows_with_custom_parameters_and_order(self):
        signal=np.random.default_rng(42).normal(size=(1700,10))*20
        starts=np.array([0,20,400,800,1200])
        selected=['WAMP','RMS','DLD','MAV','RSM4','WL']
        params={'DLD':{'epsilon':1e-8},'RSM4':{'power_lambda':.1},'WAMP':{'threshold':5.}}
        expected=[]
        for start in starts:
            x=signal[start:start+400];diff=np.diff(x,axis=0);second=np.diff(x,n=2,axis=0)
            expected.append(np.r_[np.sum(abs(diff)>5.,axis=0),np.sqrt(np.mean(x*x,axis=0)),
                np.exp(np.mean(np.log(np.maximum(abs(diff),1e-8)),axis=0)),np.mean(abs(x),axis=0),
                np.sqrt(np.sum(second*second,axis=0))**.1/.1,np.sum(abs(diff),axis=0)])
        np.testing.assert_allclose(extract_features(signal,starts,400,selected,params),expected,rtol=1e-10,atol=1e-10)
        self.assertEqual(len(feature_names([str(i) for i in range(10)],selected)),60)

    def test_zero_differences_missing_outside_and_short_window_validation(self):
        signal=np.ones((20,2));signal[0]=np.nan
        parameters={'DLD':{'epsilon':1e-6},'WAMP':{'threshold':0.}}
        values=extract_features(signal,np.array([5]),10,['DLD','RSM4','WAMP'],parameters)
        np.testing.assert_allclose(values,[[1e-6,1e-6,0,0,0,0]],atol=1e-12)
        for selected,window in [(['DLD'],1),(['WAMP'],1),(['RSM4'],2)]:
            with self.assertRaises(ValueError):extract_features(signal,np.array([5]),window,selected,parameters)
        with self.assertRaises(ValueError):extract_features(signal,np.array([0]),10,['DLD'])
        for feature,param in [('DLD',{'epsilon':0}),('DLD',{'epsilon':True}),('RSM4',{'power_lambda':-.1}),
                              ('WAMP',{}),('WAMP',{'threshold':float('nan')}),('WAMP',{'threshold':-1})]:
            with self.assertRaises(ValueError):validate_feature_parameters([feature],{feature:param})
        with self.assertRaises(ValueError):validate_feature_parameters(['RSM4'],{'RSM4':{'lambda':.1}})

    def test_config_explicit_wamp_parameters_and_model_roundtrip(self):
        cfg=json.loads((Path(__file__).parents[1]/'configs/motion_decoding/main/ridge.json').read_text())
        original=cfg['features'].copy()
        validate_config(cfg);self.assertEqual(cfg['features'],original)
        self.assertNotIn('feature_parameters',cfg)
        cfg['features']=['DLD','RSM4','WAMP']
        with self.assertRaisesRegex(ValueError,'threshold'):validate_config(cfg)
        cfg['feature_parameters']={'WAMP':{'threshold':5.}}
        validate_config(cfg)
        self.assertEqual(cfg['feature_parameters']['DLD']['epsilon'],1e-12)
        self.assertIsNone(cfg['feature_parameters']['RSM4']['power_lambda'])
        x=np.random.default_rng(11).normal(size=(30,6));y=x[:,:2]
        model=RidgeDecoder.fit_independent(x,y,np.repeat('one',30),[.1,1.])
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.npz'
            model.save(path,['x']*6,['EL_FE_FUNC','WR_FE_FUNC'],feature_parameters=cfg['feature_parameters'])
            loaded=RidgeDecoder.load(path)
            self.assertEqual(loaded.feature_parameters,cfg['feature_parameters'])
            self.assertEqual(loaded.for_target(0).feature_parameters,cfg['feature_parameters'])
            np.testing.assert_array_equal(loaded.predict(x),model.predict(x))


class DifferenceFeatureAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_parameters_reach_window_features_for_angle_and_velocity(self):
        for target in ('angle','velocity'):
            self.config.update(target=target,features=['DLD','RSM4','WAMP'],
                feature_parameters={'DLD':{'epsilon':1e-5},'WAMP':{'threshold':2.}},
                derivative=dict(sample_rate_hz=500.,window_samples=51,polyorder=3))
            validate_config(self.config)
            record=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker())
            self.assertEqual(record.x.shape[1],30)
            np.testing.assert_allclose(record.x,extract_features(self.signal,record.start_indices,400,
                self.config['features'],self.config['feature_parameters']),rtol=1e-6)


if __name__=='__main__':unittest.main()
