"""Independent feature/solver checks and synthetic read-only dataset adapters."""
import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from src.motion_decoding.data import SourceTracker, load_trial, validate_config
from src.motion_decoding.evaluation import regression_metrics, validation_score
from src.motion_decoding.features import extract_features, feature_names, window_plan
from src.motion_decoding.models.ridge import RidgeDecoder, Standardizer, trial_weights, weighted_ridge
from src.motion_decoding.pipeline import DEFAULT_CONFIG, select_model
from src.motion_decoding.velocity import native_velocity, aligned_velocity
from src.motion_reconstruction.tum_native.emg_alignment import aligned_angles
from src.motion_reconstruction.tum_native.schema import SCHEMA, Q_NAMES, canonical_hash, sha256


class DecoderMathTests(unittest.TestCase):
    def test_bidirectional_cv_matches_two_independent_fits(self):
        rng=np.random.default_rng(93)
        first=SimpleNamespace(key='first',x=rng.normal(size=(23,3)),y=rng.normal(size=(23,4)),groups=np.repeat('first',23))
        second=SimpleNamespace(key='second',x=rng.normal(size=(31,3))+4,y=rng.normal(size=(31,4))*5,groups=np.repeat('second',31))
        lambdas=[.001,.1,10.]
        selected,rows=select_model([first],[second],lambdas)
        scores=[]
        for value,row in zip(lambdas,rows):
            forward=validation_score([second],RidgeDecoder.fit(first.x,first.y,first.groups,value))[0]
            reverse=validation_score([first],RidgeDecoder.fit(second.x,second.y,second.groups,value))[0]
            expected=(forward+reverse)/2
            self.assertAlmostEqual(row['validation_macro_standardized_rmse'],expected)
            self.assertAlmostEqual(row['repeat2_to_repeat1_standardized_rmse'],reverse)
            scores.append(expected)
        self.assertEqual(selected,lambdas[int(np.argmin(scores))])

    def test_sg_derivative_polynomial_edges_missing_and_quality_flags(self):
        t=np.arange(501)/500
        q=np.column_stack([t,t*t,t**3,2*t])
        flags=np.full(q.shape,8,np.uint16)
        dq,support,_=native_velocity(t,q,flags)
        expected=np.column_stack([np.ones(len(t)),2*t,3*t*t,np.full(len(t),2.)])
        np.testing.assert_allclose(dq[25:-25],expected[25:-25],atol=1e-10)
        self.assertTrue(np.isnan(dq[:25]).all() and np.isnan(dq[-25:]).all())
        self.assertTrue((support[25:-25]==8).all())
        q[200,1]=np.nan
        dq,_,_=native_velocity(t,q,flags)
        self.assertTrue(np.isnan(dq[175:226,1]).all())
        self.assertTrue(np.isfinite(dq[175:226,0]).all())
        short,_,_=native_velocity(t[:50],q[:50],flags[:50])
        self.assertTrue(np.isnan(short).all())

    def test_velocity_sync_scale_and_no_gap_bridging(self):
        t=np.r_[np.arange(100)/500,1+np.arange(100)/500]
        q=np.repeat(t[:,None],4,axis=1);flags=np.full(q.shape,8,np.uint16)
        emg_time=np.arange(0,2.5,.0005)
        values,_,relative,_=aligned_velocity(t,q,flags,emg_time,dict(offset_s=.1,clock_scale=2.),
            dict(sample_rate_hz=500.,window_samples=51,polyorder=3))
        finite=np.isfinite(values)
        np.testing.assert_allclose(values[finite],.5,atol=1e-6)
        self.assertTrue(np.isnan(values[(emg_time>.4)&(emg_time<2.2)]).all())
        self.assertFalse(relative[finite].any())

    def test_velocity_model_units_zero_baseline_and_roundtrip(self):
        rng=np.random.default_rng(35);x=rng.normal(size=(60,3));y=rng.normal(size=(60,4))+3
        model=RidgeDecoder.fit(x,y,np.repeat(['a','b'],30),.1,'velocity')
        np.testing.assert_array_equal(model.baseline_rad,np.zeros(4))
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.npz';model.save(path,['a','b','c'],Q_NAMES[3:])
            with np.load(path,allow_pickle=False) as z:
                self.assertEqual(z['velocity_unit'].item(),'rad/s')
                self.assertNotIn('angle_unit',z.files)
            restored=RidgeDecoder.load(path)
            self.assertEqual(restored.target,'velocity')
            np.testing.assert_array_equal(restored.predict(x),model.predict(x))
        metrics=regression_metrics(np.arange(10.),np.arange(10.)+2,'velocity')
        self.assertEqual(metrics['rmse_deg_s'],2.)
        self.assertNotIn('rmse_deg',metrics)

    def test_prefix_features_match_direct_window_calculation(self):
        signal=np.random.default_rng(42).normal(size=(1200,10))
        starts=np.array([0,200,800])
        expected=[]
        for start in starts:
            x=signal[start:start+400]
            expected.append(np.r_[np.sqrt(np.mean(x*x,axis=0)),np.mean(abs(x),axis=0),np.sum(abs(np.diff(x,axis=0)),axis=0)])
        np.testing.assert_allclose(extract_features(signal,starts,400),expected,atol=1e-10,rtol=1e-12)

    def test_invalid_samples_do_not_poison_later_features(self):
        signal=np.ones((1000,10));signal[20]=np.nan
        features=extract_features(signal,np.array([400]),400)
        np.testing.assert_array_equal(features[0],np.r_[np.ones(20),np.zeros(10)])
        with self.assertRaises(ValueError):extract_features(signal,np.array([0]),400)

    def test_selected_features_all_subsets_and_orders(self):
        signal=np.array([[1.,-2.],[-3.,4.],[5.,-6.],[7.,8.]])
        starts=np.array([0,1])
        blocks={
            'RMS':np.array([np.sqrt(np.mean(signal[s:s+3]**2,axis=0)) for s in starts]),
            'MAV':np.array([np.mean(abs(signal[s:s+3]),axis=0) for s in starts]),
            'WL':np.array([np.sum(abs(np.diff(signal[s:s+3],axis=0)),axis=0) for s in starts])}
        for count in (1,2,3):
            for selected in permutations(blocks,count):
                with self.subTest(selected=selected):
                    np.testing.assert_allclose(extract_features(signal,starts,3,selected),
                                               np.column_stack([blocks[k] for k in selected]))
                    self.assertEqual(feature_names(['a','b'],selected),
                                     [f'{k}_{c}' for k in selected for c in ['a','b']])

    def test_feature_config_defaults_selection_and_invalid_names(self):
        config=json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        config.pop('features',None)
        validate_config(config)
        self.assertEqual(config['features'],['RMS','MAV','WL'])
        config['features']=['WL','RMS']
        validate_config(config)
        self.assertEqual(config['features'],['WL','RMS'])
        for invalid in ([],['RMS','RMS'],['VAR'],['rms'],'RMS',[1]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_config(dict(config,features=invalid))

    def test_window_edge_mask_and_label_endpoint(self):
        signal=np.ones((1200,10));edge=np.ones(1200,bool);q=np.ones((1200,4))
        plan=window_plan(signal,edge,q,400,20)
        self.assertEqual(len(plan['starts']),41)
        np.testing.assert_array_equal(plan['labels'],np.arange(399,1200,20))
        edge[401]=False
        q[399]=np.nan
        signal[999]=np.nan
        plan=window_plan(signal,edge,q,400,20)
        expected=[edge[s:s+400].all() and np.isfinite(signal[s:s+400]).all() and np.isfinite(q[s+399]).all()
                  for s in plan['starts']]
        np.testing.assert_array_equal(plan['keep'],expected)

    def test_weighted_solver_matches_independent_augmented_least_squares(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(100,5));y=rng.normal(size=(100,4))+7
        groups=np.array(['a']*10+['b']*90);weights=trial_weights(groups);lam=.01
        self.assertAlmostEqual(weights[:10].sum(),.5)
        self.assertAlmostEqual(weights[10:].sum(),.5)
        design=np.column_stack([x,np.ones(len(x))])*np.sqrt(weights[:,None])
        penalty=np.column_stack([np.sqrt(lam)*np.eye(5),np.zeros(5)])
        augmented=np.vstack([design,penalty]);labels=np.vstack([y*np.sqrt(weights[:,None]),np.zeros((5,4))])
        independent=np.linalg.lstsq(augmented,labels,rcond=None)[0]
        coefficient,intercept=weighted_ridge(x,y,weights,lam)
        np.testing.assert_allclose(coefficient,independent[:-1],atol=1e-11)
        np.testing.assert_allclose(intercept,independent[-1],atol=1e-11)

    def test_duplicating_one_trial_does_not_change_its_total_weight(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(30,3));y=rng.normal(size=(30,4))
        groups=np.array(['a']*10+['b']*20)
        first=weighted_ridge(x,y,trial_weights(groups),.1)
        second=weighted_ridge(np.vstack([x,x[:10]]),np.vstack([y,y[:10]]),
                              trial_weights(np.r_[groups,groups[:10]]),.1)
        for a,b in zip(first,second):np.testing.assert_allclose(a,b,atol=1e-12)

    def test_scaling_model_roundtrip_and_no_test_statistic_fit(self):
        rng=np.random.default_rng(10);x=rng.normal(size=(40,5));x[:,0]=3
        y=rng.normal(size=(40,4));groups=np.repeat(['a','b'],20)
        model=RidgeDecoder.fit(x,y,groups,.1)
        self.assertTrue(model.x_scaler.constant[0])
        self.assertEqual(model.x_scaler.scale[0],1)
        mean=model.x_scaler.mean.copy()
        model.predict(np.full((10,5),1e6))
        np.testing.assert_array_equal(mean,model.x_scaler.mean)
        with TemporaryDirectory() as folder:
            p=Path(folder)/'model.npz';model.save(p,[str(i) for i in range(5)],Q_NAMES[3:])
            restored=RidgeDecoder.load(p)
            np.testing.assert_array_equal(restored.predict(x),model.predict(x))
        np.testing.assert_allclose(model.y_scaler.inverse(model.y_scaler.transform(y)),y,atol=1e-14)

    def test_validation_score_is_trial_equal_not_window_pooled(self):
        model=SimpleNamespace(y_scaler=SimpleNamespace(scale=np.ones(4)),
                              predict=lambda x:np.repeat(x[:,:1],4,axis=1))
        trials=[SimpleNamespace(x=np.full((1,1),10.),y=np.zeros((1,4))),
                SimpleNamespace(x=np.zeros((9,1)),y=np.zeros((9,4)))]
        score,angles=validation_score(trials,model)
        self.assertEqual(score,5.)
        self.assertEqual(angles,[5.]*4)

    def test_metrics_preserve_bias_negative_r2_and_undefined_correlation(self):
        truth=np.arange(10.)
        metrics=regression_metrics(truth,truth+3)
        self.assertEqual(metrics['rmse_deg'],3)
        self.assertAlmostEqual(metrics['r2'],1-90/82.5)
        self.assertAlmostEqual(metrics['pearson'],1)
        constant=regression_metrics(np.ones(10),np.ones(10)*2)
        self.assertIsNone(constant['r2']);self.assertIsNone(constant['pearson'])

    def test_trial_leakage_is_rejected_before_fitting(self):
        trial=SimpleNamespace(key='same')
        with self.assertRaisesRegex(ValueError,'leakage'):select_model([trial],[trial],[.1])


class DecoderDataTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config=json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        self.config['subject']=2
        for key in ('visualization_tasks','cohort_selection','target_options'):
            self.config.pop(key,None)
        self.config['cohort']=[dict(task=13,train=46,validation=47,test=48)]
        self.config['emg_root']=str(self.root/'emg/v002_hu2018_with_rest')
        self.config['reconstruction_root']=str(self.root/'native/v002_anchored7')
        self.directory=Path(self.config['reconstruction_root'])/'subj_002/trials/trial_046'
        self.directory.mkdir(parents=True)
        self.emg_path=Path(self.config['emg_root'])/'subj_002/trial_046/emg_preprocessed.npz'
        self.emg_path.parent.mkdir(parents=True)
        self.raw_emg=self.root/'raw/subj_002/EMG/trial_046.mat'
        motion=self.root/'raw/subj_002/MoCap/trial_046.mat'
        for p in [self.raw_emg,motion]:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(p.parent.name.encode())
        time=np.arange(1200)*.0005
        self.signal=np.random.default_rng(21).normal(size=(1200,10))*np.arange(1,11)
        channels=self.config['channels'][::-1]
        np.savez(self.emg_path,t=time,emg_bandpass=self.signal[:,::-1],emg_envelope=np.ones_like(self.signal),
            emg_normalized=np.ones_like(self.signal),edge_valid=np.ones(1200,bool),
            channel_names=np.array([c['name'] for c in channels]),
            bipolar_indices_1based=np.array([c['bipolar_index_1based'] for c in channels]),
            channel_quality_flag=np.zeros(10,np.uint16),sample_rate_hz=2000.,amplitude_unit='uV',time_unit='s',
            normalization_scope='fixture',subject_id=2,trial_id=46,task_id=13,version='v002_hu2018_with_rest',
            source=str(self.raw_emg),source_sha256=sha256(self.raw_emg))
        (self.emg_path.parent/'report.json').write_text(json.dumps(dict(output_sha256=sha256(self.emg_path))),encoding='utf-8')
        (Path(self.config['emg_root'])/'manifest.json').write_text(json.dumps(dict(status='complete')),encoding='utf-8')
        model=dict(schema=SCHEMA,subject='subj_002',calibration_trial_ids=[72])
        (self.directory.parents[1]/'model.json').write_text(json.dumps(model),encoding='utf-8')
        t=np.arange(301)*.002;q=np.repeat(t[:,None],7,axis=1)
        flags=np.full(q.shape,8,np.uint16)
        np.savez(self.directory/'reconstruction.npz',t=t,q=q,flags=flags,q_names=Q_NAMES,
            schema=SCHEMA,angle_unit='rad',time_unit='s')
        sync=dict(status='duration_validated_pulse_candidate',offset_s=0.,clock_scale=1.,
            emg_source_sha256=sha256(self.raw_emg),angle_policy='finite_angles_v1')
        self.label=self.directory/'emg_aligned_native.npz'
        np.savez(self.label,**aligned_angles(t,q,flags,time,sync))
        sync['aligned_npz_sha256']=sha256(self.label)
        self.report_path=self.directory/'report.json'
        self.report_path.write_text(json.dumps(dict(schema=SCHEMA,model_hash=canonical_hash(model),role='evaluation',
            job=dict(task=13,trial=46,repeat=1),source=str(motion),source_sha256=sha256(motion),
            fingerprint='fixture',sync=sync)),encoding='utf-8')

    def test_name_mapping_and_quality_rejected_angles_are_retained(self):
        tracker=SourceTracker()
        trial=load_trial(self.config,self.config['cohort'][0],'train',tracker)
        self.assertEqual(len(trial.x),41)
        self.assertFalse(trial.relative_valid.any())
        np.testing.assert_allclose(trial.x,extract_features(self.signal,trial.start_indices,400),atol=1e-10)
        tracker.verify()

    def test_velocity_adapter_uses_native_derivative_without_quality_filter(self):
        self.config.update(target='velocity',derivative=dict(sample_rate_hz=500.,window_samples=51,polyorder=3))
        tracker=SourceTracker()
        trial=load_trial(self.config,self.config['cohort'][0],'train',tracker)
        np.testing.assert_allclose(trial.y,1.,atol=1e-6)
        self.assertTrue(len(trial.y)>0)
        self.assertFalse(trial.relative_valid.any())
        self.assertEqual(trial.metadata['target_unit'],'rad/s')
        self.assertTrue((trial.time <= .55).all())
        tracker.verify()

    def test_unused_envelope_normalization_does_not_change_features(self):
        first=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker())
        with np.load(self.emg_path,allow_pickle=False) as z:values={k:z[k] for k in z.files}
        values['emg_normalized']*=1e9;values['emg_envelope']*=13
        np.savez(self.emg_path,**values)
        (self.emg_path.parent/'report.json').write_text(json.dumps(dict(output_sha256=sha256(self.emg_path))))
        second=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker())
        np.testing.assert_array_equal(first.x,second.x)

    def test_clock_mismatch_rejected_even_with_valid_hash(self):
        with np.load(self.label,allow_pickle=False) as z:values={k:z[k] for k in z.files}
        values['t']+=.0001;np.savez(self.label,**values)
        report=json.loads(self.report_path.read_text());report['sync']['aligned_npz_sha256']=sha256(self.label)
        self.report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError,'clock'):
            load_trial(self.config,self.config['cohort'][0],'train',SourceTracker())

    def test_split_duplicate_rejected(self):
        self.config['cohort'][0]['test']=46
        with self.assertRaisesRegex(ValueError,'Duplicate trial'):validate_config(self.config)

    def test_source_mutation_is_detected(self):
        tracker=SourceTracker();load_trial(self.config,self.config['cohort'][0],'train',tracker)
        self.raw_emg.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):tracker.verify()


if __name__ == '__main__':
    unittest.main()
