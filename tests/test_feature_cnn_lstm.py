"""Feature semantics, temporal support, scalers, checkpoint and training routing."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import SourceTracker,load_trial
from src.motion_decoding.feature_sequence import build_sequences,FeatureSequenceWindows,fit_scalers
from src.motion_decoding.features import extract_features
from src.motion_decoding.models.feature_cnn_lstm import FeatureCNNLSTMAngle
from src.motion_decoding.neural_pipeline import load_models,validate_neural_config,train_and_evaluate
from src.motion_decoding.neural_training import fit_network,cpu_state
from tests.test_motion_decoding import DecoderDataTests

ROOT=Path(__file__).parents[1]
torch.set_num_threads(1)


def synthetic(key,seed=1):
    rng=np.random.default_rng(seed);signal=rng.normal(size=(1100,10));time=np.arange(len(signal))/2000
    targets=rng.normal(size=(len(signal),4))
    plan,frames,indices=build_sequences(signal,np.ones(len(signal),bool),targets,time,400,20,20)
    labels=plan['labels'][plan['keep']]
    return SimpleNamespace(key=key,x=np.empty((len(labels),0)),y=targets[labels],groups=np.repeat(key,len(labels)),
        feature_frames=frames,sequence_indices=indices,start_indices=plan['starts'][plan['keep']],
        label_indices=labels,time=time[labels],time_relative=time[labels],signal=None)


class FeatureSequenceTests(unittest.TestCase):
    def test_frames_equal_ridge_and_time_order(self):
        rng=np.random.default_rng(9);signal=rng.normal(size=(1200,10));time=np.arange(1200)/2000
        y=np.ones((1200,4));y[399:778]=np.nan
        plan,frames,indices=build_sequences(signal,np.ones(1200,bool),y,time,400,20,20)
        self.assertEqual(plan['labels'][plan['keep']][0],779)
        np.testing.assert_array_equal(indices[0],np.arange(20))
        np.testing.assert_array_equal(frames[:20],extract_features(signal,np.arange(20)*20,400,['RMS','MAV','WL']))
        trial=synthetic('a')
        x,_,_=FeatureSequenceWindows([trial])[0]
        self.assertEqual(tuple(x.shape),(3,10,20))
        np.testing.assert_array_equal(x.numpy().transpose(2,0,1).reshape(20,30),trial.feature_frames[trial.sequence_indices[0]].astype(np.float32))

    def test_history_never_crosses_invalid_input_or_clock_gap(self):
        signal=np.ones((2200,10));time=np.arange(2200)/2000;target=np.ones((2200,4))
        for kind in ['edge','nan','clock']:
            x=signal.copy();edge=np.ones(2200,bool);t=time.copy()
            if kind=='edge':edge[1000]=False
            elif kind=='nan':x[1000,0]=np.nan
            else:t[1000:]+=.1
            plan,_,_=build_sequences(x,edge,target,t,400,20,20)
            starts=plan['starts'][plan['keep']]-380;stops=plan['stops'][plan['keep']]
            crosses=(starts<1000)&(stops>1000) if kind=='clock' else (starts<=1000)&(stops>1000)
            self.assertFalse(np.any(crosses))

    def test_scaling_uses_training_unique_feature_frames(self):
        trial=synthetic('a');before=copy.deepcopy(trial)
        scaler,_,_,count=fit_scalers([trial])
        unique=np.unique(trial.sequence_indices)
        self.assertEqual(count,len(unique))
        np.testing.assert_allclose(scaler.mean,trial.feature_frames[unique].mean(0))
        # Unused frames and labels outside chosen sequences do not affect fitting.
        trial.feature_frames=np.vstack([trial.feature_frames,np.full((3,30),1e8)])
        other,_,_,_=fit_scalers([trial])
        np.testing.assert_array_equal(scaler.mean,other.mean)
        np.testing.assert_array_equal(before.y,trial.y)

    def test_model_checkpoint_and_time_axis(self):
        config=load_config(ROOT/'configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json')
        validate_neural_config(config)
        model=FeatureCNNLSTMAngle(np.zeros(30),np.ones(30),np.zeros(4),np.ones(4)).eval()
        x=torch.randn(2,3,10,20)
        self.assertEqual(tuple(model.temporal_features(x).shape),(2,5,320))
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            torch.save(dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',config=config,seeds=[42],
                label_names=config['targets'],state_dicts={'42':cpu_state(model)}),path)
            loaded,_=load_models(path)
            with torch.inference_mode():torch.testing.assert_close(model(x),loaded[42](x),atol=0,rtol=0)
        invalid=copy.deepcopy(config);invalid['features']=['MAV','RMS','WL']
        with self.assertRaises(ValueError):validate_neural_config(invalid)

    def test_pipeline_routes_all_fits_and_freezes_before_test(self):
        config=load_config(ROOT/'configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json')
        config.pop('cohort_selection');config.pop('reference_window_counts',None)
        records=[]
        for row in config['cohort']:
            for repeat,split in enumerate(['train','validation','test'],1):
                r=synthetic(f'trial_{row[split]}',row[split]);r.task=row['task'];r.subject=1
                r.trial=row[split];r.repeat=repeat;r.split=split;r.description='synthetic feature sequence'
                r.flags=np.zeros(r.y.shape,np.uint16);r.relative_valid=np.ones(r.y.shape,bool);r.metadata={}
                records.append(r)
        fits=[];calls=[]
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            def load(settings,splits,tracker,representation):
                self.assertEqual(representation,'feature_sequence');calls.append(tuple(splits))
                if 'test' in splits:self.assertTrue((folder/'model.pt').is_file())
                return [r for r in records if r.split in splits]
            def tiny_fit(a,b,settings,*args,**kwargs):
                fits.append(kwargs['input_representation'])
                return fit_network(a,b,{**settings,'max_epochs':1},*args,**kwargs)
            with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                 patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                 patch('torch.cuda.is_available',return_value=False):
                train_and_evaluate(config,folder,SourceTracker())
            self.assertEqual(calls,[('train','validation'),('test',)])
            self.assertEqual(fits,['feature_sequence']*9)
            models,bundle=load_models(folder/'model.pt')
            self.assertTrue(all(m.input_representation=='feature_sequence' for m in models.values()))
            self.assertEqual(len([p for p in folder.iterdir() if p.is_file()]),7)
            self.assertEqual(len(list((folder/'figures').glob('*.png'))),13)
            text=(folder/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('390 ms',text);self.assertIn('[B,3,10,20]',text)


class FeatureAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_adapter_keeps_shared_labels_flags_and_exact_features(self):
        self.config.update(model='cnn_lstm',input_representation='feature_sequence',sequence_length=20,features=['RMS','MAV','WL'])
        trial=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker(),'feature_sequence')
        np.testing.assert_array_equal(trial.feature_frames[trial.sequence_indices[:, -1]],
            extract_features(self.signal,trial.start_indices,400,['RMS','MAV','WL']))
        self.assertEqual(trial.sequence_indices.shape[1],20)
        self.assertTrue(np.isfinite(trial.y).all())
        self.assertFalse(trial.relative_valid.any())
