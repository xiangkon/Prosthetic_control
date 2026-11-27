"""Six-feature definitions, legacy three-feature compatibility and full routing."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import SourceTracker
from src.motion_decoding.feature_sequence import build_sequences,FeatureSequenceWindows
from src.motion_decoding.models.feature_cnn_lstm import FeatureCNNLSTMAngle
from src.motion_decoding.neural_pipeline import load_models,validate_neural_config,train_and_evaluate
from src.motion_decoding.neural_training import cpu_state,fit_network

ROOT=Path(__file__).parents[1]
FEATURES=['RMS','MAV','WL','DLD','RSM4','WAMP']
PARAMETERS={'DLD':{'epsilon':1e-12},'RSM4':{'power_lambda':None},'WAMP':{'threshold':5.}}
torch.set_num_threads(1)


def config():return load_config(ROOT/'configs/motion_decoding/experiments/input_representation/features6/cnn_lstm.json')


def synthetic(key,seed):
    rng=np.random.default_rng(seed);signal=rng.normal(size=(1100,10))*20
    time=np.arange(1100)/2000;target=rng.normal(size=(1100,4))
    plan,frames,indices=build_sequences(signal,np.ones(1100,bool),target,time,400,20,20,FEATURES,PARAMETERS)
    labels=plan['labels'][plan['keep']]
    return SimpleNamespace(key=key,x=np.empty((len(labels),0)),y=target[labels],groups=np.repeat(key,len(labels)),
        feature_frames=frames,sequence_indices=indices,start_indices=plan['starts'][plan['keep']],
        label_indices=labels,time=time[labels],time_relative=time[labels],signal=None)


class SixFeatureTests(unittest.TestCase):
    def test_all_six_features_against_independent_formulas(self):
        rng=np.random.default_rng(10);signal=rng.normal(size=(1100,10))*20
        time=np.arange(1100)/2000;target=np.ones((1100,4));edge=np.ones(1100,bool)
        plan,frames,indices=build_sequences(signal,edge,target,time,400,20,20,FEATURES,PARAMETERS)
        old,three,old_indices=build_sequences(signal,edge,target,time,400,20,20)
        np.testing.assert_array_equal(plan['keep'],old['keep']);np.testing.assert_array_equal(indices,old_indices)
        np.testing.assert_array_equal(frames[:,:30],three)
        x=signal[:400];difference=np.diff(x,axis=0)
        expected=np.concatenate([np.sqrt(np.mean(x*x,axis=0)),np.mean(abs(x),axis=0),
            np.sum(abs(difference),axis=0),np.exp(np.mean(np.log(np.maximum(abs(difference),1e-12)),axis=0)),
            np.linalg.norm(np.diff(x,n=2,axis=0),axis=0),np.sum(abs(difference)>5.,axis=0)])
        np.testing.assert_allclose(frames[0],expected,rtol=1e-12,atol=1e-10)
        r=synthetic('six',1);tensor,_,_=FeatureSequenceWindows([r])[0]
        self.assertEqual(tuple(tensor.shape),(6,10,20))
        np.testing.assert_array_equal(tensor.numpy().transpose(2,0,1).reshape(20,60),r.feature_frames[r.sequence_indices[0]].astype(np.float32))

    def test_explicit_parameters_and_same_data_training_protocol(self):
        settings=config();validate_neural_config(settings)
        three=load_config(ROOT/'configs/motion_decoding/experiments/input_representation/features/cnn_lstm.json')
        for key in ['cohort','channels','targets','network','training','sequence_length','window_ms','step_ms','reference_window_counts']:
            self.assertEqual(settings[key],three[key])
        self.assertEqual(settings['feature_parameters'],PARAMETERS)
        invalid=copy.deepcopy(settings);invalid['feature_parameters'].pop('WAMP')
        with self.assertRaises(ValueError):validate_neural_config(invalid)
        invalid=copy.deepcopy(settings);invalid['feature_parameters']['WAMP']['threshold']=-1
        with self.assertRaises(ValueError):validate_neural_config(invalid)

    def test_three_feature_predictions_unchanged(self):
        # Keep the original three-map forward equation as an independent reference.
        torch.manual_seed(72);model=FeatureCNNLSTMAngle(np.zeros(30),np.ones(30),np.zeros(4),np.ones(4)).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),181092)
        x=torch.randn(2,3,10,20)
        with torch.inference_mode():
            z=(x-model.x_mean.view(1,3,10,1))/model.x_scale.view(1,3,10,1)
            z=model.pool(F.relu(model.conv1(F.pad(z,(5,6,0,0)))))
            z=model.pool(F.relu(model.conv2(F.pad(z,(5,6,0,0)))))
            sequence,_=model.lstm(z.permute(0,3,1,2).contiguous().flatten(2))
            expected=model.output(F.relu(model.hidden(model.dropout(sequence[:,-1]))))*model.y_scale+model.y_mean
            torch.testing.assert_close(model(x),expected,rtol=0,atol=0)

    def test_six_feature_checkpoint_and_parameter_count(self):
        settings=config()
        model=FeatureCNNLSTMAngle(np.zeros(60),np.ones(60),np.zeros(4),np.ones(4)).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),182244)
        x=torch.randn(2,6,10,20)
        self.assertEqual(tuple(model.temporal_features(x).shape),(2,5,320))
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            torch.save(dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',config=settings,seeds=[42],
                label_names=settings['targets'],state_dicts={'42':cpu_state(model)}),path)
            loaded,payload=load_models(path)
            self.assertEqual(payload['config']['feature_parameters'],PARAMETERS)
            with torch.inference_mode():torch.testing.assert_close(model(x),loaded[42](x),rtol=0,atol=0)

    def test_pipeline_uses_sixty_features_and_freezes_before_test(self):
        settings=config();settings.pop('cohort_selection');settings.pop('reference_window_counts',None)
        settings['channel_masking']={'mode':'standardized_zero','channels':['PRNT','FCR','FCU','ECR','ECU']}
        records=[]
        for row in settings['cohort']:
            for repeat,split in enumerate(['train','validation','test'],1):
                r=synthetic(f'trial_{row[split]}',row[split]);r.task=row['task'];r.subject=1
                r.trial=row[split];r.repeat=repeat;r.split=split;r.description='synthetic six features'
                r.flags=np.zeros(r.y.shape,np.uint16);r.relative_valid=np.ones(r.y.shape,bool);r.metadata={}
                records.append(r)
        seen=[];calls=[]
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            def load(cfg,splits,tracker,representation):
                self.assertEqual(representation,'feature_sequence');calls.append(tuple(splits))
                if 'test' in splits:self.assertTrue((folder/'model.pt').is_file())
                return [r for r in records if r.split in splits]
            def tiny_fit(a,b,hyper,*args,**kwargs):
                self.assertTrue(all(r.feature_frames.shape[1]==60 for r in a+b));seen.append(kwargs['input_representation'])
                return fit_network(a,b,{**hyper,'max_epochs':1},*args,**kwargs)
            with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                 patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                 patch('torch.cuda.is_available',return_value=False):
                train_and_evaluate(settings,folder,SourceTracker())
            self.assertEqual(calls,[('train','validation'),('test',)])
            self.assertEqual(seen,['feature_sequence']*9)
            models,_=load_models(folder/'model.pt')
            self.assertTrue(all(m.feature_count==6 for m in models.values()))
            self.assertTrue(all(m.masked_indices==(5,6,7,8,9) for m in models.values()))
            text=(folder/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('[B,6,10,20]',text);self.assertIn('threshold',text);self.assertIn('390 ms',text)
            self.assertEqual(len([p for p in folder.iterdir() if p.is_file()]),7)

    def test_mask_removes_all_feature_maps_after_standardization(self):
        torch.manual_seed(18)
        model=FeatureCNNLSTMAngle(np.arange(60),np.arange(60)+1,np.zeros(4),np.ones(4),
                                 masked_indices=[0,4,9]).eval()
        reference=FeatureCNNLSTMAngle(np.arange(60),np.arange(60)+1,np.zeros(4),np.ones(4)).eval()
        reference.load_state_dict(model.state_dict(),strict=True)
        x=torch.randn(2,6,10,20)
        changed=x.clone();changed[:,:,[0,4,9],:]=123456.
        filled=x.clone()
        filled[:,:,[0,4,9],:]=model.x_mean.view(6,10)[None,:,[0,4,9],None]
        with torch.inference_mode():
            torch.testing.assert_close(model(x),model(changed),rtol=0,atol=0)
            torch.testing.assert_close(model(x),reference(filled),rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()),182244)
