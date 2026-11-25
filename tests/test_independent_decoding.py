"""Independent target selection, complete networks, serialization and shared pipeline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch

from src.motion_decoding.data import SourceTracker,load_trial,validate_config
from src.motion_decoding.decoding import project_trials
from src.motion_decoding.models.ridge import RidgeDecoder
from src.motion_decoding.models.cnn_lstm import CNNLSTMAngle,IndependentCNNLSTM
from src.motion_decoding.pipeline import train_and_evaluate as train_ridge,select_model
from src.motion_decoding.neural_pipeline import train_and_evaluate as train_neural,load_models,write_report
from src.motion_decoding.neural_training import fit_network
from tests.test_motion_decoding import DecoderDataTests

PROJECT=Path(__file__).parents[1]


def config(model,target='angle'):
    from src.motion_decoding.configuration import load_config
    result=load_config(PROJECT/f'configs/motion_decoding/main/{model}.json',target)
    result['decoding_mode']='independent'
    return result


def records_for(settings,columns=2):
    result=[]
    for row in settings['cohort']:
        for repeat,split in enumerate(('train','validation','test'),1):
            rng=np.random.default_rng(row['task']*10+repeat)
            starts=np.array([0,20,400])
            result.append(SimpleNamespace(key=f'subj_002/trial_{row[split]:03d}',subject=2,task=row['task'],
                trial=row[split],repeat=repeat,split=split,description='synthetic independent',
                signal=rng.normal(size=(800,10)).astype(np.float32),x=rng.normal(size=(3,2)),
                y=rng.normal(size=(3,columns))+.2,time=np.arange(3)*.01+.2,time_relative=np.arange(3)*.01+.2,
                start_indices=starts,label_indices=starts+399,groups=np.repeat(f'trial_{row[split]}',3),
                flags=np.zeros((3,columns),np.uint16),relative_valid=np.ones((3,columns),bool),metadata={}))
    return result


class TargetAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_single_target_data_and_config_order(self):
        self.config['targets']=['WR_RD_FUNC']
        self.config['decoding_mode']='independent'
        validate_config(self.config)
        record=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker())
        self.assertEqual(record.y.shape,(41,1))
        self.assertEqual(record.flags.shape,(41,1))
        self.config['targets']=['WR_RD_FUNC','WR_RD_FUNC']
        with self.assertRaises(ValueError):validate_config(self.config)


class IndependentTests(unittest.TestCase):
    def test_single_target_report_keeps_undefined_r2(self):
        settings=config('cnn_lstm');settings['targets']=['WR_FE_FUNC']
        values=dict(rmse_deg=1.,mae_deg=1.,bias_deg=0.,r2=None,pearson=None)
        summary={method:{'WR_FE_FUNC':values} for method in ('cnn_lstm','mean_baseline')}
        manifest=dict(parameters=180225,software=dict(device='CPU'),counts=dict(train=1,validation=1,test=1),
            final_epochs={'WR_FE_FUNC':1},cross_validation=[],timing=dict(total_s=1,single_window_inference_ms=1))
        with TemporaryDirectory() as folder:
            write_report(settings,Path(folder),manifest,summary,summary,{'42':summary})
            text=(Path(folder)/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('不可定义',text)
            self.assertIn('1自由度',text)

    def test_ridge_columns_match_separate_fits_and_load_legacy(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(30,4));y=rng.normal(size=(30,2));groups=np.repeat('a',30)
        model=RidgeDecoder.fit_independent(x,y,groups,[.01,100.])
        for j,regularization in enumerate((.01,100.)):
            separate=RidgeDecoder.fit(x,y[:,j:j+1],groups,regularization)
            np.testing.assert_allclose(model.predict(x)[:,j:j+1],separate.predict(x),atol=1e-12)
            np.testing.assert_allclose(model.for_target(j).predict(x),model.predict(x)[:,j:j+1],rtol=1e-12,atol=1e-12)
        altered=y.copy();altered[:,1]*=100
        other=RidgeDecoder.fit_independent(x,altered,groups,[.01,100.])
        np.testing.assert_array_equal(model.predict(x)[:,0],other.predict(x)[:,0])
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.npz';model.save(path,list('abcd'),['EL_FE_FUNC','WR_RD_FUNC'])
            loaded=RidgeDecoder.load(path)
            self.assertEqual(loaded.decoding_mode,'independent')
            np.testing.assert_array_equal(loaded.predict(x),model.predict(x))

    def test_neural_networks_share_no_weights_or_recurrent_state(self):
        parts=[CNNLSTMAngle(np.zeros(10),np.ones(10),[j],[1.],dropout=.4) for j in range(4)]
        wrapper=IndependentCNNLSTM(parts).eval()
        pointers=[{p.data_ptr() for p in model.parameters()} for model in parts]
        self.assertTrue(all(not (pointers[i]&pointers[j]) for i in range(4) for j in range(i)))
        x=torch.randn(2,1,10,400)
        with torch.inference_mode():
            expected=wrapper(x).clone()
            for parameter in parts[1].parameters():parameter.add_(1.)
            torch.testing.assert_close(wrapper(x)[:,0],expected[:,0],rtol=0,atol=0)
        self.assertEqual(wrapper(x).shape,(2,4))
        torch.testing.assert_close(wrapper.for_target(0)(x),wrapper(x)[:,0:1])

    def test_both_pipelines_select_and_freeze_all_targets_before_test(self):
        torch.set_num_threads(1)
        for family,target in (('ridge','angle'),('ridge','velocity'),('cnn_lstm','angle'),('cnn_lstm','velocity')):
            with self.subTest(family=family,target=target),TemporaryDirectory() as folder:
                folder=Path(folder);settings=config(family,target)
                settings['targets']=['WR_RD_FUNC','EL_FE_FUNC']
                settings['reference_window_counts']=dict(train=18,validation=18,test=18)
                settings.pop('cohort_selection',None)
                records=records_for(settings)
                calls=[]
                def load(cfg,splits,tracker,representation='features'):
                    calls.append(tuple(splits))
                    if 'test' in splits:
                        self.assertTrue((folder/('model.pt' if family=='cnn_lstm' else 'model.npz')).is_file())
                    return [r for r in records if r.split in splits]
                def tiny_fit(a,b,hyper,*args,**kwargs):
                    return fit_network(a,b,{**hyper,'max_epochs':1},*args,**kwargs)
                module='src.motion_decoding.neural_pipeline' if family=='cnn_lstm' else 'src.motion_decoding.pipeline'
                with patch(module+'.load_trials',side_effect=load),patch('torch.cuda.is_available',return_value=False):
                    if family=='cnn_lstm':
                        with patch(module+'.fit_network',side_effect=tiny_fit):train_neural(settings,folder,SourceTracker())
                    else:train_ridge(settings,folder,SourceTracker())
                self.assertEqual(calls,[('train','validation'),('test',)])
                manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                if family=='cnn_lstm':
                    models,bundle=load_models(folder/'model.pt')
                    self.assertTrue(all(len(m.models)==2 for m in models.values()))
                    self.assertEqual(set(manifest['final_epochs']),set(settings['targets']))
                    self.assertEqual(len(manifest['cross_validation']),12)
                    self.assertEqual(len(manifest['final_training']),6)
                    for row in manifest['final_training']:
                        self.assertEqual(len(row['y_scale_rad_s' if target=='velocity' else 'y_scale_rad']),1)
                    self.assertEqual(bundle['label_names'],settings['targets'])
                else:
                    self.assertEqual(set(manifest['selected_lambda']),set(settings['targets']))
                    for j,name in enumerate(settings['targets']):
                        chosen,_=select_model(project_trials([r for r in records if r.split=='train'],[j]),
                            project_trials([r for r in records if r.split=='validation'],[j]),settings['lambdas'])
                        self.assertEqual(manifest['selected_lambda'][name],chosen)
                with np.load(folder/'test_predictions.npz') as z:
                    self.assertEqual(z['label_names'].tolist(),settings['targets'])
                    key='dq_prediction_rad_s' if target=='velocity' else 'q_prediction_rad'
                    self.assertEqual(z[key].shape,(3,18,2) if family=='cnn_lstm' else (18,2))
                self.assertEqual(len([p for p in folder.iterdir() if p.is_file()]),7)
                self.assertEqual(len(list((folder/'figures').glob('*.png'))),13)


if __name__=='__main__':unittest.main()
