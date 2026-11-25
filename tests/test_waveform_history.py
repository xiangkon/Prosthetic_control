"""390ms waveform support, legacy compatibility and full training routing."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import SourceTracker,load_trial
from src.motion_decoding.models.cnn_lstm import CNNLSTMAngle,IndependentCNNLSTM
from src.motion_decoding.neural_pipeline import load_models,validate_neural_config,train_and_evaluate
from src.motion_decoding.neural_training import fit_network,cpu_state,predict_trials
from src.motion_decoding.waveform import fit_scalers,WaveformWindows
from tests.test_motion_decoding import DecoderDataTests

ROOT=Path(__file__).parents[1]
torch.set_num_threads(1)


def config():return load_config(ROOT/'configs/motion_decoding/experiments/input_history/ms390/cnn_lstm.json')


class WaveformHistoryTests(unittest.TestCase):
    def model(self,window=400,outputs=4):
        torch.manual_seed(17)
        return CNNLSTMAngle(np.zeros(10),np.ones(10),np.zeros(outputs),np.ones(outputs),window_samples=window).eval()

    def test_architecture_weights_and_parameter_count_are_identical(self):
        short,long=self.model(),self.model(780)
        self.assertEqual(sum(p.numel() for p in short.parameters()),sum(p.numel() for p in long.parameters()))
        for key,value in short.state_dict().items():torch.testing.assert_close(value,long.state_dict()[key],atol=0,rtol=0)
        with torch.inference_mode():
            self.assertEqual(tuple(long.temporal_features(torch.randn(2,1,10,780)).shape),(2,195,320))
            self.assertEqual(tuple(long(torch.randn(2,1,10,780)).shape),(2,4))
        with self.assertRaises(ValueError):long(torch.randn(1,1,10,400))

    def test_config_and_checkpoint_restore_window(self):
        settings=config();validate_neural_config(settings)
        base=load_config(ROOT/'configs/motion_decoding/main/cnn_lstm.json')
        for key in ['subject','cohort','channels','targets','network','training']:
            self.assertEqual(settings[key],base[key])
        self.assertEqual(base['window_ms'],200)
        self.assertNotIn('channel_masking',settings)
        for mode in ['joint','independent']:
            model=self.model(780) if mode=='joint' else IndependentCNNLSTM([self.model(780,1) for _ in range(4)]).eval()
            saved=copy.deepcopy(settings);saved['decoding_mode']=mode
            with TemporaryDirectory() as folder:
                path=Path(folder)/'model.pt'
                torch.save(dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',config=saved,seeds=[42],
                    label_names=settings['targets'],state_dicts={'42':cpu_state(model)}),path)
                restored,_=load_models(path)
                self.assertEqual(restored[42].window_samples,780)
                x=torch.randn(2,1,10,780)
                with torch.inference_mode():torch.testing.assert_close(restored[42](x),model(x),rtol=0,atol=0)

    def test_scaler_and_prediction_dataset_use_all_780_samples(self):
        signal=np.repeat(np.arange(1000,dtype=np.float32)[:,None],10,axis=1)
        trial=SimpleNamespace(key='long',signal=signal,start_indices=np.array([0]),y=np.ones((1,4)),groups=np.array(['long']))
        xs,_,_,count=fit_scalers([trial],780)
        self.assertEqual(count,780)
        np.testing.assert_array_equal(xs.mean,np.repeat(389.5,10))
        self.assertEqual(tuple(WaveformWindows([trial],780)[0][0].shape),(1,10,780))
        self.assertEqual(predict_trials(self.model(780),[trial],8,torch.device('cpu'))['long'].shape,(1,4))

    def test_pipeline_propagates_window_through_cv_refit_and_reload(self):
        settings=config();settings.pop('cohort_selection');settings['reference_window_counts']=dict(train=18,validation=18,test=18)
        records=[];rng=np.random.default_rng(33)
        for row in settings['cohort']:
            for repeat,split in enumerate(['train','validation','test'],1):
                key=f'trial_{row[split]}';starts=np.array([0,20,40]);times=(starts+779)/2000
                records.append(SimpleNamespace(key=key,subject=1,task=row['task'],trial=row[split],repeat=repeat,
                    split=split,description='synthetic 390ms',x=np.empty((3,0)),signal=rng.normal(size=(1000,10)).astype(np.float32),
                    y=rng.normal(size=(3,4)),groups=np.repeat(key,3),start_indices=starts,label_indices=starts+779,
                    time=times,time_relative=times,flags=np.zeros((3,4),np.uint16),relative_valid=np.ones((3,4),bool),metadata={}))
        seen=[];calls=[]
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            def load(cfg,splits,tracker,representation):
                self.assertEqual(representation,'waveform');calls.append(tuple(splits))
                if 'test' in splits:self.assertTrue((folder/'model.pt').is_file())
                return [r for r in records if r.split in splits]
            def tiny_fit(a,b,hyper,*args,**kwargs):
                seen.append(kwargs['window_samples'])
                return fit_network(a,b,{**hyper,'max_epochs':1},*args,**kwargs)
            with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                 patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                 patch('torch.cuda.is_available',return_value=False):
                train_and_evaluate(settings,folder,SourceTracker())
            self.assertEqual(seen,[780]*9)
            self.assertEqual(calls,[('train','validation'),('test',)])
            models,_=load_models(folder/'model.pt')
            self.assertTrue(all(m.window_samples==780 for m in models.values()))
            text=(folder/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('390 ms窗口',text);self.assertIn('[B,1,10,780]',text)
            self.assertEqual(len([p for p in folder.iterdir() if p.is_file()]),7)


class LongWaveformAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_label_clock_and_tensor_support(self):
        self.config.update(model='cnn_lstm',window_ms=390.,input_representation='waveform')
        self.config.pop('features',None)
        trial=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker(),'waveform')
        np.testing.assert_array_equal(trial.label_indices,trial.start_indices+779)
        self.assertEqual(tuple(WaveformWindows([trial],780)[0][0].shape),(1,10,780))
        self.assertTrue(np.isfinite(trial.y).all())
        self.assertFalse(trial.relative_valid.any())
