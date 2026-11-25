"""Waveform alignment, unique-sample scaling, recurrent interface and training checks."""
from pathlib import Path
import csv
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.motion_decoding.data import SourceTracker,load_trial
from src.motion_decoding.models.cnn_lstm import CNNLSTMAngle
from src.motion_decoding.waveform import WaveformWindows,fit_scalers
from src.motion_decoding.neural_training import EarlyStopping,fit_network,cpu_state,seed_everything
from src.motion_decoding.neural_pipeline import aggregate_seeds,load_models,train_and_evaluate,validate_neural_config
from tests.test_motion_decoding import DecoderDataTests

torch.set_num_threads(1)


def trial(key,offset=0.,starts=(0,20,400)):
    signal=(np.random.default_rng(len(key)).normal(size=(800,10))+offset).astype(np.float32)
    y=np.random.default_rng(3).normal(size=(len(starts),4))
    return SimpleNamespace(key=key,signal=signal,start_indices=np.array(starts),y=y,groups=np.repeat(key,len(starts)))


class NeuralAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_adapter_uses_waveform_and_keeps_quality_rejected_labels(self):
        self.config['model']='cnn_lstm'
        with patch('src.motion_decoding.data.extract_features',side_effect=AssertionError('No handcrafted features')):
            record=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker(),'waveform')
        np.testing.assert_allclose(record.signal,self.signal,atol=1e-6)
        self.assertEqual(record.x.shape,(41,0))
        self.assertFalse(record.relative_valid.any())
        x,y,_=WaveformWindows([record])[2]
        np.testing.assert_allclose(x.numpy()[0],self.signal[40:440].T,atol=1e-6)
        np.testing.assert_allclose(y.numpy(),record.y[2],atol=1e-6)

    def test_velocity_waveform_adapter_keeps_native_derivatives_and_quality(self):
        self.config.update(model='cnn_lstm',target='velocity',
                           derivative=dict(sample_rate_hz=500.,window_samples=51,polyorder=3))
        tracker=SourceTracker()
        with patch('src.motion_decoding.data.extract_features',side_effect=AssertionError('No handcrafted features')):
            record=load_trial(self.config,self.config['cohort'][0],'train',tracker,'waveform')
        np.testing.assert_allclose(record.y,1.,atol=1e-6)
        self.assertFalse(record.relative_valid.any())
        self.assertEqual(record.metadata['target_unit'],'rad/s')
        self.assertTrue((record.time<=.55).all())
        tracker.verify()


class NeuralTests(unittest.TestCase):
    def test_configurable_dropout_and_legacy_bundle_default(self):
        config=json.loads((Path(__file__).parents[1]/'configs/motion_decoding/main/cnn_lstm.json').read_text())
        config['network']['dropout']=.4
        validate_neural_config(config)
        for invalid in (-.1,1.,float('nan'),float('inf'),True,'0.4'):
            config['network']['dropout']=invalid
            with self.assertRaises(ValueError):validate_neural_config(config)
        model=CNNLSTMAngle(np.zeros(10),np.ones(10),np.zeros(4),np.ones(4),dropout=.4)
        self.assertEqual(model.dropout.p,.4)
        self.assertEqual(model.lstm.dropout,0.)
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            payload=dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',seeds=[42],state_dicts={'42':cpu_state(model)})
            torch.save(payload,path)
            self.assertEqual(load_models(path)[0][42].dropout.p,.2)
            payload['config']=dict(network=dict(dropout=.4))
            torch.save(payload,path)
            self.assertEqual(load_models(path)[0][42].dropout.p,.4)

    def test_scaler_counts_union_once_and_excludes_uncovered_samples(self):
        a=trial('one',starts=(0,20));b=trial('two',offset=4,starts=(100,))
        xs,ys,base,count=fit_scalers([a,b])
        expected=np.concatenate([a.signal[:420],b.signal[100:500]]).astype(float)
        self.assertEqual(count,820)
        np.testing.assert_allclose(xs.mean,expected.mean(0),atol=1e-12)
        np.testing.assert_allclose(xs.scale,expected.std(0),atol=1e-12)
        np.testing.assert_allclose(ys.mean,np.concatenate([a.y,b.y]).mean(0))
        np.testing.assert_allclose(base,(a.y.mean(0)+b.y.mean(0))/2)

    def test_dataset_trial_weights_match_full_objective(self):
        records=[trial('a'),trial('bb',starts=(0,))]
        dataset=WaveformWindows(records)
        weights=np.array([dataset[i][2] for i in range(len(dataset))])
        self.assertAlmostEqual(weights[:3].sum()/len(dataset),.5,places=6)
        self.assertAlmostEqual(weights[3:].sum()/len(dataset),.5,places=6)
        self.assertEqual(tuple(dataset[0][0].shape),(1,10,400))

    def test_network_shapes_parameters_and_rad_output(self):
        model=CNNLSTMAngle(np.zeros(10),np.ones(10),[.1,.2,.3,.4],[1,2,3,4])
        self.assertEqual(sum(p.numel() for p in model.parameters()),180324)
        self.assertEqual(model.dropout.p,.2)
        self.assertEqual(model.lstm.dropout,0.)
        x=torch.randn(2,1,10,400)
        self.assertEqual(tuple(model.temporal_features(x).shape),(2,100,320))
        model.output.weight.data.zero_();model.output.bias.data.zero_();model.eval()
        torch.testing.assert_close(model(x),model.y_mean.repeat(2,1))
        with self.assertRaises(ValueError):model(torch.zeros(2,10,400))

    def test_eval_has_no_cross_window_state_and_is_repeatable(self):
        seed_everything(42)
        model=CNNLSTMAngle(np.zeros(10),np.ones(10),np.zeros(4),np.ones(4)).eval()
        x=torch.randn(2,1,10,400)
        with torch.inference_mode():
            first=model(x)
            model(torch.randn_like(x))
            torch.testing.assert_close(model(x),first,rtol=0,atol=0)
            torch.testing.assert_close(model(x[:1]),first[:1],rtol=1e-5,atol=1e-6)

    def test_early_stop_tracks_actual_best_separately_from_delta(self):
        stopping=EarlyStopping(patience=2,min_delta=.01)
        self.assertEqual(stopping.update(1.,1),(True,False))
        self.assertEqual(stopping.update(.995,2),(True,False))
        self.assertEqual(stopping.update(.994,3),(True,True))
        self.assertEqual(stopping.best_epoch,3)
        with self.assertRaises(ValueError):stopping.update(float('nan'),4)

    def test_neural_roundtrip_and_training_loop(self):
        a,b=trial('fit'),trial('hold',offset=2)
        settings=dict(batch_size=2,learning_rate=.000148,weight_decay=0.,patience=2,min_delta=1e-5,
                      gradient_clip=1.,max_epochs=2)
        model,history,info,_=fit_network([a],[b],settings,42,torch.device('cpu'),'synthetic')
        self.assertEqual(len(history),2)
        self.assertEqual(sum(r['is_best_epoch'] for r in history),1)
        self.assertIn(info['best_epoch'],(1,2))
        with TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            torch.save(dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',seeds=[42],
                            state_dicts={'42':cpu_state(model)}),path)
            restored,_=load_models(path)
            x=torch.randn(2,1,10,400)
            with torch.inference_mode():torch.testing.assert_close(restored[42](x),model(x),atol=0,rtol=0)

    def test_seed_summary_uses_sample_std(self):
        def summary(value):
            return {method:{'q':dict(rmse_deg=value,mae_deg=value,bias_deg=value,r2=value,pearson=value)}
                    for method in ('cnn_lstm','mean_baseline')}
        mean,std=aggregate_seeds({'a':summary(1),'b':summary(2),'c':summary(3)},['q'])
        self.assertEqual(mean['cnn_lstm']['q']['rmse_deg'],2)
        self.assertEqual(std['cnn_lstm']['q']['rmse_deg'],1)

    def test_velocity_pipeline_freezes_before_test_and_exports_speed_units(self):
        from src.motion_decoding.configuration import load_config
        config=load_config(Path(__file__).parents[1]/'configs/motion_decoding/main/cnn_lstm.json','velocity')
        config['network']['dropout']=.4
        config.pop('cohort_selection')
        config['reference_window_counts']=dict(train=18,validation=18,test=18)
        records=[]
        for row in config['cohort']:
            for repeat,split in enumerate(('train','validation','test'),1):
                record=trial(f'subj_001/trial_{row[split]:03d}')
                record.y+=.5
                record.subject=1;record.task=row['task'];record.trial=row[split]
                record.repeat=repeat;record.split=split;record.description='synthetic velocity'
                record.time=np.arange(3)*.01+.2;record.time_relative=record.time.copy()
                record.label_indices=record.start_indices+399
                record.flags=np.full((3,4),8,np.uint16);record.relative_valid=np.zeros((3,4),bool)
                record.metadata=dict(target='velocity',target_unit='rad/s')
                records.append(record)
        with TemporaryDirectory() as folder:
            folder=Path(folder);calls=[]
            def load(config,splits,tracker,representation):
                calls.append(tuple(splits))
                if 'test' in splits:
                    self.assertTrue((folder/'model.pt').is_file())
                    self.assertEqual(len(load_models(folder/'model.pt')[0]),3)
                return [r for r in records if r.split in splits]
            def tiny_fit(a,b,settings,*args,**kwargs):
                return fit_network(a,b,{**settings,'max_epochs':1},*args,**kwargs)
            with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                 patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                 patch('torch.cuda.is_available',return_value=False):
                train_and_evaluate(config,folder,SourceTracker())
            self.assertEqual(calls,[('train','validation'),('test',)])
            self.assertEqual({p.name for p in folder.iterdir() if p.is_file()},
                {'REPORT.md','manifest.json','model.pt','validation_search.csv','test_metrics.csv','metrics_summary.json','test_predictions.npz'})
            self.assertEqual(len(list((folder/'figures').glob('*.png'))),13)
            self.assertTrue((folder/'figures/trial_044_velocity.png').is_file())
            models,bundle=load_models(folder/'model.pt')
            self.assertEqual(bundle['velocity_unit'],'rad/s')
            self.assertEqual(bundle['schema'],'tum-cnn-lstm-velocity-v1')
            torch.testing.assert_close(bundle['baseline_rad_s'],torch.zeros(4,dtype=torch.float64))
            with np.load(folder/'test_predictions.npz') as z:
                self.assertEqual(z['velocity_unit'].item(),'rad/s')
                self.assertEqual(z['dq_prediction_rad_s'].shape,(3,18,4))
                self.assertNotIn('q_reference_rad',z.files)
                np.testing.assert_array_equal(z['dq_baseline_rad_s'],0.)
                np.testing.assert_allclose(z['dq_reference_rad_s'],np.concatenate([r.y for r in records if r.split=='test']))
            with (folder/'test_metrics.csv').open(encoding='utf-8-sig') as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual({r['method'] for r in rows},{'cnn_lstm','zero_baseline'})
            self.assertIn('rmse_deg_s',rows[0]);self.assertNotIn('rmse_deg',rows[0])
            report=(folder/'REPORT.md').read_text(encoding='utf-8')
            for text in ('角速度CNN-LSTM','零速度基线','clock_scale','°/s','rad/s','trial_044_velocity.png'):
                self.assertIn(text,report)
            manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['matches_reference_counts'])
            self.assertEqual(manifest['final_training'][0]['target_unit'],'rad/s')
            self.assertIn('y_mean_rad_s',manifest['final_training'][0])
            self.assertEqual(models[42].output.out_features,4)
            self.assertTrue(all(model.dropout.p==.4 for model in models.values()))
            self.assertTrue(all(row['dropout']==.4 for row in manifest['cross_validation']+manifest['final_training']))
            self.assertIn('Dropout(0.4)',report)


if __name__=='__main__':unittest.main()
