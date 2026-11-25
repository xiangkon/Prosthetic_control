"""Masked-channel invariance, legacy behavior and end-to-end mask propagation."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import SourceTracker,validate_config
from src.motion_decoding.models.cnn_lstm import CNNLSTMAngle,IndependentCNNLSTM,masked_channel_indices
from src.motion_decoding.neural_pipeline import load_models,train_and_evaluate,validate_neural_config
from src.motion_decoding.neural_training import cpu_state,fit_network
from tests.test_independent_decoding import records_for

ROOT=Path(__file__).parents[1]
torch.set_num_threads(1)


class ChannelMaskingTests(unittest.TestCase):
    def config(self,condition='elbow'):
        return load_config(ROOT/f'configs/motion_decoding/experiments/muscle_removal/{condition}/cnn_lstm.json')

    def model(self,masked=None,outputs=4):
        torch.manual_seed(41)
        return CNNLSTMAngle(np.arange(10)+2,np.arange(10)+1,np.zeros(outputs),
                           np.ones(outputs),masked_indices=masked).eval()

    def test_disabled_mask_matches_legacy_computation_exactly(self):
        model=self.model();empty=self.model([])
        x=torch.randn(3,1,10,400)
        with torch.inference_mode():
            standardized=(x-model.x_mean.view(1,1,10,1))/model.x_scale.view(1,1,10,1)
            z=model.pool(F.relu(model.conv1(F.pad(standardized,(5,6,0,0)))))
            z=model.pool(F.relu(model.conv2(F.pad(z,(5,6,0,0)))))
            sequence,_=model.lstm(z.permute(0,3,1,2).contiguous().flatten(2))
            legacy=model.output(F.relu(model.hidden(model.dropout(sequence[:,-1]))))*model.y_scale+model.y_mean
            torch.testing.assert_close(model(x),legacy,atol=0,rtol=0)
            torch.testing.assert_close(empty(x),legacy,atol=0,rtol=0)
        self.assertEqual(set(model.state_dict()),set(self.model([0,4]).state_dict()))
        self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in self.model([0,4]).parameters()))

    def test_mask_is_after_standardization_and_blocks_input_and_gradient(self):
        model=self.model([0,4]);x=torch.randn(2,1,10,400,requires_grad=True)
        captured=[]
        hook=model.conv1.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
        prediction=model(x);hook.remove()
        self.assertEqual(torch.count_nonzero(captured[0][:,:,[0,4],:]).item(),0)
        torch.testing.assert_close(captured[0][:,:,1,5:405],(x.detach()[:,:,1,:]-3)/2)
        altered=x.detach().clone();altered[:,:,[0,4],:]=10000*torch.randn_like(altered[:,:,[0,4],:])
        with torch.inference_mode():torch.testing.assert_close(model(altered),model(x.detach()),atol=0,rtol=0)
        prediction.sum().backward()
        self.assertEqual(torch.count_nonzero(x.grad[:,:,[0,4],:]).item(),0)
        self.assertGreater(torch.count_nonzero(x.grad[:,:,1,:]).item(),0)

    def test_bundle_restores_joint_and_independent_masks(self):
        config=self.config();indices=masked_channel_indices(config)
        for mode in ['joint','independent']:
            model=self.model(indices) if mode=='joint' else IndependentCNNLSTM([self.model(indices,1) for _ in range(4)]).eval()
            settings=copy.deepcopy(config);settings['decoding_mode']=mode
            with TemporaryDirectory() as folder:
                path=Path(folder)/'model.pt'
                torch.save(dict(schema='tum-cnn-lstm-angle-v1',angle_unit='rad',config=settings,
                    seeds=[42],label_names=config['targets'],state_dicts={'42':cpu_state(model)}),path)
                restored,_=load_models(path)
                x=torch.randn(2,1,10,400)
                with torch.inference_mode():torch.testing.assert_close(restored[42](x),model(x),rtol=0,atol=0)
                parts=restored[42].models if mode=='independent' else [restored[42]]
                self.assertTrue(all(m.masked_indices==tuple(indices) for m in parts))

    def test_config_groups_and_invalid_masks(self):
        base=load_config(ROOT/'configs/motion_decoding/main/cnn_lstm.json')
        self.assertNotIn('channel_masking',base)
        expected={'elbow':['BICl','BICs','TRClg','TRClt','BRD'],
                  'forearm_rotation':['BICl','BICs','PRNT','BRD'],'wrist':['FCR','FCU','ECR','ECU']}
        for condition,removed in expected.items():
            config=self.config(condition);validate_config(config);validate_neural_config(config)
            self.assertEqual(config['channel_masking']['channels'],removed)
            for key in ['channels','cohort','targets','network','training','reference_window_counts']:
                self.assertEqual(config[key],base[key])
        for removed in [['UNKNOWN'],['BICl','BICl'],[1],[c['name'] for c in base['channels']]]:
            config=copy.deepcopy(base);config['channel_masking']=dict(mode='standardized_zero',channels=removed)
            with self.assertRaises(ValueError):validate_neural_config(config)
        config=self.config();config['model']='ridge'
        with self.assertRaises(ValueError):validate_config(config)

    def test_pipeline_uses_mask_in_all_folds_final_fits_and_reload(self):
        config=self.config();config.pop('cohort_selection')
        config['reference_window_counts']=dict(train=18,validation=18,test=18)
        records=records_for(config,4);calls=[];fits=[]
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            def load(settings,splits,tracker,representation='waveform'):
                calls.append(tuple(splits))
                if 'test' in splits:self.assertTrue((folder/'model.pt').is_file())
                return [r for r in records if r.split in splits]
            def tiny_fit(a,b,settings,*args,**kwargs):
                fits.append(kwargs['masked_indices'])
                return fit_network(a,b,{**settings,'max_epochs':1},*args,**kwargs)
            with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                 patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                 patch('torch.cuda.is_available',return_value=False):
                train_and_evaluate(config,folder,SourceTracker())
            self.assertEqual(calls,[('train','validation'),('test',)])
            self.assertEqual(fits,[masked_channel_indices(config)]*9)
            models,bundle=load_models(folder/'model.pt')
            self.assertTrue(all(m.masked_indices==tuple(fits[0]) for m in models.values()))
            self.assertEqual(bundle['config']['channel_masking'],config['channel_masking'])
            manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(all(row['masked_channel_indices']==fits[0] for row in manifest['cross_validation']+manifest['final_training']))
            self.assertIn('标准化后将指定通道置零',(folder/'REPORT.md').read_text(encoding='utf-8'))
