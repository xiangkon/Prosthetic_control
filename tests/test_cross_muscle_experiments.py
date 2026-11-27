"""Cross-DOF retention groups, common masks and preprocessed envelope identity input."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import SourceTracker,load_trial,validate_config
from src.motion_decoding.models.cnn_lstm import masked_channel_indices
from src.motion_decoding.neural_pipeline import validate_neural_config,train_and_evaluate,load_models
from src.motion_decoding.neural_training import fit_network
from src.motion_reconstruction.tum_native.emg_alignment import aligned_angles
from src.motion_reconstruction.tum_native.schema import sha256
from tests.test_motion_decoding import DecoderDataTests
from tests.test_independent_decoding import records_for

ROOT=Path(__file__).parents[1]
BASE=ROOT/'configs/motion_decoding/main/cnn_lstm.json'
CONDITIONS=['elbow_exclusive','elbow_shared','forearm_exclusive','forearm_shared',
            'wrist_exclusive','wrist_shared','elbow_forearm_to_wrist']
NORMALIZED=ROOT/'configs/motion_decoding/experiments/input_representation/preprocessed_normalized/cnn_lstm.json'
torch.set_num_threads(1)


def config(condition):
    return load_config(ROOT/f'configs/motion_decoding/experiments/muscle_transfer/{condition}/cnn_lstm.json')


class CrossMuscleConfigurationTests(unittest.TestCase):
    def test_all_eight_configs_keep_base_protocol_and_exact_sets(self):
        base=load_config(BASE);names=[c['name'] for c in base['channels']]
        expected={
            'elbow_exclusive':({'TRClg','TRClt'},['FA_TWIST_PROXY','WR_FE_FUNC','WR_RD_FUNC']),
            'elbow_shared':({'BICl','BICs','TRClg','TRClt','BRD'},['FA_TWIST_PROXY','WR_FE_FUNC','WR_RD_FUNC']),
            'forearm_exclusive':({'PRNT'},['EL_FE_FUNC','WR_FE_FUNC','WR_RD_FUNC']),
            'forearm_shared':({'BICl','BICs','PRNT','BRD'},['EL_FE_FUNC','WR_FE_FUNC','WR_RD_FUNC']),
            'wrist_exclusive':({'FCR','FCU','ECR','ECU'},['EL_FE_FUNC','FA_TWIST_PROXY']),
            'wrist_shared':({'FCR','FCU','ECR','ECU'},['EL_FE_FUNC','FA_TWIST_PROXY']),
            'elbow_forearm_to_wrist':({'BICl','BICs','TRClg','TRClt','BRD','PRNT'},['WR_FE_FUNC','WR_RD_FUNC'])}
        for condition in CONDITIONS:
            settings=config(condition);validate_config(settings);validate_neural_config(settings)
            retained={names[i] for i in range(10) if i not in masked_channel_indices(settings)}
            self.assertEqual(retained,expected[condition][0]);self.assertEqual(settings['targets'],expected[condition][1])
            self.assertEqual(settings['window_validity_targets'],base['targets'])
            for key in ['subject','channels','cohort','network','training','window_ms','step_ms','reference_window_counts']:
                self.assertEqual(settings[key],base[key])
        normalized=load_config(NORMALIZED);validate_config(normalized);validate_neural_config(normalized)
        self.assertEqual(normalized['emg_signal'],'emg_normalized')
        self.assertEqual(normalized['waveform_input_standardization'],'identity')
        self.assertEqual(normalized['targets'],base['targets']);self.assertNotIn('channel_masking',normalized)
        self.assertEqual(config('wrist_exclusive')['channel_masking'],config('wrist_shared')['channel_masking'])
        self.assertNotIn('emg_signal',base);self.assertNotIn('window_validity_targets',base)

    def test_invalid_input_policies_are_rejected(self):
        settings=load_config(NORMALIZED);settings['waveform_input_standardization']='training_zscore'
        with self.assertRaises(ValueError):validate_neural_config(settings)
        settings=config('elbow_shared');settings['window_validity_targets']=['EL_FE_FUNC']
        with self.assertRaises(ValueError):validate_config(settings)
        settings=config('elbow_shared');settings['target']='velocity'
        with self.assertRaises(ValueError):validate_config(settings)
        settings=load_config(NORMALIZED);settings['model']='ridge'
        with self.assertRaises(ValueError):validate_config(settings)

    def test_joint_two_three_and_normalized_four_output_pipelines(self):
        for label,settings in [('three',config('elbow_exclusive')),('two',config('elbow_forearm_to_wrist')),
                               ('normalized',load_config(NORMALIZED))]:
            with self.subTest(label=label),TemporaryDirectory() as folder:
                folder=Path(folder);settings.pop('cohort_selection')
                settings['reference_window_counts']=dict(train=18,validation=18,test=18)
                count=len(settings['targets']);records=records_for(settings,count)
                if label=='normalized':
                    for r in records:r.signal=np.abs(r.signal)/10
                calls=[];seen=[]
                def load(cfg,splits,tracker,representation):
                    self.assertEqual(representation,'waveform');calls.append(tuple(splits))
                    if 'test' in splits:self.assertTrue((folder/'model.pt').is_file())
                    return [r for r in records if r.split in splits]
                def tiny_fit(a,b,hyper,*args,**kwargs):
                    seen.append(kwargs.get('waveform_input_standardization','training_zscore'))
                    return fit_network(a,b,{**hyper,'max_epochs':1},*args,**kwargs)
                with patch('src.motion_decoding.neural_pipeline.load_trials',side_effect=load), \
                     patch('src.motion_decoding.neural_pipeline.fit_network',side_effect=tiny_fit), \
                     patch('torch.cuda.is_available',return_value=False):
                    train_and_evaluate(settings,folder,SourceTracker())
                self.assertEqual(calls,[('train','validation'),('test',)])
                self.assertEqual(seen,[settings.get('waveform_input_standardization','training_zscore')]*9)
                models,bundle=load_models(folder/'model.pt')
                self.assertTrue(all(len(m.y_mean)==count for m in models.values()))
                self.assertEqual(bundle['label_names'],settings['targets'])
                with np.load(folder/'test_predictions.npz') as z:self.assertEqual(z['q_prediction_rad'].shape,(3,18,count))
                self.assertEqual(len(list((folder/'figures').glob('*.png'))),13)
                self.assertEqual(len([p for p in folder.iterdir() if p.is_file()]),7)
                if label=='normalized':
                    for model in models.values():
                        torch.testing.assert_close(model.x_mean,torch.zeros(10),atol=0,rtol=0)
                        torch.testing.assert_close(model.x_scale,torch.ones(10),atol=0,rtol=0)
                    model=models[42];x=torch.rand(2,1,10,400);captured=[]
                    hook=model.conv1.register_forward_pre_hook(lambda module,args:captured.append(args[0].clone()))
                    with torch.inference_mode():model(x)
                    hook.remove();torch.testing.assert_close(captured[0][:,:,:,5:405],x,atol=0,rtol=0)
                    report=(folder/'REPORT.md').read_text(encoding='utf-8')
                    self.assertIn('emg_normalized',report);self.assertIn('不追加Z-score',report)


class InputAdapterTests(unittest.TestCase):
    setUp=DecoderDataTests.setUp

    def test_common_mask_uses_all_four_angles_but_returns_only_selected_labels(self):
        self.config['model']='cnn_lstm';self.config.pop('features',None)
        with np.load(self.directory/'reconstruction.npz') as z:native={k:z[k].copy() for k in z.files}
        native['q'][100:140,3]=np.nan
        np.savez(self.directory/'reconstruction.npz',**native)
        report=json.loads(self.report_path.read_text(encoding='utf-8'))
        with np.load(self.emg_path) as z:time=z['t'].copy()
        np.savez(self.label,**aligned_angles(native['t'],native['q'],native['flags'],time,report['sync']))
        report['sync']['aligned_npz_sha256']=sha256(self.label)
        self.report_path.write_text(json.dumps(report),encoding='utf-8')
        full=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker(),'waveform')
        subset=copy.deepcopy(self.config);subset['targets']=['WR_FE_FUNC','WR_RD_FUNC']
        independent=load_trial(subset,subset['cohort'][0],'train',SourceTracker(),'waveform')
        subset['window_validity_targets']=self.config['targets']
        shared=load_trial(subset,subset['cohort'][0],'train',SourceTracker(),'waveform')
        self.assertGreater(len(independent.y),len(shared.y))
        np.testing.assert_array_equal(shared.label_indices,full.label_indices)
        np.testing.assert_array_equal(shared.y,full.y[:,2:])
        np.testing.assert_array_equal(shared.flags,full.flags[:,2:])

    def test_normalized_envelope_exact_reading_and_provenance(self):
        with np.load(self.emg_path) as z:archive={k:z[k].copy() for k in z.files}
        desired=np.abs(self.signal)/(1+np.abs(self.signal))
        archive.update(emg_normalized=desired[:,::-1],normalization_unit=np.array('dimensionless'),
            normalization_max_uV=np.arange(1.,11.)[::-1],normalization_task_ids=np.arange(1,31),
            normalization_scope=np.array('subject_channel_max_over_motion_tasks_1_30'))
        np.savez(self.emg_path,**archive)
        (self.emg_path.parent/'report.json').write_text(json.dumps(dict(output_sha256=sha256(self.emg_path))),encoding='utf-8')
        self.config.update(model='cnn_lstm',emg_signal='emg_normalized',waveform_input_standardization='identity')
        self.config.pop('features',None)
        record=load_trial(self.config,self.config['cohort'][0],'train',SourceTracker(),'waveform')
        np.testing.assert_array_equal(record.signal,desired.astype(np.float32))
        self.assertEqual(record.metadata['input_unit'],'dimensionless')
        self.assertEqual(record.metadata['normalization_task_ids'],list(range(1,31)))
