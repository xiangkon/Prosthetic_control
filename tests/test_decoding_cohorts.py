"""Explicit missing-repeat handling and matched test-record comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest
import numpy as np

from src.motion_decoding.data import validate_config,load_trials
from src.motion_decoding.pipeline import DEFAULT_CONFIG
from src.motion_decoding.cohort_comparison import selected_plot_trials,compare_reference
from src.motion_decoding.neural_pipeline import aggregate_seeds
from src.motion_decoding.evaluation import metric_rows,write_csv


class CohortTests(unittest.TestCase):
    def config(self):
        config=json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
        config.pop('visualization_tasks',None)
        config.update(model='cnn_lstm',allow_missing_repeats=True,
                      cohort=[dict(task=1,train=1,validation=None,test=3),
                              dict(task=2,train=None,validation=2,test=4)])
        return config

    def test_missing_repeats_require_explicit_opt_in(self):
        config=self.config();validate_config(config)
        config.pop('allow_missing_repeats')
        with self.assertRaises(ValueError):validate_config(config)

    def test_empty_task_is_rejected(self):
        config=self.config();config['cohort'][0]=dict(task=1,train=None,validation=None,test=None)
        with self.assertRaisesRegex(ValueError,'no available'):validate_config(config)

    def test_loader_visits_only_available_records_in_preserved_split(self):
        calls=[]
        def fake(config,row,split,tracker,representation):
            calls.append((row['task'],split,row[split],representation))
            return SimpleNamespace(key=str(row[split]),task=row['task'],x=np.empty((2,0)))
        with patch('src.motion_decoding.data.load_trial',side_effect=fake):
            records=load_trials(self.config(),['train','validation','test'],None,'waveform')
        self.assertEqual(len(records),4)
        self.assertEqual(calls,[(1,'train',1,'waveform'),(2,'validation',2,'waveform'),
                                (1,'test',3,'waveform'),(2,'test',4,'waveform')])

    def test_plot_selection_does_not_change_full_test_cohort(self):
        train=[SimpleNamespace(task=t) for t in (1,2,3)]
        test=[SimpleNamespace(task=t) for t in (1,2,3,4)]
        fitting,held=selected_plot_trials(dict(visualization_tasks=[1,3]),train,test)
        self.assertEqual([t.task for t in fitting],[1,3])
        self.assertEqual([t.task for t in held],[1,3])
        self.assertEqual(len(test),4)

    def test_matched_comparison_checks_reference_labels_and_aggregates(self):
        with TemporaryDirectory() as folder:
            folder=Path(folder)
            trial=SimpleNamespace(key='paired',subject=2,task=1,trial=3,repeat=3,split='test',
                y=np.array([[0.],[1.]]),time=np.array([0.,.01]),label_indices=np.array([399,419]))
            np.savez(folder/'test_predictions.npz',angle_unit='rad',group=np.repeat(trial.key,2),
                     q_reference_rad=trial.y,t=trial.time,label_index=trial.label_indices)
            previous=[];current=[];seeds=[42,2026,3407]
            for i,seed in enumerate(seeds):
                for prediction,rows in [(np.array([[.2],[.8]]),previous),(np.array([[.1],[.9]]),current)]:
                    metrics=metric_rows([trial],{trial.key:prediction},np.zeros(1),['q'],method='cnn_lstm')
                    rows.extend(dict(seed=seed,**r) for r in metrics if r['method']=='cnn_lstm')
                    if i==0:rows.extend(dict(seed='',**r) for r in metrics if r['method']=='mean_baseline')
            write_csv(folder/'test_metrics.csv',previous)
            config=dict(comparison_run=str(folder),cohort_selection=dict(previous_six_tasks=[1]),
                        training=dict(seeds=seeds),targets=['q'])
            result=compare_reference(config,[trial],current,aggregate_seeds)
            self.assertAlmostEqual(result['improvement_percent'],50.)
            self.assertEqual(result['windows'],2)
            trial.time=np.array([0.,.02])
            with self.assertRaises(AssertionError):compare_reference(config,[trial],current,aggregate_seeds)


if __name__=='__main__':unittest.main()
