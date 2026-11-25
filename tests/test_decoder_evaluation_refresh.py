"""Refreshing display metrics preserves frozen predictions and historical training."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np

from src.motion_decoding.evaluation import metric_rows, aggregate_rows, write_csv, regression_metrics
from src.motion_decoding.models.ridge import RidgeDecoder
from src.motion_decoding.refresh_evaluation import refresh_run
from src.motion_reconstruction.tum_native.schema import Q_NAMES, sha256, write_json


class EvaluationRefreshTests(unittest.TestCase):
    def test_pearson_is_signed_and_undefined_for_constant_predictions(self):
        truth=np.arange(12.)
        for target in ('angle','velocity'):
            self.assertAlmostEqual(regression_metrics(truth,2*truth+20,target)['pearson'],1.)
            self.assertAlmostEqual(regression_metrics(truth,-truth,target)['pearson'],-1.)
            self.assertIsNone(regression_metrics(truth,np.ones(12),target)['pearson'])
            self.assertLess(regression_metrics(truth,truth+20,target)['r2'],0)

    def test_refresh_adds_metric_without_training_or_mutating_frozen_artifacts(self):
        with TemporaryDirectory() as temporary:
            directory=Path(temporary)/'historical';directory.mkdir()
            targets=Q_NAMES[3:]
            x=np.column_stack([np.linspace(-1,1,12),np.linspace(-1,1,12)**2])
            y=np.column_stack([x[:,0],x[:,1],x[:,0]+x[:,1],x[:,0]-x[:,1]])
            model=RidgeDecoder.fit(x,y,np.repeat('training',12),.01)
            model.save(directory/'model.npz',['a','b'],targets)
            time=np.arange(12)*.01
            training=SimpleNamespace(key='subj_002/trial_001',subject=2,task=1,trial=1,repeat=1,split='train',
                y=y,x=x,time=time,time_relative=time,description='synthetic')
            test=SimpleNamespace(key='subj_002/trial_003',subject=2,task=1,trial=3,repeat=3,split='test',
                y=(y*.9).astype(np.float32),time=time,time_relative=time,description='synthetic')
            prediction=model.predict(x)
            np.savez(directory/'test_predictions.npz',q_reference_rad=test.y,q_prediction_rad=prediction,
                q_baseline_rad=np.broadcast_to(model.baseline_rad,y.shape),group=np.repeat(test.key,12),t=time,
                label_names=targets,angle_unit='rad')
            (directory/'validation_search.csv').write_text('historical search\n')
            source=directory/'source.npz';np.savez(source,t=time)
            config=dict(model='ridge',target='angle',subject=2,targets=targets,step_ms=10.,
                cohort=[dict(task=1,train=1,validation=2,test=3)])
            scores=metric_rows([test],{test.key:prediction},model.baseline_rad,targets)
            write_csv(directory/'test_metrics.csv',[{k:v for k,v in r.items() if k!='pearson'} for r in scores])
            write_json(directory/'metrics_summary.json',dict(aggregation='historical',test=aggregate_rows(scores,targets)))
            (directory/'REPORT.md').write_text('历史：重复1训练、重复2验证。\n',encoding='utf-8')
            protected=[directory/'model.npz',directory/'test_predictions.npz',directory/'validation_search.csv']
            hashes={p:sha256(p) for p in protected}
            manifest=dict(config=config,trial_metadata=[dict(key=test.key,subject=2,task=1,trial=3,
                split='test',input=str(source),description='synthetic')],source_files={},
                outputs={p.name:sha256(p) for p in protected})
            write_json(directory/'manifest.json',manifest)
            with patch('src.motion_decoding.refresh_evaluation.ROOT',Path(temporary)), \
                 patch('src.motion_decoding.refresh_evaluation.load_trials',return_value=[training]), \
                 patch.object(RidgeDecoder,'fit',side_effect=AssertionError('No training')):
                result=refresh_run(directory)
            self.assertEqual(result['test_trials'],1)
            self.assertEqual(hashes,{p:sha256(p) for p in protected})
            updated=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertNotIn('selection_strategy',updated['config'])
            self.assertFalse(updated['evaluation_refresh']['retrained'])
            with (directory/'test_metrics.csv').open(encoding='utf-8-sig') as handle:
                self.assertTrue(all('pearson' in r for r in csv.DictReader(handle)))
            self.assertIn('历史：重复1训练、重复2验证。',(directory/'REPORT.md').read_text(encoding='utf-8'))
            for p in directory.rglob('*'):
                self.assertNotIn('backup',p.name)


if __name__=='__main__':unittest.main()
