"""Shared output isolation for repeated decoder runs, without real training."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

from src.motion_decoding.pipeline import main,publish
from src.motion_decoding.runs import new_run
from src.motion_reconstruction.paths import PROJECT


class RunOutputTests(unittest.TestCase):
    def test_beijing_target_time_and_collision_suffix(self):
        with TemporaryDirectory() as folder:
            fixed=datetime(2026,11,23,1,2,3,123456,tzinfo=timezone.utc)
            first,info=new_run(folder,fixed)
            self.assertEqual(first.name,'angle_20261123_090203')
            self.assertEqual(info['started_at'],'2026-11-23T09:02:03.123456+08:00')
            self.assertEqual(info['timezone'],'Asia/Shanghai')
            first.mkdir();(first/'REPORT.md').write_text('original',encoding='utf-8')
            second,_=new_run(folder,fixed)
            self.assertEqual(second.name,first.name+'_001')
            self.assertEqual((first/'REPORT.md').read_text(encoding='utf-8'),'original')

    def test_all_backends_publish_separate_runs_under_explicit_root(self):
        parent=PROJECT/'outputs/TUM/motion_decoding'
        parent.mkdir(parents=True,exist_ok=True)
        fixed=datetime(2026,11,23,1,2,3,123456,tzinfo=timezone.utc)
        def fake_train(config,output,tracker,run=None):
            (output/'REPORT.md').write_text(run['run_id'],encoding='utf-8')
            (output/'manifest.json').write_text(json.dumps(dict(run=run)),encoding='utf-8')
            return dict(checked_model=config['model'])
        with TemporaryDirectory(prefix='.run-tests-',dir=parent) as folder:
            for model,target in [('ridge','angle'),('ridge','velocity'),('cnn_lstm','angle')]:
                with self.subTest(model=model,target=target):
                    with patch('src.motion_decoding.pipeline.PROJECT',Path(folder)), \
                         patch('src.motion_decoding.pipeline.SourceTracker',return_value=Mock()), \
                         patch('src.motion_decoding.pipeline.new_run',side_effect=lambda p,target:new_run(p,fixed,target)), \
                         patch('src.motion_decoding.pipeline.train_and_evaluate',side_effect=fake_train), \
                         patch('src.motion_decoding.neural_pipeline.train_and_evaluate',side_effect=fake_train):
                        # Patch PROJECT for publication validation while using the actual config explicitly.
                        base=Path(folder)/'outputs/TUM/motion_decoding/main'/model
                        argv=['--config',str(PROJECT/f'configs/motion_decoding/main/{model}.json'),
                              '--model',model,'--target',target,'--output',str(base)]
                        with redirect_stdout(StringIO()):
                            main(argv);main(argv[:-2])
                        runs=sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(target+'_'))
                        self.assertEqual(len(runs),2)
                        self.assertEqual(runs[1].name,runs[0].name+'_001')
                        for p in runs:
                            self.assertEqual((p/'REPORT.md').read_text(encoding='utf-8'),p.name)
                            data=json.loads((p/'manifest.json').read_text(encoding='utf-8'))['run']
                            self.assertEqual(Path(data['output_root']),base.resolve())
                            self.assertEqual(Path(data['output_dir']),p.resolve())

    def test_publish_rejects_existing_run_without_deleting_anything(self):
        with TemporaryDirectory() as folder:
            project=Path(folder);base=project/'outputs/TUM/motion_decoding/main/ridge'
            old=base/'old';old.mkdir(parents=True)
            (old/'REPORT.md').write_text('keep',encoding='utf-8')
            stage=project/'stage';stage.mkdir()
            with patch('src.motion_decoding.pipeline.PROJECT',project):
                with self.assertRaises(FileExistsError):publish(stage,old)
            self.assertEqual((old/'REPORT.md').read_text(encoding='utf-8'),'keep')
            self.assertTrue(stage.is_dir())

    def test_check_data_does_not_create_a_run_directory(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/'not-created'
            with patch('src.motion_decoding.pipeline.SourceTracker',return_value=Mock()), \
                 patch('src.motion_decoding.pipeline.load_trials',return_value=[]), \
                 patch('src.motion_decoding.pipeline.new_run') as allocate,redirect_stdout(StringIO()):
                main(['--output',str(root),'--check-data'])
                allocate.assert_not_called()
            self.assertFalse(root.exists())

    def test_cli_dropout_override_keeps_base_file_and_rejects_invalid_use(self):
        from contextlib import redirect_stderr
        config=PROJECT/'configs/motion_decoding/main/cnn_lstm.json'
        original=config.read_bytes()
        with patch('src.motion_decoding.pipeline.SourceTracker',return_value=Mock()), \
             patch('src.motion_decoding.pipeline.load_trials',return_value=[]) as load,redirect_stdout(StringIO()):
            main(['--config',str(config),'--dropout','0.4','--check-data'])
            self.assertEqual(load.call_args.args[0]['network']['dropout'],.4)
            self.assertEqual(load.call_args.args[0]['output'],'outputs/TUM/motion_decoding/experiments/dropout/p04/cnn_lstm')
            self.assertEqual(load.call_args.args[0]['experiment']['scope'],'experiment')
            main(['--config',str(config),'--decoding-mode','independent','--dropout','0.4','--check-data'])
            self.assertEqual(load.call_args.args[0]['decoding_mode'],'independent')
            main(['--config',str(config),'--dropout','0','--check-data'])
            self.assertEqual(load.call_args.args[0]['network']['dropout'],0.)
        self.assertEqual(original,config.read_bytes())
        with redirect_stderr(StringIO()):
            for value in ('-0.1','1','nan','inf'):
                with self.assertRaises(SystemExit):main(['--config',str(config),'--dropout',value,'--check-data'])
            with self.assertRaises(SystemExit):main(['--model','ridge','--dropout','0.4','--check-data'])

    def test_neural_report_link_uses_final_directory_not_staging(self):
        from src.motion_decoding.neural_pipeline import write_report
        with TemporaryDirectory() as folder:
            root=Path(folder)
            final=root/'outputs/TUM/motion_decoding/main/cnn_lstm/angle_20261123_090203'
            staging=final.parent/'.stage'/final.name;staging.mkdir(parents=True)
            config=json.loads((PROJECT/'configs/motion_decoding/main/cnn_lstm.json').read_text())
            metric=dict(rmse_deg=1.,mae_deg=1.,r2=1.,pearson=1.)
            summary={method:{name:metric for name in config['targets']} for method in ('cnn_lstm','mean_baseline')}
            manifest=dict(run=dict(output_dir=str(final),started_at='2026-11-23T09:02:03+08:00',run_id=final.name),trial_counts=dict(train=6,validation=6,test=6),
                          parameters=180324,software=dict(device='CPU'),counts=dict(train=1,validation=1,test=1),
                          final_epochs=1,cross_validation=[],timing=dict(total_s=1,single_window_inference_ms=1))
            with patch('src.motion_decoding.neural_pipeline.PROJECT',root):
                write_report(config,staging,manifest,summary,summary,{'42':summary})
            text=(staging/'REPORT.md').read_text(encoding='utf-8')
            self.assertNotIn('特征消融报告',text)
            self.assertIn(str(final),text)
            config.update(subject=1,cohort=[dict(task=19,train=60,validation=61,test=62)],
                          cohort_selection=dict(top_k=6,task_order=[19],unavailable_records=[]))
            manifest['trial_counts']=dict(train=6,validation=6,test=6)
            with patch('src.motion_decoding.neural_pipeline.PROJECT',root):
                write_report(config,staging,manifest,summary,summary,{'42':summary})
            text=(staging/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('前6名后使用受试者001',text)
            self.assertIn('|1|19|060|061|062|',text)
            self.assertNotIn('25动作',text)
            self.assertNotIn('Task 11重复2',text)
            self.assertNotIn('11.2599',text)


if __name__=='__main__':unittest.main()
