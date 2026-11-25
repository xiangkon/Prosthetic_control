"""Default cohort, target selection, experiment isolation and output naming."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.motion_decoding.configuration import load_config, output_root
from src.motion_decoding.runs import new_run

ROOT=Path(__file__).parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_all_main_models_use_exact_ranked_cohort(self):
        paths=sorted((ROOT/'configs/motion_decoding/main').glob('*.json'))
        self.assertEqual([p.stem for p in paths],['ac_epmsm','cnn_lstm','nmf_ridge','ridge'])
        expected=[(13,42,43,44),(15,48,49,50),(2,8,9,10),(20,63,64,65),(17,54,55,56),(12,39,40,41)]
        for path in paths:
            config=load_config(path)
            self.assertEqual(config['subject'],1)
            self.assertEqual([(r['task'],r['train'],r['validation'],r['test']) for r in config['cohort']],expected)
            self.assertEqual(config['cohort_selection']['task_order'],[13,15,2,20,17,12])
            self.assertEqual(len(config['cohort_selection']['original_results_sha256']),64)
            self.assertEqual(output_root(config),ROOT/'outputs/TUM/motion_decoding/main'/path.stem)
            self.assertNotIn('comparison_run',config)
            self.assertNotIn('comparison_runs',config)

    def test_target_options_resolve_without_changing_file(self):
        for model in ('ridge','cnn_lstm'):
            path=ROOT/f'configs/motion_decoding/main/{model}.json'
            original=path.read_bytes()
            angle=load_config(path,'angle');speed=load_config(path,'velocity')
            self.assertNotIn('derivative',angle)
            self.assertEqual(speed['derivative'],dict(sample_rate_hz=500.,window_samples=51,polyorder=3))
            self.assertEqual(speed['target'],'velocity')
            self.assertEqual(original,path.read_bytes())
        for model in ('ac_epmsm','nmf_ridge'):
            with self.assertRaises(ValueError):load_config(ROOT/f'configs/motion_decoding/main/{model}.json','velocity')

    def test_experiment_roots_and_invalid_legacy_layout(self):
        for path in (ROOT/'configs/motion_decoding/experiments').rglob('*.json'):
            config=load_config(path)
            relative=path.relative_to(ROOT/'configs/motion_decoding')
            self.assertEqual(output_root(config),ROOT/'outputs/TUM/motion_decoding'/relative.parent/config['model'])
        config=load_config(ROOT/'configs/motion_decoding/main/ridge.json')
        for path in ['ridge/angle/v001','main/cnn_lstm','main/ridge/angle','../outside']:
            with self.assertRaises(ValueError):output_root(config,ROOT/'outputs/TUM/motion_decoding'/path)

    def test_targets_do_not_collide(self):
        from datetime import datetime, timezone
        with TemporaryDirectory() as folder:
            now=datetime(2026,11,25,0,0,tzinfo=timezone.utc)
            angle,_=new_run(folder,now,'angle');speed,_=new_run(folder,now,'velocity')
            self.assertEqual(angle.name,'angle_20261125_080000')
            self.assertEqual(speed.name,'velocity_20261125_080000')
