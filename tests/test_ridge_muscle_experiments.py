"""Ridge channel subsets preserve feature identity and reloadable predictions."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.motion_decoding.configuration import load_config
from src.motion_decoding.data import validate_config
from src.motion_decoding.features import extract_features, feature_channel_indices, feature_names, window_plan
from src.motion_decoding.models.ridge import RidgeDecoder


PROJECT = Path(__file__).resolve().parents[1]


class RidgeMuscleExperimentsTest(unittest.TestCase):
    def test_configs_and_feature_identity(self):
        base = load_config(PROJECT/'configs/motion_decoding/main/ridge.json', 'angle')
        names = [c['name'] for c in base['channels']]
        groups = {
            'elbow': ['BICl', 'BICs', 'TRClg', 'TRClt', 'BRD'],
            'forearm_rotation': ['BICl', 'BICs', 'BRD', 'PRNT'],
            'wrist': ['FCR', 'FCU', 'ECR', 'ECU'],
        }
        rng = np.random.default_rng(17)
        signal = rng.normal(size=(800, 10))
        targets = rng.normal(size=(800, 4))
        plan = window_plan(signal, np.ones(800, dtype=bool), targets, 400, 20)
        starts = plan['starts'][plan['keep']]
        full = extract_features(signal, starts, 400, base['features'])
        full_names = feature_names(names, base['features'])
        outputs = set()
        for factor in ('muscle_retention', 'muscle_removal'):
            for condition, associated in groups.items():
                with self.subTest(factor=factor, condition=condition):
                    path = PROJECT/f'configs/motion_decoding/experiments/{factor}/{condition}/ridge.json'
                    config = load_config(path, 'angle')
                    validate_config(config)
                    for key, value in base.items():
                        if key not in ('output', 'experiment'):
                            self.assertEqual(config[key], value)
                    self.assertEqual(set(config)-set(base), {'feature_channels'})
                    selected = [n for n in names if (n in associated) == (factor == 'muscle_retention')]
                    self.assertEqual(config['feature_channels'], selected)
                    self.assertNotIn(config['output'], outputs)
                    outputs.add(config['output'])
                    indices = feature_channel_indices(config)
                    x = extract_features(signal[:, indices], starts, 400, config['features'])
                    selected_names = feature_names(selected, config['features'])
                    columns = [full_names.index(n) for n in selected_names]
                    np.testing.assert_allclose(x, full[:, columns])
                    changed = signal.copy()
                    excluded = [i for i in range(10) if i not in indices]
                    changed[:, excluded] *= 1000
                    np.testing.assert_array_equal(x, extract_features(changed[:, indices], starts, 400, config['features']))
                    # Full-channel validity must still reject a bad excluded channel.
                    changed[100, excluded[0]] = np.nan
                    bad_plan = window_plan(changed, np.ones(800, dtype=bool), targets, 400, 20)
                    self.assertLess(bad_plan['keep'].sum(), plan['keep'].sum())
                    y = targets[plan['labels'][plan['keep']]]
                    decoder = RidgeDecoder.fit(x, y, np.repeat(['a', 'b', 'c'], 7), 0.1)
                    with tempfile.TemporaryDirectory() as directory:
                        model_path = Path(directory)/'model.npz'
                        decoder.save(model_path, selected_names, config['targets'])
                        reloaded = RidgeDecoder.load(model_path)
                        np.testing.assert_allclose(reloaded.predict(x), decoder.predict(x))
                        with np.load(model_path, allow_pickle=False) as saved:
                            self.assertEqual(saved['feature_names'].tolist(), selected_names)

    def test_invalid_selection_and_default(self):
        base = load_config(PROJECT/'configs/motion_decoding/main/ridge.json', 'angle')
        self.assertEqual(feature_channel_indices(base), list(range(10)))
        for selected in ([], ['BICl', 'BICl'], ['unknown'], None, 'BICl'):
            config = copy.deepcopy(base)
            config['feature_channels'] = selected
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                validate_config(config)
        config = copy.deepcopy(base)
        config.update(model='cnn_lstm', feature_channels=['BICl'])
        with self.assertRaises(ValueError):
            feature_channel_indices(config)


if __name__ == '__main__':
    unittest.main()
