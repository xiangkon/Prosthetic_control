"""Resolve one complete model config and its target-specific options."""
import copy
import json
from pathlib import Path

from src.motion_reconstruction.paths import PROJECT


def load_config(path, target=None):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    options = config.pop('target_options', None)
    chosen = target or config.get('target', 'angle')
    if options is not None:
        if chosen not in options:
            raise ValueError(f'{config["model"]} does not support target {chosen}')
        def merge(base, changes):
            for key, value in changes.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = copy.deepcopy(value)
        merge(config, options[chosen])
    elif chosen != config.get('target'):
        raise ValueError('Requested target differs from the configuration target')
    config['target'] = chosen
    return config


def output_root(config, override=None, project=None):
    project = PROJECT if project is None else Path(project)
    if override is not None:
        root = Path(override).resolve()
    else:
        root = Path(config['output'])
        root = root.resolve() if root.is_absolute() else (project/root).resolve()
    allowed = (project/'outputs/TUM/motion_decoding').resolve()
    if not root.is_relative_to(allowed):
        raise ValueError('Output must be beneath outputs/TUM/motion_decoding')
    parts = root.relative_to(allowed).parts
    valid = ((len(parts)==2 and parts[0]=='main')
             or (len(parts)==4 and parts[0]=='experiments'))
    if not valid or parts[-1] != config['model']:
        raise ValueError('Expected main/<model> or experiments/<factor>/<condition>/<model> output root')
    return root
