"""Sequential subject-001 CNN-LSTM-ranked six-task dropout experiments.

Run inside conda environment pt. Delete this script after use if desired.
Each child command trains and evaluates; no other project file imports this script.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Print the four commands without training')
    parser.add_argument('--decoding-mode', choices=['independent', 'joint'], default='independent')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    config = project / 'configs/motion_decoding/main/cnn_lstm.json'
    settings = json.loads(config.read_text(encoding='utf-8'))
    if (settings['subject'] != 1 or settings['model'] != 'cnn_lstm' or settings['target'] != 'angle'
            or len(settings['cohort']) != 6
            or {row['task'] for row in settings['cohort']} != {13, 15, 2, 20, 17, 12}):
        raise ValueError('Base config must use subject001 and the CNN-LSTM-ranked six tasks')
    print(f'Python: {sys.executable}', flush=True)
    print(f'Decoding mode: {args.decoding_mode}; dropout order: 0.3, 0.1, 0.6, 0.7', flush=True)
    for index, dropout in enumerate(('0.3', '0.1', '0.6', '0.7'), 1):
        tag = f'p{round(float(dropout)*10):02d}_{args.decoding_mode}'
        experiment_config = project / f'configs/motion_decoding/experiments/dropout/p{round(float(dropout)*10):02d}/cnn_lstm.json'
        output = project / f'outputs/TUM/motion_decoding/experiments/dropout/{tag}/cnn_lstm'
        command = [sys.executable, str(project / 'scripts/train_decoder.py'),
                   '--config', str(experiment_config), '--decoding-mode', args.decoding_mode,
                   '--dropout', dropout, '--output', str(output)]
        print(f'\n[{index}/4] Dropout={dropout}', flush=True)
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            # Block until this complete CV/refit/test run finishes; fail fast.
            subprocess.run(command, cwd=project, check=True)
    print('\nCommands printed only.' if args.dry_run else '\nAll four training/evaluation runs completed.', flush=True)


if __name__ == '__main__':
    main()
