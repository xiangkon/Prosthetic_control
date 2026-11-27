"""Temporary sequential runner for 28 top25 muscle ablation configurations.

Run in conda environment pt. --check-data validates only; --list prints commands.
Each listed command invokes the existing training entry point once.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONFIGS = [
    "configs/motion_decoding/experiments/muscle_top25/subj001_full/cnn_lstm.json",  # cnn_lstm, subject 1, full
    "configs/motion_decoding/experiments/muscle_top25/subj001_elbow_associated/cnn_lstm.json",  # cnn_lstm, subject 1, elbow_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_elbow_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 1, elbow_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj001_forearm_rotation_associated/cnn_lstm.json",  # cnn_lstm, subject 1, forearm_rotation_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_forearm_rotation_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 1, forearm_rotation_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj001_wrist_associated/cnn_lstm.json",  # cnn_lstm, subject 1, wrist_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_wrist_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 1, wrist_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_full/cnn_lstm.json",  # cnn_lstm, subject 2, full
    "configs/motion_decoding/experiments/muscle_top25/subj002_elbow_associated/cnn_lstm.json",  # cnn_lstm, subject 2, elbow_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_elbow_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 2, elbow_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_forearm_rotation_associated/cnn_lstm.json",  # cnn_lstm, subject 2, forearm_rotation_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_forearm_rotation_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 2, forearm_rotation_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_wrist_associated/cnn_lstm.json",  # cnn_lstm, subject 2, wrist_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_wrist_nonassociated/cnn_lstm.json",  # cnn_lstm, subject 2, wrist_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj001_full/ridge.json",  # ridge, subject 1, full
    "configs/motion_decoding/experiments/muscle_top25/subj001_elbow_associated/ridge.json",  # ridge, subject 1, elbow_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_elbow_nonassociated/ridge.json",  # ridge, subject 1, elbow_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj001_forearm_rotation_associated/ridge.json",  # ridge, subject 1, forearm_rotation_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_forearm_rotation_nonassociated/ridge.json",  # ridge, subject 1, forearm_rotation_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj001_wrist_associated/ridge.json",  # ridge, subject 1, wrist_associated
    "configs/motion_decoding/experiments/muscle_top25/subj001_wrist_nonassociated/ridge.json",  # ridge, subject 1, wrist_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_full/ridge.json",  # ridge, subject 2, full
    "configs/motion_decoding/experiments/muscle_top25/subj002_elbow_associated/ridge.json",  # ridge, subject 2, elbow_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_elbow_nonassociated/ridge.json",  # ridge, subject 2, elbow_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_forearm_rotation_associated/ridge.json",  # ridge, subject 2, forearm_rotation_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_forearm_rotation_nonassociated/ridge.json",  # ridge, subject 2, forearm_rotation_nonassociated
    "configs/motion_decoding/experiments/muscle_top25/subj002_wrist_associated/ridge.json",  # ridge, subject 2, wrist_associated
    "configs/motion_decoding/experiments/muscle_top25/subj002_wrist_nonassociated/ridge.json",  # ridge, subject 2, wrist_nonassociated
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--list', action='store_true', help='Print commands without running')
    args = parser.parse_args()
    for index, config in enumerate(CONFIGS, 1):
        command = [sys.executable, str(ROOT/'scripts/train_decoder.py'), '--config', str(ROOT/config)]
        if args.check_data: command.append('--check-data')
        print(f'[{index}/{len(CONFIGS)}] {shlex.join(command)}', flush=True)
        if not args.list:
            subprocess.run(command, cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
