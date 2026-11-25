"""Train and evaluate the configured offline TUM motion decoder."""
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

from src.motion_decoding.pipeline import main

if __name__ == '__main__':
    main()
