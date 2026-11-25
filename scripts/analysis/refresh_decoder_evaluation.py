"""Refresh saved decoding metrics and plots without training or changing predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.motion_decoding.refresh_evaluation import main

if __name__=='__main__':main()
