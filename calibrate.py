"""Check the noise knob before a sweep: unimodal accuracy per condition.

  python calibrate.py --seed 0

What you want to see:
  image_only : high in image_reliable, low in audio_reliable
  audio_only : high in audio_reliable, low in image_reliable
  both_corrupted : BOTH clearly below clean (for example 50-75%), so fusion has room to help.
If not, edit CONDITIONS in rcd/corrupt.py, delete the checkpoints folder and rerun.
"""
from __future__ import annotations

import sys

import run

if __name__ == "__main__":
    extra = sys.argv[1:]
    for method in ("image_only", "audio_only"):
        run.main(["--method", method, "--out-dir", "results_calibration"] + extra)
