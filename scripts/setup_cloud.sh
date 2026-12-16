#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .

# Fail here if a required import is broken. test_core skips SIFT without OpenCV.
python -s -B - <<'PY'
import cv2
import numpy
import scipy
import torch
import tqdm
from PIL import Image
from pycocotools import mask
PY
python -s -B -m unittest -v tests.test_core
