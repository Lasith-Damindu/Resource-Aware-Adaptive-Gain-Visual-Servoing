# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Put the ra_avs package on sys.path when scripts run from a source checkout."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PKG = os.path.join(ROOT, 'ros_ws', 'src', 'ra_avs')
MODELS = os.path.join(PKG, 'models')                      # shipped, installed by colcon
BASELINES = os.path.join(ROOT, 'artifacts', 'baselines')  # v1 agent checkpoints
sys.path.insert(0, PKG)
