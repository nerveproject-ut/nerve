"""RVT-Tiny, DAVIS346, DVS-only arm of the DVS-only vs DVS+Radar comparison.

The DVS+Radar recipe (rvt_davis_radar.py) without the radar: stage 2 from the same stage-1 checkpoint
(rvt_davis_pretrain.py) with the same distance head, steps and learning rate; the input is the 5 VTEI bins of
the dataset without its radar distance and radar history channels. Only the radar input differs between the arms.

Dataset: generated once for both arms with the template rvt_distance:
    for s in train val test; do nerve generate --template rvt_distance --split $s --dest $NERVE_DATASETS/rvt_davis; done
Start:   the stage-1 weights as they are (no optimizer state):
    python -m nerve.training.warmstart rvt <best checkpoint of rvt_davis_pretrain> $NERVE_RUNS/rvt/warmstart/rvt_davis_dvs5.ckpt --in-channels 5
Train:   nerve train --config nerve/training/experiments/recipes/rvt_davis_dvs.py --seed N --no-wandb
         (--pretrained CKPT overrides the start checkpoint, e.g. one per seed)
Compare: python -m nerve.training.compare run rvt davis --seeds 0 1 2   (all stages, both arms, test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
import os

from nerve.training.experiments.recipes.rvt_davis_radar import RUNS, Exp as DVSRadarExp


class Exp(DVSRadarExp):
    def __init__(self):
        super().__init__()
        self.exp_name = 'rvt_davis_dvs'
        self.pretrained = os.path.join(RUNS, 'rvt', 'warmstart', 'rvt_davis_dvs5.ckpt')  # see the docstring
        self.include_radar = False
        self.select_channels = 5            # the 5 VTEI bins; the DVS+Radar arm reads 7 channels
