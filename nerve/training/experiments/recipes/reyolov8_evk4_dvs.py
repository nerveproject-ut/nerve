"""ReYOLOv8n, EVK4, DVS-only arm of the DVS-only vs DVS+Radar comparison.

The DVS+Radar recipe (reyolov8_evk4_radar.py) without the radar: the same model, distance head, losses,
schedule, augmentation and dataset; the input is the 5 VTEI bins of the dataset without its radar distance image.
Only the radar input differs between the two arms.

Dataset: generated once for both arms with the template reyolov8_distance_prop:
    for s in train val test; do nerve generate --template reyolov8_distance_prop --split $s --dest $NERVE_DATASETS/reyolo_evk4; done
Train:   nerve train --config nerve/training/experiments/recipes/reyolov8_evk4_dvs.py --seed N --no-wandb
Compare: python -m nerve.training.compare run reyolov8 evk4 --seeds 0 1 2   (both arms, scored on the test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
from nerve.training.experiments.recipes.reyolov8_evk4_radar import D, Exp as DVSRadarExp


class Exp(DVSRadarExp):
    def __init__(self):
        super().__init__()
        self.exp_name = 'reyolov8_evk4_dvs'
        self.channels = 5            # the 5 VTEI bins of the dataset; the DVS+Radar arm also reads
        self.select_channels = 5     # the radar distance image (channel 6)
        self.include_radar = False
