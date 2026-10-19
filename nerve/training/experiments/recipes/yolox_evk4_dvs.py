"""YOLOX-Tiny, EVK4, DVS-only arm of the DVS-only vs DVS+Radar comparison.

The DVS+Radar recipe (yolox_evk4_radar.py) without the radar: the same model, distance head, losses,
schedule, augmentation and dataset; the input is the event image (pos, neg, mean) instead of the image whose third channel is the radar.
Only the radar input differs between the two arms.

Dataset: generated once for both arms with the template yolox_yolov8_distance_prop:
    for s in train val test; do nerve generate --template yolox_yolov8_distance_prop --split $s --dest $NERVE_DATASETS/yolo_evk4; done
Train:   nerve train --config nerve/training/experiments/recipes/yolox_evk4_dvs.py --seed N --no-wandb
Compare: python -m nerve.training.compare run yolox evk4 --seeds 0 1 2   (both arms, scored on the test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
from nerve.training.experiments.recipes.yolox_evk4_radar import D, Exp as DVSRadarExp


class Exp(DVSRadarExp):
    def __init__(self):
        super().__init__()
        self.exp_name = 'yolox_evk4_dvs'
        self.source = 'prophesee'             # event images; the DVS+Radar arm reads prophesee_radar
        self.train_ann = self.val_ann = self.test_ann = 'prophesee.json'
        self.include_radar = False
