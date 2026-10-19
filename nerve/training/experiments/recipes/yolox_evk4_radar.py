"""YOLOX-Tiny, EVK4, DVS+Radar arm of the DVS-only vs DVS+Radar comparison.

Dataset: generated once for both arms with the template yolox_yolov8_distance_prop:
    for s in train val test; do nerve generate --template yolox_yolov8_distance_prop --split $s --dest $NERVE_DATASETS/yolo_evk4; done
Train:   nerve train --config nerve/training/experiments/recipes/yolox_evk4_radar.py --seed N --no-wandb
Compare: python -m nerve.training.compare run yolox evk4 --seeds 0 1 2   (both arms, scored on the test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
import os

from nerve.training.experiments import YOLOXBase

DATASETS = os.environ.get('NERVE_DATASETS', 'datasets')
RUNS = os.environ.get('NERVE_RUNS', 'runs')
D = os.path.join(DATASETS, 'yolo_evk4')


class Exp(YOLOXBase):
    def __init__(self):
        super().__init__(dataset_path=D, data_yaml=f'{D}/data.yaml')
        self.source = 'prophesee_radar'
        self.train_ann = self.val_ann = self.test_ann = 'prophesee_radar.json'
        self.exp_name = 'yolox_evk4_radar'
        self.project = os.path.join(RUNS, 'yolox')
        self.depth = 0.33
        self.width = 0.375                  # YOLOX-Tiny, as in the paper's Table I
        self.include_radar = True
        self.process_distance = True
        self.epochs = 30
        self.batch_size = 64
        self.input_size = (384, 640)
        self.test_size = (384, 640)
        self.workers = 16
        self.eval_interval = 2              # best_ckpt is chosen on these validations; their AP can collapse at
                                            # single epochs (batch-norm statistics of the EMA weights)
        self.warmup_epochs = 2
        self.no_aug_epochs = 0
        self.use_mosaic = False
        self.enable_mixup = False
        self.flip_prob = 0.5
        self.hsv_prob = 0
        self.test_conf = 0.01               # base default 0.25 truncates the PR curve
        self.nmsthre = 0.65
        self.device = '0'
