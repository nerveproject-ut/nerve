"""ReYOLOv8n, EVK4, DVS+Radar arm of the DVS-only vs DVS+Radar comparison.

Dataset: generated once for both arms with the template reyolov8_distance_prop:
    for s in train val test; do nerve generate --template reyolov8_distance_prop --split $s --dest $NERVE_DATASETS/reyolo_evk4; done
Train:   nerve train --config nerve/training/experiments/recipes/reyolov8_evk4_radar.py --seed N --no-wandb
Compare: python -m nerve.training.compare run reyolov8 evk4 --seeds 0 1 2   (both arms, scored on the test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
import os

from nerve.training.experiments import ReYOLOv8Base

DATASETS = os.environ.get('NERVE_DATASETS', 'datasets')
RUNS = os.environ.get('NERVE_RUNS', 'runs')
D = os.path.join(DATASETS, 'reyolo_evk4')


class Exp(ReYOLOv8Base):
    def __init__(self):
        super().__init__(dataset_path=D, data_yaml=f'{D}/data.yaml')
        self.exp_name = 'reyolov8_evk4_radar'
        self.distance_loss_multiplier = 0.1   # distance loss weight 0.1: at 1.0 the distance term pulled detection down
        self.project = os.path.join(RUNS, 'reyolov8')
        self.exist_ok = True
        self.model = 'ReYOLOv8n.yaml'
        self.pretrained = None
        self.channels = 6        # 5 VTEI bins + radar: distance
        self.select_channels = 6
        self.event_channels = 5        # polarity augmentations on the VTEI bins only
        self.include_radar = True
        self.process_distance = True
        self.clip_length = 11
        self.clip_stride = 11
        self.epochs = 25
        self.batch_size = 32
        self.nbs = 32
        self.imgsz = 640
        self.workers = 8                    # EVK4 clips: validation uses 2x workers; 16 run out of memory
        self.val_interval = 5
        self.optimizer = 'AdamW'
        self.lr0 = 0.003
        self.lrf = 0.1
        self.weight_decay = 0.0002
        self.warmup_epochs = 3
        self.flip = 0.5
        self.invert = 0.15
        self.zoom_out = 0.2
        self.conf_threshold = 0.001
        self.iou_threshold = 0.7
        self.device = '0'
