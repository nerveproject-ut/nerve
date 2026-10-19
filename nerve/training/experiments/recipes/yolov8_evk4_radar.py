"""YOLOv8n, EVK4, DVS+Radar arm of the DVS-only vs DVS+Radar comparison.

Dataset: generated once for both arms with the template yolox_yolov8_distance_prop:
    for s in train val test; do nerve generate --template yolox_yolov8_distance_prop --split $s --dest $NERVE_DATASETS/yolo_evk4; done
Train:   nerve train --config nerve/training/experiments/recipes/yolov8_evk4_radar.py --seed N --no-wandb
Compare: python -m nerve.training.compare run yolov8 evk4 --seeds 0 1 2   (both arms, scored on the test split)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
import os

from nerve.training.experiments import YOLOv8Base

DATASETS = os.environ.get('NERVE_DATASETS', 'datasets')
RUNS = os.environ.get('NERVE_RUNS', 'runs')
D = os.path.join(DATASETS, 'yolo_evk4')


class Exp(YOLOv8Base):
    def __init__(self):
        super().__init__(dataset_path=D, data_yaml=f'{D}/data_radar.yaml')
        self.exp_name = 'yolov8_evk4_radar'
        self.distance_loss_multiplier = 0.1   # distance loss weight 0.1: at 1.0 the distance term pulled detection down
        self.project = os.path.join(RUNS, 'yolov8')
        self.exist_ok = True
        self.model = 'yolov8n.yaml'
        self.pretrained = None              # from scratch, as in the paper
        self.include_radar = True
        self.process_distance = True
        self.epochs = 40
        self.batch_size = 128
        self.nbs = 128
        self.imgsz = 640
        self.workers = 8
        self.optimizer = 'AdamW'                # steadier than SGD lr 0.01 on event images
        self.lr0 = 0.002
        self.cos_lr = True
        self.lrf = 0.01
        self.warmup_epochs = 3
        self.degrees = 10.0
        self.translate = 0.15
        self.scale = 0.3
        self.flip_prob = 0.5
        self.mosaic = 0.0
        self.close_mosaic = 0
        self.mixup = 0.0
        self.erasing = 0.0
        self.auto_augment = ''
        self.conf_threshold = 0.001
        self.iou_threshold = 0.7
        self.device = '0'
