"""RVT-Tiny, DAVIS346, DVS+Radar arm of the DVS-only vs DVS+Radar comparison.

Stage 2: continues from the stage-1 DVS detector (rvt_davis_pretrain.py) for 40000 steps with the radar distance
and radar history channels added and a distance head. The DVS-only arm (rvt_davis_dvs.py) continues from the
same checkpoint with the same settings, without the radar channels.

Dataset: generated once for both arms with the template rvt_distance:
    for s in train val test; do nerve generate --template rvt_distance --split $s --dest $NERVE_DATASETS/rvt_davis; done
Warm start: the stage-1 model with zero weights for the two radar channels (it starts out computing exactly
what the stage-1 model computes):
    python -m nerve.training.warmstart rvt <best checkpoint of rvt_davis_pretrain> $NERVE_RUNS/rvt/warmstart/rvt_davis_radar7.ckpt --in-channels 7
Train:   nerve train --config nerve/training/experiments/recipes/rvt_davis_radar.py --seed N --no-wandb
         (--pretrained CKPT overrides the warm-start checkpoint, e.g. one per seed)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).
"""
import os

from nerve.training.experiments import RVTBase

DATASETS = os.environ.get('NERVE_DATASETS', 'datasets')
RUNS = os.environ.get('NERVE_RUNS', 'runs')
D = os.path.join(DATASETS, 'rvt_davis')


class Exp(RVTBase):
    def __init__(self):
        super().__init__(dataset_path=D, data_yaml=f'{D}/data.yaml')
        self.exp_name = 'rvt_davis_radar'
        self.project = os.path.join(RUNS, 'rvt')
        self.distance_loss_multiplier = 0.1   # distance loss weight 0.1: at 1.0 the distance term pulled detection down
        self.pretrained = os.path.join(RUNS, 'rvt', 'warmstart', 'rvt_davis_radar7.ckpt')  # see the docstring
        self.ev_repr_name = 'vtei_dt=16_nbins=5'
        self.resolution_hw = [260, 346]
        self.include_radar = True
        self.process_distance = True
        self.select_channels = 7            # 5 VTEI bins + radar distance + radar history
        self.backbone_dim = 32              # RVT-Tiny
        self.fpn_depth = 0.33
        self.sequence_length = 11
        self.batch_size = 8
        self.max_epochs = 100               # training length is set by max_steps
        self.max_steps = 40000  # OneCycleLR spans max_steps (~34k steps per epoch of mixed sampling)
        self.precision = 32
        self.lr0 = 0.0001                  # fine-tune
        self.weight_decay = 0.0
        self.prob_hflip = 0.5
        self.zoom_prob = 0.0
        self.gpus = 0
        self.workers = 8
        self.workers_eval = 4
        self.val_check_interval = 10000      # validate (and keep the best checkpoint) every 10k steps
        self.check_val_every_n_epoch = None
        self.use_wandb = False
