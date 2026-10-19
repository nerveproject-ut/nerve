"""RVT-Tiny, DAVIS346, stage 1 of the DVS-only vs DVS+Radar comparison: a DVS-only detector (100000 steps).

Both arms continue from its best checkpoint for the same number of steps:
rvt_davis_dvs.py with the 5 event channels and rvt_davis_radar.py with the 2 radar channels added (zero weights).

Dataset: generated once for both arms with the template rvt_distance:
    for s in train val test; do nerve generate --template rvt_distance --split $s --dest $NERVE_DATASETS/rvt_davis; done
Train:   nerve train --config nerve/training/experiments/recipes/rvt_davis_pretrain.py --seed N --no-wandb
Then:    python -m nerve.training.warmstart rvt <best checkpoint> $NERVE_RUNS/rvt/warmstart/rvt_davis_dvs5.ckpt --in-channels 5
         python -m nerve.training.warmstart rvt <best checkpoint> $NERVE_RUNS/rvt/warmstart/rvt_davis_radar7.ckpt --in-channels 7
(python -m nerve.training.compare run rvt davis --seeds 0 1 2 does all of it.)
Paths:   $NERVE_DATASETS (default ./datasets) and $NERVE_RUNS (default ./runs).

The dataset holds 5 VTEI bins + radar distance + radar history; this recipe reads the first 5 channels.
"""
import os

from nerve.training.experiments import RVTBase

DATASETS = os.environ.get('NERVE_DATASETS', 'datasets')
RUNS = os.environ.get('NERVE_RUNS', 'runs')
D = os.path.join(DATASETS, 'rvt_davis')


class Exp(RVTBase):
    def __init__(self):
        super().__init__(dataset_path=D, data_yaml=f'{D}/data.yaml')
        self.exp_name = 'rvt_davis_pretrain'
        self.project = os.path.join(RUNS, 'rvt')
        self.ev_repr_name = 'vtei_dt=16_nbins=5'
        self.resolution_hw = [260, 346]
        self.include_radar = False
        self.process_distance = False
        self.select_channels = 5
        self.backbone_dim = 32              # RVT-Tiny
        self.fpn_depth = 0.33
        self.sequence_length = 11
        self.batch_size = 8
        self.max_epochs = 100               # training length is set by max_steps
        self.max_steps = 100000  # OneCycleLR spans max_steps (~34k steps per epoch of mixed sampling)
        self.precision = 32
        self.lr0 = 0.0002
        self.weight_decay = 0.0
        self.prob_hflip = 0.5
        self.zoom_prob = 0.0
        self.gpus = 0
        self.workers = 8
        self.workers_eval = 4
        self.val_check_interval = 10000      # validate (and keep the best checkpoint) every 10k steps
        self.check_val_every_n_epoch = None
        self.use_wandb = False
