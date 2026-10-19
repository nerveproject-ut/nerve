"""Evaluate an RVT checkpoint on the test (or val) split, reusing the full config the training run saved
(hparams.yaml), i.e. what nerve/training/rvt/validation.py does with the Hydra config composed by hand.
Prints and writes test/AP (COCO, pycocotools via RVT's evaluator) and, for distance models, the distance metrics.

    python -m nerve.training.eval_rvt CKPT OUT_JSON [--run-dir DIR | --hparams FILE] [--split test|val] [--data-path PATH]

CKPT is the best checkpoint the training printed ("Best model: <project>/<group>/<id>/checkpoints/....ckpt");
the run's hparams.yaml is looked up in <project>/runs/<group>/<id>/ unless --run-dir or --hparams is given.
For a checkpoint downloaded on its own, pass its hparams.yaml with --hparams and the dataset with --data-path.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rvt'))  # RVT's own packages (config, ...)

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf, open_dict

from config.modifier import dynamically_modify_train_config
from nerve.training.rvt.modules.utils.fetch import fetch_data_module, fetch_model_module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('out_json')
    ap.add_argument('--run-dir', default=None, help='directory with the hparams.yaml of the training run')
    ap.add_argument('--hparams', default=None, help="the training run's hparams.yaml (instead of --run-dir)")
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--data-path', default=None, help='evaluate on another dataset with the same layout')
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()

    run_dir = args.run_dir
    if run_dir is None:  # <project>/<group>/<id>/checkpoints/x.ckpt -> <project>/runs/<group>/<id>
        run = os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt)))
        group, project = os.path.dirname(run), os.path.dirname(os.path.dirname(run))
        run_dir = os.path.join(project, 'runs', os.path.basename(group), os.path.basename(run))
    config = OmegaConf.load(args.hparams or os.path.join(run_dir, 'hparams.yaml'))
    with open_dict(config):
        config.checkpoint = args.ckpt
        config.use_test_set = args.split == 'test'
        config.batch_size.eval = args.batch_size
        config.hardware.gpus = 0
        if args.data_path:
            config.dataset.path = args.data_path
        if config.dataset.name not in ('gen1', 'gen4'):
            config.dataset.name = 'nerve'  # any other dataset name is read as the NERVE dataset
    dynamically_modify_train_config(config)

    data_module = fetch_data_module(config=config)
    module = fetch_model_module(config=config)
    module = type(module).load_from_checkpoint(args.ckpt, weights_only=False, **{'full_config': config})
    # the module logs the Prophesee/distance metrics through self.logger
    logger = pl.loggers.CSVLogger(save_dir=os.path.join(os.path.dirname(os.path.abspath(args.out_json)), 'rvt_eval_logs'))
    trainer = pl.Trainer(accelerator='gpu', devices=[0], logger=logger, precision=config.training.precision,
                         enable_checkpointing=False)
    with torch.inference_mode():
        fn = trainer.test if args.split == 'test' else trainer.validate
        res = fn(model=module, datamodule=data_module)
    out = {k: float(v) for k, v in res[0].items()}
    json.dump(out, open(args.out_json, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
