#!/usr/bin/env python3
"""
Zero-shot and few-shot evaluation script for ReYOLOv8 pretrained weights.

Usage:
    # Zero-shot evaluation (no training, just test pretrained weights)
    python eval_pretrained.py --weights /path/to/reyolov8n_pedro.pt --data /path/to/data.yaml --mode zero_shot
    
    # Few-shot evaluation info
    python eval_pretrained.py --mode info
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import torch
from ultralytics.yolo.utils import LOGGER, colorstr
from ultralytics.yolo.data.utils import check_det_dataset


def inspect_weights(weights_path):
    """Inspect pretrained weights to show model info."""
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"Inspecting weights: {weights_path}")
    LOGGER.info(f"{'='*60}")
    
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
    
    if isinstance(checkpoint, dict):
        LOGGER.info(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        if 'model' in checkpoint:
            model = checkpoint['model']
            if hasattr(model, 'names'):
                LOGGER.info(f"\nClasses in pretrained model:")
                for i, name in enumerate(model.names):
                    LOGGER.info(f"  {i}: {name}")
                LOGGER.info(f"\nTotal classes: {len(model.names)}")
            
            if hasattr(model, 'yaml'):
                LOGGER.info(f"\nModel config: {model.yaml.get('yaml_file', 'N/A')}")
                LOGGER.info(f"Number of classes (nc): {model.yaml.get('nc', 'N/A')}")
        
        if 'epoch' in checkpoint:
            LOGGER.info(f"\nTrained for {checkpoint['epoch']} epochs")
        
        if 'best_fitness' in checkpoint:
            LOGGER.info(f"Best fitness: {checkpoint['best_fitness']:.4f}")
    else:
        LOGGER.info("Checkpoint is a raw model (not a dict)")
        if hasattr(checkpoint, 'names'):
            LOGGER.info(f"Classes: {checkpoint.names}")


def checkpoint_class_names(weights_path):
    """Class names stored in a checkpoint ({index: name}), or None."""
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    model = ckpt.get('ema') or ckpt.get('model') if isinstance(ckpt, dict) else ckpt
    names = getattr(model, 'names', None)
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return names


def run_zero_shot_eval(args):
    """Run zero-shot evaluation using pretrained weights."""
    from val import EventVideoDetectionValidator
    from ultralytics.nn.autobackend import AutoBackendMemory
    from ultralytics.yolo.utils.torch_utils import select_device
    from ultralytics.yolo.cfg import get_cfg
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info(f"ZERO-SHOT EVALUATION")
    LOGGER.info(f"{'='*60}")
    LOGGER.info(f"Weights: {args.weights}")
    LOGGER.info(f"Data: {args.data}")
    LOGGER.info(f"Image size: {args.imgsz}")
    LOGGER.info(f"Channels: {args.channels}")
    LOGGER.info(f"Clip: length={args.clip_length}, stride={args.clip_stride}")
    LOGGER.info(f"{'='*60}\n")
    
    # Build video config
    video_config = {
        "clip_length": args.clip_length,
        "clip_stride": args.clip_stride,
        "channels": args.channels,
    }
    
    # --filter_class K: score the model's class K as the dataset's class 0 (person). The class
    # names stored in a checkpoint are not reliable: the PEDRo checkpoints store
    # {0: 'car', 1: 'pedestrian'} but detect pedestrians as class 0.
    names = checkpoint_class_names(args.weights)
    person_class = args.filter_class
    LOGGER.info(f"Model classes as stored in the checkpoint: {names}")
    if person_class is not None:
        LOGGER.info(f"Scoring model class {person_class} as dataset class 0")
    elif names and len(names) > 1:
        LOGGER.warning("The model has several classes and --filter_class is not set: only predictions "
                       "of class 0 can match the dataset's class 0")

    # Validator settings: the defaults of the vendored default.yaml, with these overrides
    from ultralytics.yolo.utils import DEFAULT_CFG
    val_args = get_cfg(DEFAULT_CFG, dict(
        mode='val', task='detect', data=args.data, split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers, conf=args.conf, iou=args.iou,
        max_det=args.max_det, half=args.half, plots=args.plots, save_json=False, save_hybrid=False,
        verbose=True, project=str(args.project), name=args.name, exist_ok=True,
        channels=args.channels, clip_length=args.clip_length, clip_stride=args.clip_stride,
        classes=None if person_class is None else [person_class],
    ))
    # the kept predictions are compared with the dataset's single class
    val_args.relabel_to = None if person_class is None else 0
    val_args.show_sequences = 3
    # NERVE sequences can hold more channels than the model takes (5 VTEI bins + the radar
    # channel): feed it the first `channels` of them
    val_args.select_channels = args.channels
    
    validator = EventVideoDetectionValidator(
        video_config=video_config,
        args=val_args
    )
    
    # Run validation
    results = validator(model=args.weights)
    
    LOGGER.info(f"\n{'='*60}")
    LOGGER.info("ZERO-SHOT RESULTS")
    LOGGER.info(f"{'='*60}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='ReYOLOv8 Zero-shot/Few-shot Evaluation')
    parser.add_argument('--weights', type=str, default=None, help='Path to pretrained weights (.pt)')
    parser.add_argument('--data', type=str, default=None, help='Path to data.yaml')
    parser.add_argument('--imgsz', type=int, default=346, help='Image size')
    parser.add_argument('--channels', type=int, default=5, help='Number of input channels')
    parser.add_argument('--clip_length', type=int, default=5, help='Clip length')
    parser.add_argument('--clip_stride', type=int, default=5, help='Clip stride')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--device', default='0', help='CUDA device')
    parser.add_argument('--workers', type=int, default=8, help='Dataloader workers')
    parser.add_argument('--conf', type=float, default=0.001, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.6, help='IoU threshold')
    parser.add_argument('--max_det', type=int, default=300, help='Max detections')
    parser.add_argument('--half', action='store_true', help='Use FP16')
    parser.add_argument('--plots', action='store_true', help='Save plots')
    parser.add_argument('--split', default='val', help='Dataset split (train/val/test)')
    parser.add_argument('--project', default='runs/zero_shot', help='Project directory')
    parser.add_argument('--name', default='eval', help='Experiment name')
    parser.add_argument('--mode', choices=['zero_shot', 'inspect', 'info'], default='info',
                        help='Mode: zero_shot (evaluate), inspect (show weight info), info (show usage)')
    parser.add_argument('--filter_class', type=int, default=None,
                        help="Model class scored as the dataset's person class (class 0); predictions "
                             "of other classes are ignored. PEDRo checkpoints: 0, Gen1: 1 (pedestrian)")
    
    args = parser.parse_args()
    
    if args.mode == 'info':
        print("""
╔══════════════════════════════════════════════════════════════╗
║           ReYOLOv8 Zero-Shot & Few-Shot Evaluation           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  ZERO-SHOT (No training, test pretrained weights directly):  ║
║  ─────────────────────────────────────────────────────────── ║
║  python eval_pretrained.py --mode zero_shot \\                ║
║      --weights /path/to/reyolov8n_pedro.pt \\                    ║
║      --data /path/to/your/data.yaml \\                        ║
║      --imgsz 346 --channels 5 \\                              ║
║      --clip_length 5 --clip_stride 5 \\                       ║
║      --filter_class 0                                        ║
║                                                              ║
║  --filter_class K scores the model's class K as the          ║
║  dataset's person class; other classes are ignored.          ║
║                                                              ║
║  INSPECT WEIGHTS (See what classes the model was trained on):║
║  ─────────────────────────────────────────────────────────── ║
║  python eval_pretrained.py --mode inspect \\                  ║
║      --weights /path/to/reyolov8n_pedro.pt                       ║
║                                                              ║
║  FEW-SHOT (Train with pretrained weights):                   ║
║  ─────────────────────────────────────────────────────────── ║
║  Set in your experiment file (e.g. reyolov8_detection.py):   ║
║      self.pretrained = '/path/to/reyolov8n_pedro.pt'         ║
║  Then run normal training with fewer epochs.                 ║
║                                                              ║
║  CLASS MAPPING:                                              ║
║  ─────────────────────────────────────────────────────────── ║
║  PEDRo checkpoints detect pedestrians as class 0 (although   ║
║  they store the names 0=car, 1=pedestrian).                  ║
║  Gen1 checkpoints: 0=car, 1=pedestrian.                      ║
║                                                              ║
║  INPUT MATCHING:                                             ║
║  ─────────────────────────────────────────────────────────── ║
║  The PEDRo and Gen1 checkpoints were trained on VTEI with 5  ║
║  bins over 50 ms: generate the dataset with that window      ║
║  (frame_period_ms 50). The *_rps checkpoints (trained with   ║
║  random polarity suppression) transfer much better: on the   ║
║  NERVE DAVIS test split reyolov8n_pedro_rps.pt reaches 22.0  ║
║  mAP50-95, reyolov8n_pedro.pt 12.7 (50 ms windows).          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
        """)
        return
    
    if args.mode == 'inspect':
        if not args.weights:
            print("Error: --weights required for inspect mode")
            return
        inspect_weights(args.weights)
        return
    
    if args.mode == 'zero_shot':
        if not args.weights or not args.data:
            print("Error: --weights and --data required for zero_shot mode")
            return
        run_zero_shot_eval(args)


if __name__ == '__main__':
    main()

