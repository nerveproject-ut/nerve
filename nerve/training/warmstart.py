"""Start a DVS+Radar model from a trained DVS-only model of the same family.

The weights that read the new radar input channels are zero, so the new model initially computes exactly what
the DVS model computes; training then decides how much the radar contributes. A distance head, absent from
DVS-only models, is initialised by the trainer.

  rvt       VTEI (5 bins) -> VTEI + radar channels: the MaxViT stem gets zero weights for the extra inputs
            (Lightning checkpoint; the weights only, no optimizer state). The RVT recipes of the comparison
            start from the stage-1 model (recipes/rvt_*_pretrain.py) converted this way: rvt_*_radar.py with 7
            inputs, rvt_*_dvs.py with --in-channels 5 (the weights as they are).
  reyolov8  VTEI (5 bins) -> VTEI + radar channels: the first convolution gets zero weights for the extra inputs.
  yolox     PNG (pos, neg, mean) -> (pos, neg, radar): YOLOX's Focus stem sees 4 pixel-shifted copies of the 3
            channels; half of the mean channel's weights move to pos and neg, the radar weights are zero.

    python -m nerve.training.warmstart rvt DVS_CKPT OUT_CKPT --in-channels 7
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def _zero_extend(w0, n_in):
    w = torch.zeros(w0.shape[0], n_in, *w0.shape[2:], dtype=w0.dtype)
    w[:, :w0.shape[1]] = w0
    return w


def warmstart(family, src, dst, in_channels=6):
    if family == 'rvt':
        ck = torch.load(src, map_location='cpu', weights_only=False)
        sd = {k: v.clone() for k, v in ck['state_dict'].items()}
        key = 'mdl.backbone.stages.0.downsample_cf2cl.conv.weight'
        w0 = sd[key]
        if w0.shape[1] > in_channels:
            raise ValueError(f'{src}: the stem already reads {w0.shape[1]} channels')
        sd[key] = _zero_extend(w0, in_channels)
        x = torch.rand(1, in_channels, 32, 32)
        diff = (F.conv2d(x[:, :w0.shape[1]], w0) - F.conv2d(x, sd[key])).abs().max().item()
        torch.save({'state_dict': sd}, dst)
    elif family == 'reyolov8':
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'reyolov8'))  # the checkpoint pickles vendored classes
        ck = torch.load(src, map_location='cpu', weights_only=False)
        sd = {k: v.clone() for k, v in (ck.get('ema') or ck['model']).float().state_dict().items()}
        key = 'model.0.conv.weight'
        w0 = sd[key]
        if w0.shape[1] > in_channels:
            raise ValueError(f'{src}: the first convolution already reads {w0.shape[1]} channels')
        sd[key] = _zero_extend(w0, in_channels)
        x = torch.rand(1, in_channels, 16, 16)
        diff = (F.conv2d(x[:, :w0.shape[1]], w0) - F.conv2d(x, sd[key])).abs().max().item()
        torch.save({'model': sd}, dst)
    elif family == 'yolox':
        ck = torch.load(src, map_location='cpu', weights_only=False)
        sd = {k: v.clone() for k, v in ck['model'].items()}
        key = 'backbone.backbone.stem.conv.conv.weight'
        w0 = sd[key].clone()
        w = sd[key]
        if w.shape[1] != 12:
            raise ValueError(f'{src}: expected a Focus stem with 12 inputs, found {w.shape[1]}')
        for g in range(4):
            w[:, 3 * g] += 0.5 * w0[:, 3 * g + 2]
            w[:, 3 * g + 1] += 0.5 * w0[:, 3 * g + 2]
            w[:, 3 * g + 2] = 0
        x = torch.rand(1, 12, 16, 16)
        x_dvs, x_rad = x.clone(), x.clone()
        for g in range(4):
            x_dvs[:, 3 * g + 2] = 0.5 * (x[:, 3 * g] + x[:, 3 * g + 1])
            x_rad[:, 3 * g + 2] = torch.rand_like(x[:, 0]) * 255  # any radar value
        diff = (F.conv2d(x_dvs, w0) - F.conv2d(x_rad, w)).abs().max().item()
        torch.save({'model': sd, 'start_epoch': 0}, dst)
    else:
        raise ValueError(f'unknown family {family!r} (rvt, reyolov8, yolox)')
    if diff > 1e-4:
        raise RuntimeError(f'the warm-started model does not reproduce the DVS model (max abs diff {diff:.3g})')
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('family', choices=['rvt', 'reyolov8', 'yolox'])
    ap.add_argument('src', help='checkpoint of the trained DVS-only model')
    ap.add_argument('dst', help='output checkpoint (the pretrained weights of the DVS+Radar experiment)')
    ap.add_argument('--in-channels', type=int, default=6,
                    help='input channels of the DVS+Radar model (rvt / reyolov8; default 6 = one radar channel)')
    a = ap.parse_args()
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    diff = warmstart(a.family, a.src, a.dst, a.in_channels)
    print(f'saved {a.dst} (first layer reproduces the DVS model: max abs diff {diff:.2g})')


if __name__ == '__main__':
    main()
