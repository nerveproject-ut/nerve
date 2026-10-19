"""Train and score the two arms of the DVS-only vs DVS+Radar comparison over several seeds.

For a model family and camera, every seed trains the DVS-only arm (recipes/<model>_<camera>_dvs.py) and the
DVS+Radar arm (recipes/<model>_<camera>_radar.py) with `nerve train --seed N`, scores the checkpoint that training
chose on the validation split on the test split, and writes $NERVE_RUNS/compare/<model>_<camera>_<arm>_seed<N>.json.
The two recipes of a pair differ only in the radar input. For RVT, every seed first trains a DVS detector
(recipes/rvt_<camera>_pretrain.py); both arms continue from it (the radar arm with zero weights for its radar
channels, see nerve.training.warmstart).

    python -m nerve.training.compare run MODEL CAMERA [--seeds 0 1 2]     # both arms, every seed, then the summary
    python -m nerve.training.compare train MODEL CAMERA ARM --seed N      # one training (ARM dvs or radar; rvt: pretrain)
    python -m nerve.training.compare test MODEL CAMERA ARM --seed N       # score its checkpoint on the test split
    python -m nerve.training.compare summary [MODEL [CAMERA]]             # table of the scored runs

MODEL is yolov8, yolox, reyolov8 or rvt and CAMERA davis or evk4. Finished steps are skipped (--force redoes them).
Paths come from $NERVE_DATASETS and $NERVE_RUNS, as in the recipes; logs go to $NERVE_RUNS/compare/logs/.
--recipes DIR uses the recipe files of another directory (same names, e.g. shortened copies for a smoke test).

Metrics, on the test split: COCO AP (IoU 0.50:0.95) and AP50 as each family's evaluator computes them (YOLOv8:
pycocotools on the saved detections, nerve.training.coco_subsets; YOLOX and RVT: their COCO evaluators; ReYOLOv8: its
validator on 11-frame clips and on whole sequences), and the mean absolute error of the distance head (m).
Same seed, same code, data, software and GPU type: the same run (RVT included, checked on 600-step runs).
"""
import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODELS = ('yolov8', 'yolox', 'reyolov8', 'rvt')
CAMERAS = ('davis', 'evk4')
ARMS = ('dvs', 'radar')
TRAINING = Path(__file__).resolve().parent
RECIPES = Path(os.environ.get('NERVE_COMPARE_RECIPES', TRAINING / 'experiments' / 'recipes'))
DATASET_PREFIX = {'yolov8': 'yolo', 'yolox': 'yolo', 'reyolov8': 'reyolo', 'rvt': 'rvt'}
DVS_SOURCE = {'davis': 'davis', 'evk4': 'prophesee'}
METRIC = {'yolov8': 'COCO AP (pycocotools)', 'yolox': 'COCO AP (YOLOX evaluator)',
          'reyolov8': 'mAP50-95 (ReYOLOv8 validator)', 'rvt': 'COCO AP (RVT evaluator)'}


def runs_dir() -> Path:
    return Path(os.environ.get('NERVE_RUNS', 'runs')).resolve()


def datasets_dir() -> Path:
    return Path(os.environ.get('NERVE_DATASETS', 'datasets')).resolve()


def out_dir() -> Path:
    d = runs_dir() / 'compare'
    (d / 'logs').mkdir(parents=True, exist_ok=True)
    return d


def recipe(model, camera, arm) -> Path:
    p = RECIPES / f'{model}_{camera}_{arm}.py'
    if not p.exists():
        sys.exit(f'no recipe {p}')
    return p


def run_name(model, camera, arm, seed) -> str:
    """`nerve train --seed N` names the run <experiment>_seed<N>; the recipes name their experiment like the file."""
    return f'{model}_{camera}_{arm}_seed{seed}'


def _run(cmd, log, cwd=None):
    cmd = [str(c) for c in cmd]
    print(f'$ {" ".join(cmd)}\n  log: {log}', flush=True)
    t0 = time.time()
    with open(log, 'a') as f:
        f.write(f'\n$ {" ".join(cmd)}\n')
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd).returncode
    print(f'  exit {rc} after {(time.time() - t0) / 3600:.2f} h', flush=True)
    if rc:
        sys.exit(f'failed (exit {rc}); see {log}')


def best_checkpoint(model, camera, arm, seed):
    """The checkpoint the training chose on the validation split."""
    name, runs = run_name(model, camera, arm, seed), runs_dir()
    if model in ('yolov8', 'reyolov8'):
        p = runs / model / name / 'weights' / 'best.pt'
    elif model == 'yolox':
        p = runs / 'yolox' / name / 'best_ckpt.pth'
    else:  # RVT: <project>/<experiment>_<dataset>/<run id>/checkpoints/ holds the best and the last_* checkpoint
        found = [Path(c) for c in glob.glob(str(runs / 'rvt' / f'{name}_*' / '*' / 'checkpoints' / '*.ckpt'))
                 if not Path(c).name.startswith('last')]
        p = max(found, key=lambda c: c.stat().st_mtime) if found else None
    return p if p is not None and p.exists() else None


def _trained(model, camera, arm, seed):
    f = out_dir() / 'logs' / f'{run_name(model, camera, arm, seed)}.train.json'
    return json.load(open(f)) if f.exists() else None


def _rvt_start(camera, arm, seed) -> Path:
    """Stage 2 of RVT starts from this seed's stage-1 DVS detector: as it is (dvs) or with 2 zero radar inputs (radar)."""
    train('rvt', camera, 'pretrain', seed)
    src = Path(_trained('rvt', camera, 'pretrain', seed)['checkpoint'])
    channels = 7 if arm == 'radar' else 5
    dst = runs_dir() / 'rvt' / 'warmstart' / f'rvt_{camera}_{arm}{channels}_seed{seed}.ckpt'
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        from nerve.training.warmstart import warmstart
        dst.parent.mkdir(parents=True, exist_ok=True)
        diff = warmstart('rvt', str(src), str(dst), channels)
        print(f'warm start {dst} from {src} (first layer reproduces the stage-1 model: max abs diff {diff:.2g})')
    return dst


def train(model, camera, arm, seed, force=False):
    name = run_name(model, camera, arm, seed)
    done = _trained(model, camera, arm, seed)
    if done and not force:
        print(f'{name}: trained ({done["checkpoint"]})')
        return
    cmd = [sys.executable, '-m', 'nerve.cli', 'train', '--config', recipe(model, camera, arm), '--seed', seed,
           '--no-wandb']
    if model == 'rvt' and arm in ARMS:
        cmd += ['--pretrained', _rvt_start(camera, arm, seed)]
    t0 = time.strftime('%Y-%m-%d %H:%M:%S')
    _run(cmd, out_dir() / 'logs' / f'{name}.train.log')
    ckpt = best_checkpoint(model, camera, arm, seed)
    if ckpt is None:
        sys.exit(f'{name}: training finished but its best checkpoint was not found')
    info = {'run': name, 'checkpoint': str(ckpt), 'recipe': str(recipe(model, camera, arm)), 'seed': seed,
            'started': t0, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(out_dir() / 'logs' / f'{name}.train.json', 'w') as f:
        json.dump(info, f, indent=1)
    print(f'{name}: best checkpoint {ckpt}')


def _rounded(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    return x


def _num(pattern, text, scale=1.0):
    m = re.search(pattern, text)
    return float(m.group(1)) * scale if m else None


def test(model, camera, arm, seed, force=False, workers=None):
    name = run_name(model, camera, arm, seed)
    out = out_dir() / f'{name}.json'
    if out.exists() and not force:
        print(f'{name}: scored ({out})')
        return json.load(open(out))
    info = _trained(model, camera, arm, seed)
    if info is None:
        sys.exit(f'{name}: not trained yet (python -m nerve.training.compare train {model} {camera} {arm} --seed {seed})')
    ckpt, rec = info['checkpoint'], recipe(model, camera, arm)
    log = out_dir() / 'logs' / f'{name}.test.log'
    work = out_dir() / f'{model}_eval' / name   # one directory per run: the evaluators write fixed file names
    work.mkdir(parents=True, exist_ok=True)
    result = {'model': model, 'camera': camera, 'arm': arm, 'seed': seed, 'split': 'test', 'metric': METRIC[model],
              'checkpoint': ckpt, 'recipe': str(rec)}
    if model == 'yolov8':
        w = ['--workers', str(workers)] if workers else []
        _run([sys.executable, '-m', 'nerve.training.eval_yolov8', '-f', rec, '-c', ckpt, '--test', '--save-json',
              '--name', name, *w], log)
        pred = runs_dir() / 'yolov8' / f'{name}_eval_test' / 'predictions.json'
        scores = work / 'coco_subsets.json'
        _run([sys.executable, '-m', 'nerve.training.coco_subsets', datasets_dir() / f'yolo_{camera}', DVS_SOURCE[camera],
              'ti_radar', f'{name}={pred}', '--only-all', '--json', scores], log)
        s = json.load(open(scores))[name]['all']
        result.update(ap=s['ap'], ap50=s['ap50'], distance_mae=s.get('distance_mae'), predictions=str(pred))
    elif model == 'yolox':
        ylog = work / 'test.log'
        _run([sys.executable, '-m', 'nerve.training.eval_yolox', rec, ckpt, ylog], log)
        text = open(ylog).read()
        result.update(
            ap=_num(r'Average Precision\s+\(AP\) @\[ IoU=0\.50:0\.95 \| area=\s*all \| maxDets=100 \] = ([\d.]+)', text, 100),
            ap50=_num(r'Average Precision\s+\(AP\) @\[ IoU=0\.50\s+\| area=\s*all \| maxDets=100 \] = ([\d.]+)', text, 100),
            distance_mae=_num(r'\n\s*MAE:\s+([\d.]+) m', text))
        if result['ap'] is None:
            sys.exit(f'{name}: no COCO AP in {ylog}')
    elif model == 'reyolov8':
        modes = {}
        for mode in ('clip', 'sequential'):
            cmd = [sys.executable, TRAINING / 'reyolov8' / 'eval_reyolov8_distance.py', '-f', rec, '-c', ckpt,
                   '--split', 'test', '--save-json', '--project', work, '--name', mode, '--exist_ok']
            if workers:
                cmd += ['--workers', str(workers)]
            if mode == 'sequential':
                cmd.append('--sequential')
            _run(cmd, log)
            r = json.load(open(work / mode / 'eval_results.json'))
            modes[mode] = {'ap': 100 * r['metrics/mAP50-95(B)'], 'ap50': 100 * r['metrics/mAP50(B)'],
                           'distance_mae': r.get('distance/MAE')}
        result.update(modes=modes)
    else:
        js = work / 'test.json'
        _run([sys.executable, '-m', 'nerve.training.eval_rvt', ckpt, js, '--split', 'test'], log)
        r = json.load(open(js))
        result.update(ap=100 * r['test/AP'], ap50=100 * r['test/AP_50'], distance_mae=r.get('test/distance/MAE'))
    result = _rounded(result)
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'{name}: ' + json.dumps({k: result[k] for k in ('ap', 'ap50', 'distance_mae', 'modes') if k in result}))
    return result


def _mean_sd(xs):
    if not xs:
        return '-'
    return f'{statistics.mean(xs):.1f} ± {statistics.stdev(xs):.1f}' if len(xs) > 1 else f'{xs[0]:.1f}'


def summary(model=None, camera=None):
    rows = []
    for f in sorted(out_dir().glob('*_seed*.json')):
        r = json.load(open(f))
        if (model and r['model'] != model) or (camera and r['camera'] != camera) or r['arm'] not in ARMS:
            continue
        for mode, s in (r['modes'].items() if 'modes' in r else [(None, r)]):
            rows.append((r['model'], r['camera'], mode, r['arm'], r['seed'], s))
    if not rows:
        print(f'no scored runs in {out_dir()}')
        return
    print(f'Test split; each seed trains both arms; difference = DVS+Radar - DVS-only of the same seed.\n')
    print('| Model | Camera | Seeds | DVS-only | DVS+Radar | Difference (per seed) | DVS+Radar better | '
          'Distance MAE DVS-only / DVS+Radar | Metric |')
    print('|---|---|---|---|---|---|---|---|---|')
    keys = sorted({(m, c, mode) for m, c, mode, *_ in rows}, key=lambda k: (MODELS.index(k[0]), CAMERAS.index(k[1]), str(k[2])))
    for m, c, mode in keys:
        arm = {a: {s: v for mm, cc, md, aa, s, v in rows if (mm, cc, md, aa) == (m, c, mode, a)} for a in ARMS}
        seeds = sorted(set(arm['dvs']) & set(arm['radar']))
        dvs = [arm['dvs'][s]['ap'] for s in seeds]
        rad = [arm['radar'][s]['ap'] for s in seeds]
        diff = [b - a for a, b in zip(dvs, rad)]
        mae = lambda a: [arm[a][s]['distance_mae'] for s in seeds if arm[a][s].get('distance_mae') is not None]
        mae_d, mae_r = mae('dvs'), mae('radar')
        label = {'yolov8': 'YOLOv8n', 'yolox': 'YOLOX-Tiny', 'reyolov8': 'ReYOLOv8n', 'rvt': 'RVT-Tiny'}[m]
        if mode:
            label += f', {"clips" if mode == "clip" else "sequential"}'
        cam = {'davis': 'DAVIS346', 'evk4': 'EVK4'}[c]
        per_seed = ', '.join(f'{d:+.1f}' for d in diff)
        avg = f'{statistics.mean(diff):+.1f} ({per_seed})' if diff else '-'
        wins = f'{sum(d > 0 for d in diff)} of {len(diff)}' if diff else '-'
        maes = (f'{statistics.mean(mae_d):.2f} / {statistics.mean(mae_r):.2f} m' if mae_d and mae_r else '-')
        print(f'| {label} | {cam} | {",".join(map(str, seeds)) or "-"} | {_mean_sd(dvs)} | {_mean_sd(rad)} | {avg} | '
              f'{wins} | {maes} | {METRIC[m]} |')
        lonely = sorted((set(arm['dvs']) ^ set(arm['radar'])))
        if lonely:
            print(f'|  |  | (seeds {",".join(map(str, lonely))} have one arm only) |  |  |  |  |  |  |')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'train', 'test'):
        p = sub.add_parser(name)
        p.add_argument('model', choices=MODELS)
        p.add_argument('camera', choices=CAMERAS)
        if name == 'run':
            p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
            p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
        else:
            p.add_argument('arm', choices=ARMS + ('pretrain',))
            p.add_argument('--seed', type=int, default=1, help='seed of the run (default 1, as in nerve train)')
        p.add_argument('--force', action='store_true', help='redo finished steps')
        if name != 'train':
            p.add_argument('--workers', type=int, default=None, help='dataloader workers of the evaluation')
    p = sub.add_parser('summary')
    p.add_argument('model', nargs='?', choices=MODELS)
    p.add_argument('camera', nargs='?', choices=CAMERAS)
    ap.add_argument('--recipes', default=None, help='directory with the recipe files (default: the bundled recipes)')
    a = ap.parse_args(argv)
    if a.recipes:
        global RECIPES
        RECIPES = Path(a.recipes).resolve()
        os.environ['NERVE_COMPARE_RECIPES'] = str(RECIPES)

    if a.cmd == 'summary':
        summary(a.model, a.camera)
    elif a.cmd == 'train':
        if a.arm == 'pretrain' and a.model != 'rvt':
            sys.exit('only RVT has a pretraining stage')
        train(a.model, a.camera, a.arm, a.seed, a.force)
    elif a.cmd == 'test':
        if a.arm == 'pretrain':
            sys.exit('the comparison scores the dvs and radar arms')
        test(a.model, a.camera, a.arm, a.seed, a.force, a.workers)
    else:
        for seed in a.seeds:
            for arm in a.arms:
                train(a.model, a.camera, arm, seed, a.force)
                test(a.model, a.camera, arm, seed, a.force, a.workers)
        summary(a.model, a.camera)


if __name__ == '__main__':
    main()
