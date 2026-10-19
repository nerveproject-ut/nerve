"""Evaluate a YOLOX checkpoint on the test (or val) split with YOLOX's tools/eval.py (COCO AP via pycocotools,
and the distance MAE for models with a distance head), passing exactly the overrides `nerve train` passed to
tools/train.py for the same experiment file (captured by running train_yolox with subprocess.run stubbed).

    python -m nerve.training.eval_yolox EXP_FILE CKPT LOG [--val] [--conf C] [--min-dist X --max-dist Y] [--ann NAME]
    e.g. python -m nerve.training.eval_yolox nerve/training/experiments/recipes/yolox_evk4_radar.py \\
             $NERVE_RUNS/yolox/yolox_evk4_radar/best_ckpt.pth yolox_evk4_radar_test.log
"""
import argparse
import os
import subprocess
import sys
from unittest import mock

from nerve.training.train import import_exp_from_file, train_yolox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp')
    ap.add_argument('ckpt')
    ap.add_argument('log')
    ap.add_argument('--val', action='store_true', help='evaluate on val instead of test')
    ap.add_argument('--min-dist', type=float, default=None)
    ap.add_argument('--max-dist', type=float, default=None)
    ap.add_argument('--ann', default=None, help='annotation file name for the evaluated split')
    ap.add_argument('-b', '--batch', type=int, default=64)
    ap.add_argument('--conf', type=float, default=None, help="confidence threshold (default: the experiment's test_conf)")
    args = ap.parse_args()

    exp = import_exp_from_file(args.exp)()
    config = exp.to_dict()
    if args.min_dist is not None:
        config['min_dist'] = args.min_dist
    if args.max_dist is not None:
        config['max_dist'] = args.max_dist
    if args.ann:
        config['val_ann' if args.val else 'test_ann'] = args.ann

    captured = {}

    def fake_run(cmd, cwd=None, env=None, **kw):
        captured.update(cmd=list(cmd), cwd=cwd, env=env)
        return mock.Mock(returncode=0)

    with mock.patch.object(subprocess, 'run', fake_run):
        train_yolox(config, argparse.Namespace())
    cmd = captured['cmd']
    # [python, tools/train.py, -f, exp, -b, N, ... flags ..., opts...]
    flags, opts, i = [], [], 2
    while i < len(cmd):
        if cmd[i] in ('-f', '-b', '-d', '-c', '-expn'):
            if cmd[i] in ('-f', '-d', '-expn'):
                flags += cmd[i:i + 2]
            i += 2
        elif cmd[i] in ('--fp16', '-o'):
            i += 1
        else:
            opts.append(cmd[i])
            i += 1
    conf = config['test_conf'] if args.conf is None else args.conf
    eval_cmd = [cmd[0], os.path.join(captured['cwd'], 'tools', 'eval.py'), *flags, '-b', str(args.batch),
                '-c', args.ckpt, '--conf', str(conf), '--nms', str(config['nmsthre'])]
    if not args.val:
        eval_cmd.append('--test')
    eval_cmd += opts
    print('$', ' '.join(eval_cmd), flush=True)
    with open(args.log, 'w') as log:
        # run outside the package: test mode dumps ./yolox_testdev_2017.json into the working directory
        rc = subprocess.run(eval_cmd, cwd=os.path.dirname(os.path.abspath(args.log)), env=captured['env'],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    print(open(args.log).read()[-3000:])
    sys.exit(rc)


if __name__ == '__main__':
    main()
