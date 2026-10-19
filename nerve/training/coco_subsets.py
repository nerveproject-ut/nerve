"""COCO AP (pycocotools) of saved test detections on a PNG dataset, overall and on radar-defined subsets.

This is the scorer of the reported YOLOv8 numbers (AP = mean over IoU 0.50:0.95, as COCO). Input: the COCO-format
predictions a YOLOv8 evaluation writes with --save-json (nerve/training/eval_yolov8.py; detections with a
"distance" field also get the distance MAE). Subsets (radar = the radar-only PNG of the same frame, 0 = no return):
  all | frames with / without any radar return | person boxes with / without radar inside the box |
  frames where radar falls inside some / every person box (all boxes of those frames count)
Box subsets keep every frame and ignore the other ground-truth boxes (a detection matched to an ignored box is
neither a true nor a false positive), as COCO does for its size classes.

    python -m nerve.training.coco_subsets DATASET_DIR DVS_SRC ti_radar NAME=predictions.json [NAME=... ...] [--only-all]
    e.g. python -m nerve.training.coco_subsets $NERVE_DATASETS/yolo_evk4 prophesee ti_radar \\
             dvs=runs/yolov8/yolov8_evk4_dvs_eval_test/predictions.json
"""
import argparse
import contextlib
import copy  # noqa: F401
import io
import json
import os
import sys

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument('dataset', help='dataset root with test/annotations/<DVS_SRC>.json and test/images/<RADAR_SRC>/')
_ap.add_argument('dvs_src', help='name of the DVS source, e.g. davis or prophesee')
_ap.add_argument('radar_src', help='name of the radar source, normally ti_radar')
_ap.add_argument('runs', nargs='+', metavar='NAME=PREDICTIONS.json')
_ap.add_argument('--only-all', action='store_true', help='score all test frames only')
_ap.add_argument('--json', metavar='OUT', help='also write the scores to OUT: {name: {subset: {ap, ap50, recall50, '
                 'distance_mae, distance_matched, distance_boxes, boxes}}}')
_args = _ap.parse_args()
D, dvs, rsrc = _args.dataset, _args.dvs_src, _args.radar_src
runs = [a.split('=', 1) for a in _args.runs]
gt = json.load(open(f'{D}/test/annotations/{dvs}.json'))
stem2id = {os.path.splitext(os.path.basename(im['file_name']))[0]: im['id'] for im in gt['images']}
by_img = {}
for a in gt['annotations']:
    by_img.setdefault(a['image_id'], []).append(a)

frame_has, box_has = {}, {}
for im in gt['images']:
    r = cv2.imread(f"{D}/test/images/{im['file_name'].replace(dvs + '/', rsrc + '/').replace('histogram_img', 'point_cloud_img')}",
                   cv2.IMREAD_UNCHANGED)
    if r.ndim == 3:
        r = r.max(2)
    on = r > 0
    h, w = on.shape
    frame_has[im['id']] = bool(on.any())
    for a in by_img.get(im['id'], []):
        x, y, bw, bh = a['bbox']
        r0, r1, c0, c1 = int(max(0, y)), int(min(h, y + bh + 1)), int(max(0, x)), int(min(w, x + bw + 1))
        box_has[a['id']] = bool(r1 > r0 and c1 > c0 and on[r0:r1, c0:c1].any())

IGN = 1e11            # area beyond the evaluated range -> ground truth ignored


def make_gt(keep_box):
    g = {'images': gt['images'], 'categories': [{'id': 1, 'name': 'person'}], 'annotations': []}
    for a in gt['annotations']:
        b = dict(a); b['category_id'] = 1; b['iscrowd'] = 0
        b['area'] = float(a['bbox'][2] * a['bbox'][3]) if keep_box(a) else IGN
        g['annotations'].append(b)
    c = COCO()
    c.dataset = g
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def score(cgt, dets, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):
        cdt = cgt.loadRes(dets) if dets else COCO()
        E = COCOeval(cgt, cdt, 'bbox')
        E.params.imgIds = img_ids
        E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ['all']
        E.evaluate(); E.accumulate()
    p = E.eval['precision'][:, :, 0, 0, -1]          # [IoU, recall]
    r = E.eval['recall'][:, 0, 0, -1]
    ap = lambda q: float(q[q > -1].mean()) if (q > -1).any() else float('nan')
    return ap(p) * 100, ap(p[0]) * 100, float(r[0]) * 100


all_ids = [im['id'] for im in gt['images']]
ids_r = [i for i in all_ids if frame_has[i]]
ids_n = [i for i in all_ids if not frame_has[i]]
n_box = len(gt['annotations']); n_box_r = sum(box_has.values())
n_r = sum(1 for a in gt['annotations'] if frame_has[a['image_id']])
n_in = {i: sum(box_has[a['id']] for a in by_img.get(i, [])) for i in all_ids}
ids_some = [i for i in all_ids if n_in[i] > 0]                                     # radar registers a person
ids_every = [i for i in all_ids if n_in[i] > 0 and n_in[i] == len(by_img[i])]      # ... every person of the frame
nb = lambda ids: sum(len(by_img.get(i, [])) for i in ids)
every_box = lambda a: True
with_radar = lambda a: box_has[a['id']]
subsets = [('all', every_box, all_ids, n_box),
           ('frames with radar', every_box, ids_r, n_r),
           ('frames without radar', every_box, ids_n, n_box - n_r),
           ('boxes with radar', with_radar, all_ids, n_box_r),
           ('boxes without radar', lambda a: not box_has[a['id']], all_ids, n_box - n_box_r),
           ('radar on some person', every_box, ids_some, nb(ids_some)),
           ('radar on every person', every_box, ids_every, nb(ids_every))]


def distance_mae(dets_by_img, keep, ids):
    """Mean absolute distance error over the ground-truth boxes of the subset that have a known distance and a
    detection with IoU >= 0.5 (the highest-scoring such detection is used). Returns (MAE, boxes matched, boxes)."""
    ids = set(ids); errs = []; n = 0
    for i in ids:
        gts = [a for a in by_img.get(i, []) if keep(a) and a.get('avg_distance', -1) > 0]
        if not gts:
            continue
        n += len(gts)
        d = dets_by_img.get(i)
        if d is None:
            continue
        b, dist = d
        for a in gts:
            x, y, w, h = a['bbox']
            iw = np.clip(np.minimum(b[:, 0] + b[:, 2], x + w) - np.maximum(b[:, 0], x), 0, None)
            ih = np.clip(np.minimum(b[:, 1] + b[:, 3], y + h) - np.maximum(b[:, 1], y), 0, None)
            iou = iw * ih / (b[:, 2] * b[:, 3] + w * h - iw * ih + 1e-9)
            hit = np.nonzero(iou >= 0.5)[0]
            if len(hit):
                errs.append(abs(dist[hit[0]] - a['avg_distance']))        # detections are sorted by score
    return (float(np.mean(errs)) if errs else float('nan')), len(errs), n
print(f"{os.path.basename(D)} test: {len(all_ids)} frames ({len(ids_r)} with radar; radar on some person {len(ids_some)}, "
      f"on every person {len(ids_every)}), {n_box} boxes ({n_box_r} with radar inside)")
print(f"{'subset':22s} {'boxes':>6s}  " + '  '.join(f"{n:>32s}" for n, _ in runs))
print(f"{'':22s} {'':>6s}  " + '  '.join(f"{'AP / AP50 / recall50 / dist MAE':>32s}" for _ in runs))
res, res_dist = {}, {}
for name, pj in runs:
    dets = []
    for d in json.load(open(pj)):
        i = d['image_id']
        i = stem2id.get(i, i) if isinstance(i, str) else i
        dets.append({'image_id': i, 'category_id': 1, 'bbox': d['bbox'], 'score': d['score']})
        if 'distance' in d:
            dets[-1]['distance'] = d['distance']
    res[name] = dets
    if dets and 'distance' in dets[0]:
        g = {}
        for d in sorted(dets, key=lambda d: -d['score']):
            g.setdefault(d['image_id'], []).append(d)
        res_dist[name] = {i: (np.array([d['bbox'] for d in v], np.float32), np.array([d['distance'] for d in v], np.float32))
                          for i, v in g.items()}
scores = {name: {} for name, _ in runs}
for sname, keep, ids, nb in (subsets[:1] if _args.only_all else subsets):
    cells = []
    cgt = make_gt(keep)
    for name, _ in runs:
        ap, ap50, rec = score(cgt, res[name], ids)
        scores[name][sname] = {'ap': ap, 'ap50': ap50, 'recall50': rec, 'boxes': nb}
        if name in res_dist:
            m, matched, n = distance_mae(res_dist[name], keep, ids)
            scores[name][sname].update(distance_mae=m, distance_matched=matched, distance_boxes=n)
            mae = f"{m:5.2f} m"
        else:
            mae = '    -  '
        cells.append(f"{ap:6.1f} /{ap50:6.1f} /{rec:6.1f} / {mae}")
    print(f"{sname:22s} {nb:6d}  " + '  '.join(f"{c:>32s}" for c in cells), flush=True)
if _args.json:
    with open(_args.json, 'w') as f:
        json.dump(scores, f, indent=1)
