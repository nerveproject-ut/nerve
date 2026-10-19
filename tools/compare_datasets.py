"""
Compare two datasets made by ``nerve generate`` file by file and report every difference.

    python tools/compare_datasets.py A B [--ignore GLOB ...]

Both directory trees must hold the same files, empty directories and symlinks. Files are compared by
content: COCO/JSON files as parsed objects, HDF5 files dataset by dataset (shape, dtype, chunking,
filters, attributes and values; chunks are compared compressed first and decompressed only if their
bytes differ), .npy/.npz arrays element by element (object arrays too), data*.yaml with each dataset's
own path replaced, everything else (PNG, txt) byte by byte. Exit code 0 if the datasets are the same.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from collections import Counter

import numpy as np


def tree(root, ignore):
    entries = {}
    for d, dirs, files in os.walk(root):
        rel_d = os.path.relpath(d, root)
        for name in dirs + files:
            p = os.path.join(d, name)
            rel = os.path.normpath(os.path.join(rel_d, name))
            if any(fnmatch.fnmatch(rel, g) for g in ignore):
                continue
            if os.path.islink(p):
                entries[rel] = ('link', os.readlink(p))
            elif os.path.isdir(p):
                entries[rel] = ('dir', None)
            else:
                entries[rel] = ('file', None)
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
    return entries


def same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == object:
        return all(same_value(x, y) for x, y in zip(a.ravel(), b.ravel()))
    if a.dtype.names:
        return all(same_array(a[n], b[n]) for n in a.dtype.names)
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def same_value(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and same_array(x, y)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same_value(p, q) for p, q in zip(x, y))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same_value(x[k], y[k]) for k in x)
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return type(x) is type(y) and x == y


def compare_h5(pa, pb):
    import h5py
    import hdf5plugin  # noqa: F401 (Blosc filter)
    problems = []
    with h5py.File(pa, 'r') as fa, h5py.File(pb, 'r') as fb:
        names_a, names_b = [], []
        fa.visit(names_a.append)
        fb.visit(names_b.append)
        if sorted(names_a) != sorted(names_b):
            return [f'objects differ: {sorted(set(names_a) ^ set(names_b))[:5]}']
        for name in sorted(names_a):
            oa, ob = fa[name], fb[name]
            if set(oa.attrs) != set(ob.attrs) or \
                    not all(same_value(oa.attrs[k], ob.attrs[k]) for k in oa.attrs):
                problems.append(f'{name}: attributes differ')
            if not isinstance(oa, h5py.Dataset):
                continue
            if (oa.shape, oa.dtype, oa.chunks, oa.compression, oa.compression_opts) != \
                    (ob.shape, ob.dtype, ob.chunks, ob.compression, ob.compression_opts):
                problems.append(f'{name}: {oa.shape} {oa.dtype} chunks {oa.chunks} vs '
                                f'{ob.shape} {ob.dtype} chunks {ob.chunks}')
                continue
            if oa.chunks is None:
                if not same_array(oa[()], ob[()]):
                    problems.append(f'{name}: values differ')
                continue
            n = oa.id.get_num_chunks()
            if n != ob.id.get_num_chunks():
                problems.append(f'{name}: {n} vs {ob.id.get_num_chunks()} chunks stored')
                continue
            for i in range(n):
                ca, cb = oa.id.get_chunk_info(i), ob.id.get_chunk_info(i)
                if ca.chunk_offset != cb.chunk_offset:
                    problems.append(f'{name}: chunk {i} at {ca.chunk_offset} vs {cb.chunk_offset}')
                    break
                ra, rb = oa.id.read_direct_chunk(ca.chunk_offset), ob.id.read_direct_chunk(cb.chunk_offset)
                if ra == rb:
                    continue
                sl = tuple(slice(o, o + c) for o, c in zip(ca.chunk_offset, oa.chunks))
                if not same_array(oa[sl], ob[sl]):
                    problems.append(f'{name}: values differ in the chunk at {ca.chunk_offset}')
                    break
    return problems


def compare_file(pa, pb, root_a, root_b):
    name = os.path.basename(pa)
    ext = os.path.splitext(name)[1].lower()
    if ext == '.json':
        with open(pa) as f:
            a = json.load(f)
        with open(pb) as f:
            b = json.load(f)
        return 'json', ([] if same_value(a, b) else ['contents differ'])
    if ext in ('.h5', '.hdf5'):
        return 'h5', compare_h5(pa, pb)
    if ext == '.npy':
        a, b = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
        return 'npy', ([] if same_array(a, b) else ['arrays differ'])
    if ext == '.npz':
        with np.load(pa, allow_pickle=True) as a, np.load(pb, allow_pickle=True) as b:
            if sorted(a.files) != sorted(b.files):
                return 'npz', [f'keys {a.files} vs {b.files}']
            bad = [k for k in a.files if not same_array(a[k], b[k])]
        return 'npz', [f'{k} differs' for k in bad]
    with open(pa, 'rb') as f:
        a = f.read()
    with open(pb, 'rb') as f:
        b = f.read()
    if ext in ('.yaml', '.yml'):  # data.yaml holds the dataset's absolute path
        a = a.replace(os.path.realpath(root_a).encode(), b'<ROOT>')
        b = b.replace(os.path.realpath(root_b).encode(), b'<ROOT>')
    return ext.lstrip('.') or 'other', ([] if a == b else ['bytes differ'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--ignore', nargs='*', default=[], metavar='GLOB',
                    help='relative paths to leave out (fnmatch patterns)')
    ap.add_argument('--max-report', type=int, default=30)
    args = ap.parse_args()

    ta, tb = tree(args.a, args.ignore), tree(args.b, args.ignore)
    differences = []
    only_a, only_b = sorted(set(ta) - set(tb)), sorted(set(tb) - set(ta))
    differences += [f'only in A: {p}' for p in only_a] + [f'only in B: {p}' for p in only_b]
    counts = Counter()
    for rel in sorted(set(ta) & set(tb)):
        (ka, va), (kb, vb) = ta[rel], tb[rel]
        if ka != kb or va != vb:
            differences.append(f'{rel}: {ka} {va or ""} vs {kb} {vb or ""}')
            continue
        if ka != 'file':
            counts[ka] += 1
            continue
        kind, problems = compare_file(os.path.join(args.a, rel), os.path.join(args.b, rel), args.a, args.b)
        counts[kind] += 1
        differences += [f'{rel}: {p}' for p in problems]

    print(f'A: {args.a}\nB: {args.b}')
    print('compared: ' + ', '.join(f'{n} {k}' for k, n in sorted(counts.items())))
    if differences:
        print(f'{len(differences)} difference(s):')
        for d in differences[:args.max_report]:
            print(f'  {d}')
        if len(differences) > args.max_report:
            print(f'  ... and {len(differences) - args.max_report} more')
        print('DIFFERENT')
        sys.exit(1)
    print('IDENTICAL')


if __name__ == '__main__':
    main()
