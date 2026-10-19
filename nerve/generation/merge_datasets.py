"""
Merge datasets made by ``nerve generate`` into one dataset.

``nerve generate --jobs N`` generates every session into a part of its own and merges the parts with
:func:`merge` (see :mod:`nerve.generation.parallel`). The command line below appends one generated
split to another::

    python -m nerve.generation.merge_datasets --source other/train --target dataset/train --add

The result is the dataset that generating the sessions one after another would have given. The
frames (PNG and single-frame formats) or sequences (ReYOLOv8, RVT) of each part follow those of the
parts before it: their index is shifted in the file names and in the COCO image ids and file names,
and the annotation ids are numbered on.

The merged split is built next to the target (``<target>.nerve-merging``) from hard links, or copies
where the file system has none, and then renamed into place. Files of an existing target are never
written to, and a merge that fails or is interrupted leaves the target as it was (the next merge
cleans up after it). Hard links share their data: a merged file changed in place changes in the part
too (``nerve generate`` deletes its parts after the merge).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import sys

# Data files carry the index of their frame or sequence (= COCO image id) before the extension, e.g.
# histogram_img__0000000012.png, point_cloud_img__0000000012.png, sequence_00_subseq_0000012.h5;
# RVT keeps one directory per sequence (sequence_000012/).
INDEX = re.compile(r'(\d+)(?=\.\w+$)')
SEQUENCE_DIR = re.compile(r'^sequence_(\d+)$')

# Written into the merged split; tells a repeated merge that this one already went through.
MERGE_MARKER = '.nerve_merge'

# os.link fails with these where the file system (or its configuration) has no hard links
_NO_HARD_LINKS = {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP,
                  getattr(errno, 'EOPNOTSUPP', errno.ENOTSUP)}


class MergeError(RuntimeError):
    """The datasets cannot be merged as they are; the target was not changed."""


def layout_of(split_dir: str) -> str | None:
    """'rvt' (sequence_NNNNNN/ directories), 'indexed' (annotations/, data/, labels/), or None if empty."""
    if not os.path.isdir(split_dir):
        return None
    names = os.listdir(split_dir)
    if any(SEQUENCE_DIR.match(n) and os.path.isdir(os.path.join(split_dir, n)) for n in names):
        return 'rvt'
    if 'annotations' in names or 'data' in names:
        return 'indexed'
    return None


def index_of(name: str, pattern=INDEX) -> int | None:
    m = pattern.search(name)
    return None if m is None else int(m.group(1))


def shift(name: str, offset: int, pattern=INDEX) -> str:
    """name with its index moved by offset, keeping the zero padding (as str(index).zfill(width) does)."""
    m = pattern.search(name)
    if m is None:
        raise MergeError(f'no index in {name!r}')
    digits = m.group(1)
    return name[:m.start(1)] + str(int(digits) + offset).zfill(len(digits)) + name[m.end(1):]


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _write_json(path, obj):
    """Write a new file (never into an existing one, which may be a hard link into another dataset)."""
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)  # as LabelWriter.write_file writes them
    os.replace(tmp, path)


def next_index(split_dir: str, layout: str, first_modality: str | None = None) -> int:
    """The index that appending to split_dir continues with.

    With first_modality (the 'data' of the template's first source) this is the rule of
    ``nerve generate --add``: the last image id of that stream's COCO file + 1. Without it (datasets of
    unknown templates), the index after every index in use. RVT: after the highest sequence.
    """
    if not os.path.isdir(split_dir):
        return 0
    if layout == 'rvt':
        found = [index_of(n, SEQUENCE_DIR) for n in os.listdir(split_dir)]
        found = [i for i in found if i is not None]
        return max(found) + 1 if found else 0
    if first_modality is not None:
        path = os.path.join(split_dir, 'annotations', first_modality + '.json')
        if not os.path.isfile(path):
            return 0
        images = _load_json(path)['images']
        return images[-1]['id'] + 1 if images else 0
    nxt = 0
    ann_dir = os.path.join(split_dir, 'annotations')
    for f in sorted(os.listdir(ann_dir)) if os.path.isdir(ann_dir) else []:
        if f.endswith('.json'):
            nxt = max([nxt] + [img['id'] + 1 for img in _load_json(os.path.join(ann_dir, f))['images']])
    for sub in ('data', 'labels'):
        for _, _, files in os.walk(os.path.join(split_dir, sub)):
            for f in files:
                i = index_of(f)
                if i is not None:
                    nxt = max(nxt, i + 1)
    return nxt


def _link(src, dst, copy=False):
    """Hard-link src to the new path dst (copy where hard links are not possible); never overwrites."""
    if not copy:
        try:
            os.link(src, dst)
            return
        except FileExistsError:
            raise
        except OSError as e:
            if e.errno not in _NO_HARD_LINKS:
                raise
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, 'File exists', dst)
    shutil.copy2(src, dst)


def _mirror(src, dst, copy=False, skip=()):
    """Recreate the tree src at dst from links: directories, symlinks as symlinks, files hard-linked.

    view_samples/ is copied: those few images are rewritten in place after a merge.
    """
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out = os.path.normpath(os.path.join(dst, rel))
        os.makedirs(out, exist_ok=True)
        if rel == '.':
            dirs[:] = [d for d in dirs if d not in skip]
            files = [f for f in files if f not in skip]
        for d in list(dirs):
            if os.path.islink(os.path.join(root, d)):  # listed but not entered by os.walk
                os.symlink(os.readlink(os.path.join(root, d)), os.path.join(out, d))
                dirs.remove(d)
        for f in files:
            p, q = os.path.join(root, f), os.path.join(out, f)
            if os.path.islink(p):
                os.symlink(os.readlink(p), q)
            else:
                _link(p, q, copy or rel.split(os.sep)[0] == 'view_samples')


def recover(target):
    """Finish or undo the last step of an interrupted merge into target."""
    old = target + '.nerve-replaced'
    if os.path.lexists(old):
        if os.path.lexists(target):  # the merged split is in place, the old one was being deleted
            shutil.rmtree(old)
        else:  # stopped between the two renames: put the old split back
            os.rename(old, target)
    tmp = target + '.nerve-merging'
    if os.path.lexists(tmp):
        if not os.path.isfile(os.path.join(tmp, MERGE_MARKER)):
            raise MergeError(f'{tmp} exists but was not made by a merge; move it away first')
        shutil.rmtree(tmp)  # an unfinished merge: links and copies only


def read_marker(target):
    path = os.path.join(target, MERGE_MARKER)
    return _load_json(path) if os.path.isfile(path) else None


def merge(target: str, parts: list, layout: str, add: bool = False, first_modality: str | None = None,
          copy: bool = False, strict: bool = True, merge_id: str | None = None, log=print) -> int:
    """Merge parts into target and return the index the first part starts at.

    Args:
        target: the split directory to create, or to append to (add=True).
        parts: [(label, directory, span), ...] in dataset order. span is the number of indices the part
            takes (frames or sequences, gaps included); None: after its highest index.
        layout: 'indexed' (annotations/ + data/ + labels/) or 'rvt' (sequence_NNNNNN/).
        first_modality: 'data' of the template's first source (index rule of ``nerve generate --add``).
        copy: copy the files instead of hard-linking them.
        strict: parts hold nothing but generated data (the parts of ``nerve generate``); otherwise
            view_samples/ and the images symlink of a source dataset are left out.
        merge_id: recorded in the merged split (see read_marker).
    """
    target = os.path.abspath(target)
    recover(target)
    exists = os.path.lexists(target)
    if exists and not add:
        raise MergeError(f'{target} exists (append to it with --add)')
    if exists and not os.path.isdir(target):
        raise MergeError(f'{target} is not a directory')

    parts = [(label, d, next_index(d, layout) if span is None else int(span)) for label, d, span in parts]
    start = next_index(target, layout, first_modality) if exists else 0
    offsets, nxt = [], start
    for _, _, span in parts:
        offsets.append(nxt)
        nxt += span

    tmp = target + '.nerve-merging'
    os.makedirs(tmp)
    try:
        with open(os.path.join(tmp, MERGE_MARKER), 'w') as f:
            json.dump({'merge_id': merge_id, 'start': start, 'parts': [p[0] for p in parts]}, f)
        if exists:
            log(f'  linking the existing {target}')
            _mirror(target, tmp, copy, skip=(MERGE_MARKER,))
        if layout == 'rvt':
            _merge_rvt(tmp, parts, offsets, copy, strict)
        elif layout == 'indexed':
            _merge_indexed(tmp, parts, offsets, target if exists else None, copy, strict)
        else:
            raise MergeError(f'unknown layout {layout!r}')
        if exists:
            old = target + '.nerve-replaced'
            os.rename(target, old)
            try:
                os.rename(tmp, target)
            except BaseException:
                os.rename(old, target)
                raise
            shutil.rmtree(old)
        else:
            os.rename(tmp, target)
    except BaseException:
        if os.path.lexists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return start


def _entries(part, strict, allowed):
    extra = ('view_samples', 'images') if not strict else ()
    names = sorted(os.listdir(part))
    unexpected = [n for n in names if n not in allowed and n not in extra and n != MERGE_MARKER]
    return names, unexpected


def _merge_rvt(tmp, parts, offsets, copy, strict):
    for (label, d, span), off in zip(parts, offsets):
        if not os.path.isdir(d):
            raise MergeError(f'{label}: {d} does not exist')
        for n in sorted(os.listdir(d)):
            i = index_of(n, SEQUENCE_DIR)
            p = os.path.join(d, n)
            if i is None or not os.path.isdir(p):
                if (not strict and n in ('view_samples', 'images')) or n == MERGE_MARKER:
                    continue
                raise MergeError(f'{label}: unexpected {n} in {d}')
            if not 0 <= i < span:
                raise MergeError(f'{label}: {n} is outside the {span} sequences of this part')
            dst = os.path.join(tmp, shift(n, off, SEQUENCE_DIR))
            if os.path.lexists(dst):
                raise MergeError(f'{label}: {n} would become {os.path.basename(dst)}, which exists')
            _mirror(p, dst, copy)


def _merge_indexed(tmp, parts, offsets, base_dir, copy, strict):
    subdirs = ('annotations', 'data', 'labels')
    modalities = None
    for label, d, _ in parts:
        if not os.path.isdir(d):
            raise MergeError(f'{label}: {d} does not exist')
        names, unexpected = _entries(d, strict, subdirs)
        if unexpected:
            raise MergeError(f'{label}: unexpected {", ".join(unexpected)} in {d}')
        ann = os.path.join(d, 'annotations')
        mods = sorted(f[:-5] for f in os.listdir(ann) if f.endswith('.json')) if os.path.isdir(ann) else []
        if modalities is None:
            modalities = mods
        elif mods != modalities:
            raise MergeError(f'{label} has the streams {mods}, the parts before it {modalities}')
    modalities = modalities or []
    if base_dir is not None:
        ann = os.path.join(base_dir, 'annotations')
        base_mods = sorted(f[:-5] for f in os.listdir(ann) if f.endswith('.json')) if os.path.isdir(ann) else []
        if base_mods and base_mods != modalities:
            raise MergeError(f'the target has the streams {base_mods}, the new data {modalities}')

    # COCO files: image ids and file names move with the index, annotation ids are numbered on
    os.makedirs(os.path.join(tmp, 'annotations'), exist_ok=True)
    for m in modalities:
        base_path = os.path.join(base_dir, 'annotations', m + '.json') if base_dir else None
        merged = _load_json(base_path) if base_path and os.path.isfile(base_path) else None
        next_ann = merged['annotations'][-1]['id'] + 1 if merged and merged['annotations'] else 1
        for (label, d, span), off in zip(parts, offsets):
            src = _load_json(os.path.join(d, 'annotations', m + '.json'))
            if merged is None:  # the header (info, licenses, categories) of a new file, in its key order
                merged = dict(src)
                merged['images'], merged['annotations'] = [], []
            for img in src['images']:
                i = img['id']
                name = img['file_name']
                if not 0 <= i < span:
                    raise MergeError(f'{label}: {m}.json has image id {i}, outside the {span} frames of this part')
                if index_of(os.path.basename(name)) != i:
                    raise MergeError(f'{label}: {m}.json image {i} has the file name {name!r}')
                new = dict(img)
                new['id'] = i + off
                new['file_name'] = os.path.join(os.path.dirname(name), shift(os.path.basename(name), off)) \
                    if os.path.dirname(name) else shift(name, off)
                merged['images'].append(new)
            for a in src['annotations']:
                new = dict(a)
                new['image_id'] = a['image_id'] + off
                new['id'] = next_ann
                next_ann += 1
                merged['annotations'].append(new)
        _write_json(os.path.join(tmp, 'annotations', m + '.json'), merged)

    # data/<stream>/ and labels/<stream>/ files under their new index
    for (label, d, span), off in zip(parts, offsets):
        for sub in ('data', 'labels'):
            top = os.path.join(d, sub)
            for root, dirs, files in os.walk(top):
                rel = os.path.relpath(root, top)
                out = os.path.normpath(os.path.join(tmp, sub, rel))
                os.makedirs(out, exist_ok=True)
                for f in sorted(files):
                    i = index_of(f)
                    if i is None or not 0 <= i < span:
                        raise MergeError(f'{label}: {os.path.join(sub, rel, f)} has no index of this part')
                    try:
                        _link(os.path.join(root, f), os.path.join(out, shift(f, off)), copy)
                    except FileExistsError:
                        raise MergeError(f'{label}: {os.path.join(sub, rel, f)} would replace '
                                         f'{os.path.join(sub, rel, shift(f, off))}') from None


def get_arguments():
    parser = argparse.ArgumentParser(
        description='Append one dataset split made by nerve generate to another (as generating its sessions '
                    'after those of the target would). Files are hard-linked, or copied where that is not possible.')
    parser.add_argument('--source', '-s', required=True, help='Split directory to append (e.g. other/train).')
    parser.add_argument('--target', '-t', required=True, help='Split directory to append to, or to create.')
    parser.add_argument('--add', '-a', action='store_true', help='Append to an existing target.')
    parser.add_argument('--clean', action='store_true', help='Delete the target first.')
    parser.add_argument('--copy', action='store_true', help='Copy the files instead of hard-linking them.')
    return parser.parse_args()


def main():
    args = get_arguments()
    source, target = os.path.abspath(args.source), os.path.abspath(args.target)
    if args.clean and args.add:
        sys.exit('Cannot use both --clean and --add.')
    if not os.path.isdir(source):
        sys.exit(f'Source directory does not exist: {source}')
    if os.path.commonpath([source, target]) in (source, target):
        sys.exit('Source and target must not contain each other.')
    layout = layout_of(source)
    if layout is None:
        sys.exit(f'{source} holds no generated data')
    if args.clean and os.path.isdir(target):
        shutil.rmtree(target)
    if os.path.isdir(target) and layout_of(target) not in (None, layout):
        sys.exit(f'{target} has another layout than {source}')
    try:
        start = merge(target, [(os.path.basename(source), source, None)], layout, add=args.add,
                      copy=args.copy, strict=False)
    except MergeError as e:
        sys.exit(f'Merge failed, {target} is unchanged: {e}')
    marker = os.path.join(target, MERGE_MARKER)
    if os.path.isfile(marker):
        os.remove(marker)
    print(f'Merged {source} into {target} from index {start}.')


if __name__ == '__main__':
    main()
