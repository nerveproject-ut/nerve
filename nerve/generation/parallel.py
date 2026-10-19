"""
Generate a dataset several sessions at a time (``nerve generate --jobs N``).

Every session runs in a process of its own, which generates it into a part of the dataset as if it
were the only session (``<split>.parts/sessions/<session>/``). When all parts are there they are merged
(:mod:`nerve.generation.merge_datasets`) into the dataset that generating the sessions one after
another gives: same files, same frame and sequence numbers, same COCO files, data.yaml and
view_samples/. A session that fails does not stop the others; nothing is merged until all are done,
and running the same command again generates only the sessions that are missing.

``--shard I/M`` generates only share I of M of the sessions (shares of about equal size; every shard
computes the same division) and leaves the merge to ``nerve merge``, for array jobs on a cluster.

The parts directory, next to the split directory, holds:

    manifest.json               template settings, sessions in dataset order, output and --add
    sessions/<session>/         the generated part
    sessions/<session>.done     written last by the worker: indices used, time, peak memory
    sessions/<session>.samples  the frames the part collected for view_samples/
    logs/<session>.log          output of the worker
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pickle
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

GB = 1e9
PARTS_KIND = 'nerve-generate-parts'
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
# Fields of the manifest that must match for parts to be reused
MANIFEST_KEYS = ('settings_sha256', 'sessions', 'result_dir', 'dest', 'split_label', 'add')


def _print(*args):
    print(*args, flush=True)  # progress shows up in redirected output (SLURM logs) as it happens


class ParallelError(RuntimeError):
    """A problem with the request or the parts; the message says what to do."""


# --- what there is to work with -------------------------------------------------------------------

def available_cpus() -> int:
    """CPUs this process may use: its CPU affinity (a SLURM allocation sets it) or a cgroup CPU quota
    (e.g. on login nodes), whichever is lower."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        n = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        n = min(n, quota)
    return max(1, n)


def _cgroup_v2_dir():
    try:
        with open('/proc/self/cgroup') as f:
            for line in f:
                hierarchy, controllers, path = line.rstrip('\n').split(':', 2)
                if hierarchy == '0' and controllers == '':
                    return os.path.join('/sys/fs/cgroup', path.lstrip('/'))
    except (OSError, ValueError):
        pass
    return None


def _cgroup_levels():
    """The cgroup v2 directories of this process, innermost first (limits can sit at any level)."""
    d = _cgroup_v2_dir()
    while d and d.startswith('/sys/fs/cgroup'):
        yield d
        if d == '/sys/fs/cgroup':
            break
        d = os.path.dirname(d)


def _cgroup_cpu_quota():
    """Whole CPUs allowed by the tightest cgroup CPU quota (v2 cpu.max or v1 cfs quota), or None."""
    best = None
    for d in _cgroup_levels():
        try:
            with open(os.path.join(d, 'cpu.max')) as f:
                quota, period = f.read().split()
            if quota != 'max':
                cpus = max(1, -(-int(quota) // int(period)))
                best = cpus if best is None else min(best, cpus)
        except (OSError, ValueError):
            pass
    if best is None:
        try:
            with open('/proc/self/cgroup') as f:
                for line in f:
                    _, controllers, path = line.rstrip('\n').split(':', 2)
                    if 'cpu' in controllers.split(','):
                        base = os.path.join('/sys/fs/cgroup/cpu,cpuacct', path.lstrip('/'))
                        if not os.path.isdir(base):
                            base = os.path.join('/sys/fs/cgroup/cpu', path.lstrip('/'))
                        with open(os.path.join(base, 'cpu.cfs_quota_us')) as g:
                            quota = int(g.read())
                        with open(os.path.join(base, 'cpu.cfs_period_us')) as g:
                            period = int(g.read())
                        if quota > 0:
                            best = max(1, -(-quota // period))
        except (OSError, ValueError):
            pass
    return best


def _cgroup_memory_available():
    """Memory left under the tightest cgroup limit (cgroup v2 or v1), page cache not counted as used."""
    best = None
    for d in _cgroup_levels():
        try:
            with open(os.path.join(d, 'memory.max')) as f:
                limit = f.read().strip()
            if limit != 'max':
                with open(os.path.join(d, 'memory.current')) as f:
                    used = int(f.read())
                with open(os.path.join(d, 'memory.stat')) as f:
                    stat = dict(line.split() for line in f if line.strip())
                used -= int(stat.get('file', 0))
                left = int(limit) - max(used, 0)
                best = left if best is None else min(best, left)
        except (OSError, ValueError):
            pass
    if best is not None:
        return best
    try:
        with open('/proc/self/cgroup') as f:  # cgroup v1
            for line in f:
                _, controllers, path = line.rstrip('\n').split(':', 2)
                if 'memory' in controllers.split(','):
                    base = os.path.join('/sys/fs/cgroup/memory', path.lstrip('/'))
                    with open(os.path.join(base, 'memory.limit_in_bytes')) as g:
                        limit = int(g.read())
                    with open(os.path.join(base, 'memory.usage_in_bytes')) as g:
                        used = int(g.read())
                    if limit < 1 << 60:
                        return limit - used
    except (OSError, ValueError):
        pass
    return None


def available_memory() -> int | None:
    """Bytes of memory this process can still use (machine or cgroup, e.g. a SLURM job), or None."""
    avail = None
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except Exception:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        avail = int(line.split()[1]) * 1024
        except OSError:
            pass
    limit = _cgroup_memory_available()
    if limit is not None:
        avail = limit if avail is None else min(avail, limit)
    return avail


# --- sessions ---------------------------------------------------------------------------------------

def _event_source(settings):
    for s in settings:
        if s['data'] in ('davis', 'prophesee'):
            return s['data']
    return None


_STATS = {}


def session_stats(session_path: str, settings: list) -> tuple[int, int, float]:
    """(bytes of the RGB label file, events of the template's event camera, duration in s); 0 if unknown."""
    source = _event_source(settings)
    key = (os.path.abspath(session_path), source)
    if key not in _STATS:
        try:
            labels = os.path.getsize(os.path.join(session_path, 'rgb', 'annotations', 'annotations.json'))
        except OSError:
            labels = 0
        events = 0
        if source:
            path = os.path.join(session_path, source, 'events.hdf5')
            try:
                import h5py
                with h5py.File(path, 'r') as f:
                    events = int(f['events'].shape[0])
            except Exception:  # unreadable or another layout: about 4 bytes per event on disk
                try:
                    events = os.path.getsize(path) // 4
                except OSError:
                    pass
        duration = 0.0
        try:
            with open(os.path.join(session_path, 'session_metadata.json')) as f:
                meta = json.load(f)
            duration = float(meta['sml:System']['sml:validTime']['gml:TimePeriod']['duration_seconds'])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        _STATS[key] = (labels, events, duration)
    return _STATS[key]


def session_weight(session_path: str, settings: list) -> float:
    """How long the session takes to generate, in proportion (seconds of recording, plus its events).

    The recording length predicts the generation time of a session best (rank correlation 0.94 over
    all 116 sessions and four templates); the events (about 200 s per 10^9) account for most of the rest.
    """
    labels, events, duration = session_stats(session_path, settings)
    if duration <= 0:  # no metadata: the label file grows with the length of the recording
        duration = labels / 5e6
    return duration + 200 * events / 1e9


def _buffered_share(settings):
    """Share of the events a sequence template holds in memory until the session is written: the
    window of each frame (frame_period_ms) out of the step between stored frames (the slowest stream)."""
    window = float(settings[0].get('frame_period_ms', 50.0))
    step = window
    for s in settings:
        if s['data'] == 'ti_radar':
            step = max(step, 90.0)  # ~11 Hz
        elif s['data'] == 'infineon_radar':
            step = max(step, 250.0)  # 4 Hz
    return min(1.0, window / step)


def estimate_memory(session_path: str, settings: list) -> float:
    """Peak memory (bytes) of generating the session alone, from the files it reads.

    Fitted to the peak RSS of single-session runs of all 116 sessions (five templates): about 0.9 GB
    plus 6.4 to 7.7 times the RGB label file (read into Python objects whole) plus, for templates that
    keep a whole session of events until writing it (clip_mode 'sequence'), ~20 bytes per buffered
    event. The estimate is above the measured peak for all sessions but one (5 % below it); --jobs auto
    plans with 85 % of the available memory.
    """
    labels, events, _ = session_stats(session_path, settings)
    if settings[0].get('clip_mode', 'single_frame') == 'sequence':
        per_event = 24.0 * _buffered_share(settings) + 1.0
        per_label_byte = 8.0
    else:
        per_event, per_label_byte = 1.0, 7.5
    return 1.0 * GB + per_label_byte * labels + per_event * events


def choose_jobs(requested, session_paths: list, settings: list, cpus: int | None = None,
                memory: int | None = None) -> tuple[int, int, str]:
    """(sessions at a time, threads per session, explanation) for --jobs N or --jobs auto.

    One session keeps about 1.5 to 2.5 cores busy (most of the work is Python); auto runs one session
    per two CPUs, as many as fit into memory with the largest sessions running together.
    """
    cpus = cpus or available_cpus()
    memory = available_memory() if memory is None else memory
    n = len(session_paths)
    estimates = sorted((estimate_memory(p, settings) for p in session_paths), reverse=True)
    fit = n
    if memory:
        budget, total, fit = 0.85 * memory, 0.0, 0
        for e in estimates:
            if total + e > budget:
                break
            total += e
            fit += 1
    if requested == 'auto':
        jobs = max(1, min(n, cpus // 2, max(fit, 1)))
    else:
        jobs = max(1, min(int(requested), n))
    threads = max(1, cpus // jobs)
    why = f'{cpus} CPUs'
    if memory:
        why += f', {memory / GB:.0f} GB of memory'
        if estimates:
            why += f' (largest sessions need ~{estimates[0] / GB:.0f} GB)'
    if requested != 'auto' and fit < jobs:
        why += f'; WARNING: by estimate only {fit} of the largest sessions fit into memory at once'
    return jobs, threads, why


def shard_of(names: list, weights: list, shard: int, shards: int) -> list:
    """The sessions of shard `shard` (0-based) of `shards`: largest first to the lightest shard."""
    loads = [0] * shards
    owner = {}
    for i in sorted(range(len(names)), key=lambda i: (-weights[i], i)):
        k = min(range(shards), key=lambda j: (loads[j], j))
        loads[k] += weights[i]
        owner[i] = k
    return [names[i] for i in range(len(names)) if owner[i] == shard]


def parse_shard(text: str) -> tuple[int, int]:
    m = re.fullmatch(r'\s*(\d+)\s*/\s*(\d+)\s*', text or '')
    if not m or int(m.group(2)) < 1 or int(m.group(1)) >= int(m.group(2)):
        raise ParallelError(f'--shard takes I/M with 0 <= I < M (e.g. 0/8), not {text!r}')
    return int(m.group(1)), int(m.group(2))


def parse_jobs(text) -> str | int:
    if text in (None, 'auto'):
        return 'auto'
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ParallelError(f'--jobs takes a number of sessions (1 or more) or auto, not {text!r}')
    return n


# --- output locations -------------------------------------------------------------------------------

def parts_dir_for(result_dir: str) -> str:
    return os.path.normpath(os.path.abspath(result_dir)) + '.parts'


def _within(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def check_output_location(result_dir: str, data_root: str, session_paths: list) -> None:
    """Refuse output directories that would put the sessions at risk (--clean deletes the output)."""
    for d in (result_dir, parts_dir_for(result_dir)):
        if _within(data_root, d):
            raise ParallelError(f'The output {d} contains the data root {data_root}; choose another --dest.')
        for s in session_paths:
            if _within(s, d) or _within(d, s):
                raise ParallelError(f'The output {d} overlaps the session {s}; choose another --dest.')


def _parts_state(path):
    """'missing', 'parts' (has our manifest), 'empty' (only our empty subdirectories) or 'foreign'."""
    if not os.path.lexists(path):
        return 'missing'
    try:
        with open(os.path.join(path, 'manifest.json')) as f:
            if json.load(f).get('kind') == PARTS_KIND:
                return 'parts'
    except (OSError, ValueError):
        pass
    if not os.path.isdir(path):
        return 'foreign'
    for name in os.listdir(path):
        if name.startswith('manifest.json.'):  # being written by a shard that started at the same time
            continue
        if name not in ('sessions', 'logs') or os.listdir(os.path.join(path, name)):
            return 'foreign'
    return 'empty'


def remove_parts(parts_dir: str) -> None:
    """Delete a parts directory, but only one made by nerve generate."""
    state = _parts_state(parts_dir)
    if state == 'foreign':
        raise ParallelError(f'{parts_dir} exists but holds no parts of nerve generate; move it away first.')
    if state != 'missing':
        shutil.rmtree(parts_dir)


# --- manifest and per-session records ---------------------------------------------------------------

def settings_digest(settings: list) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _write_json_atomic(path, obj):
    tmp = f'{path}.{socket.gethostname()}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_manifest(parts_dir: str) -> dict:
    try:
        with open(os.path.join(parts_dir, 'manifest.json')) as f:
            m = json.load(f)
    except FileNotFoundError:
        raise ParallelError(f'No parts of nerve generate in {parts_dir}') from None
    if m.get('kind') != PARTS_KIND:
        raise ParallelError(f'{parts_dir}/manifest.json was not written by nerve generate')
    return m


def open_manifest(parts_dir, settings, template_path, session_paths, result_dir, dest, split_label, add):
    """Create the manifest, or check that existing parts belong to this same request."""
    manifest = {
        'kind': PARTS_KIND,
        'version': 1,
        'merge_id': uuid.uuid4().hex,
        'template': template_path,
        'settings': settings,
        'settings_sha256': settings_digest(settings),
        # resolved paths: a rerun may name the same directories through other symlinks
        'sessions': [{'name': os.path.basename(os.path.normpath(p)), 'path': os.path.realpath(p)}
                     for p in session_paths],
        'result_dir': os.path.realpath(result_dir),
        'dest': os.path.realpath(dest),
        'split_label': split_label or '',
        'add': bool(add),
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    names = [s['name'] for s in manifest['sessions']]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ParallelError(f'Sessions listed more than once: {", ".join(dup)}')
    path = os.path.join(parts_dir, 'manifest.json')
    state = _parts_state(parts_dir)
    if state == 'foreign':
        raise ParallelError(f'{parts_dir} exists but holds no parts of nerve generate; move it away first.')
    if state != 'parts':
        os.makedirs(os.path.join(parts_dir, 'sessions'), exist_ok=True)
        os.makedirs(os.path.join(parts_dir, 'logs'), exist_ok=True)
        if not os.path.isfile(path):  # shards starting at once write the same request (merge_id aside)
            _write_json_atomic(path, manifest)
    existing = read_manifest(parts_dir)
    diff = [k for k in MANIFEST_KEYS if existing.get(k) != manifest[k]]
    if diff:
        raise ParallelError(
            f'{parts_dir} holds parts of another request (different {", ".join(diff)}). '
            'Run the original command again to finish it, or start afresh with --clean.')
    if existing.get('merged'):
        raise ParallelError(f'The parts in {parts_dir} were merged on {existing["merged"]}; '
                            'delete the directory to generate again.')
    return existing


def _paths(parts_dir, name):
    s = os.path.join(parts_dir, 'sessions', name)
    return {'part': s, 'done': s + '.done', 'samples': s + '.samples',
            'log': os.path.join(parts_dir, 'logs', name + '.log')}


def read_done(parts_dir: str, name: str, digest: str) -> dict | None:
    """The record a worker wrote when it finished the session, if it is valid for these settings."""
    p = _paths(parts_dir, name)
    try:
        with open(p['done']) as f:
            done = json.load(f)
    except (OSError, ValueError):
        return None
    if done.get('session') != name or done.get('settings_sha256') != digest or not os.path.isdir(p['part']):
        return None
    return done


def _clear_session(parts_dir, name):
    p = _paths(parts_dir, name)
    for key in ('done', 'samples'):
        if os.path.lexists(p[key]):
            os.remove(p[key])
    if os.path.lexists(p['part']):
        shutil.rmtree(p['part'])


# --- running the workers ----------------------------------------------------------------------------

def _duration(seconds):
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f'{h}h{m:02d}m{s:02d}s' if h else f'{m}m{s:02d}s' if m else f'{s}s'


def _worker_env(threads):
    import nerve
    env = dict(os.environ)
    for var in THREAD_VARIABLES:
        env[var] = str(threads)
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('TQDM_MININTERVAL', '10')  # keep progress bars from filling the logs
    # the workers import this same nerve package, whatever the working directory
    root = os.path.dirname(os.path.dirname(os.path.abspath(nerve.__file__)))
    paths = [root] + [os.path.abspath(p) for p in env.get('PYTHONPATH', '').split(os.pathsep) if p]
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(paths))
    return env


class _Stop(Exception):
    pass


def run_workers(parts_dir: str, manifest: dict, names: list, jobs: int, threads: int,
                verbose: bool = False, log=_print) -> tuple[dict, dict]:
    """Generate the sessions `names` (in this order), `jobs` at a time. Returns (done records, failures)."""
    digest = manifest['settings_sha256']
    unit = 'frame' if manifest['settings'][0].get('clip_mode', 'single_frame') == 'single_frame' else 'sequence'
    env = _worker_env(threads)
    queue = list(names)
    running = {}  # name -> (Popen, start time, log file)
    done, failed = {}, {}
    total = len(names)

    def start(name):
        _clear_session(parts_dir, name)
        logf = open(_paths(parts_dir, name)['log'], 'w')
        cmd = [sys.executable, '-m', 'nerve.generation.parallel', 'worker', parts_dir, name, digest,
               '--threads', str(threads)] + (['--verbose'] if verbose else [])
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, cwd=parts_dir)
        running[name] = (proc, time.monotonic(), logf)

    def stop_all():
        for proc, _, _ in running.values():
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 30
        for proc, _, logf in running.values():
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            logf.close()

    def on_signal(signum, frame):
        raise _Stop(signum)

    try:
        previous = signal.signal(signal.SIGTERM, on_signal)
    except ValueError:  # not the main thread
        previous = None
    try:
        while queue or running:
            while queue and len(running) < jobs:
                start(queue.pop(0))
            time.sleep(0.5)
            for name in list(running):
                proc, t0, logf = running[name]
                rc = proc.poll()
                if rc is None:
                    continue
                logf.close()
                del running[name]
                record = read_done(parts_dir, name, digest) if rc == 0 else None
                k = len(done) + len(failed) + 1
                if record is not None:
                    done[name] = record
                    n = record['span']
                    log(f'  [{k}/{total}] {name}: {n} {unit}{"" if n == 1 else "s"} in {_duration(record["seconds"])}, '
                        f'peak {record["max_rss_bytes"] / GB:.1f} GB')
                else:
                    failed[name] = rc
                    log(f'  [{k}/{total}] {name}: FAILED (exit code {rc}) after {_duration(time.monotonic() - t0)}; '
                        f'log: {_paths(parts_dir, name)["log"]}')
                    try:
                        with open(_paths(parts_dir, name)['log'], errors='replace') as f:
                            tail = [line.rstrip() for line in f.read().splitlines()[-12:]]
                        for line in tail:
                            log(f'      {line[-200:]}')
                    except OSError:
                        pass
    except (KeyboardInterrupt, _Stop) as e:
        log(f'\nStopping {len(running)} running session(s); the finished ones are kept, '
            'run the same command again to continue.')
        stop_all()
        raise SystemExit(143 if isinstance(e, _Stop) else 130) from None
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return done, failed


# --- the steps of nerve generate --jobs / --shard and nerve merge ----------------------------------

def generate(session_paths, settings, template_path, dest, split_label, result_dir, data_root,
             add=False, clean=False, jobs='auto', shard=None, keep_parts=False, verbose=False, log=_print):
    """Generate the sessions with several processes and merge them into result_dir (see module doc)."""
    parts_dir = parts_dir_for(result_dir)
    check_output_location(result_dir, data_root, session_paths)
    if shard is not None and clean:
        raise ParallelError('--clean cannot be used with --shard (every shard would delete the others\' '
                            'work); delete the output once before starting the shards.')
    if clean:
        remove_parts(parts_dir)
        if os.path.isdir(result_dir):
            shutil.rmtree(result_dir)
    if os.path.isdir(result_dir) and not add:
        from nerve.generation.merge_datasets import read_marker
        marker = read_marker(result_dir) or {}
        interrupted = _parts_state(parts_dir) == 'parts' and \
            marker.get('merge_id') == read_manifest(parts_dir).get('merge_id')
        if not interrupted:  # (else the merge into it was interrupted at its very end: finish it)
            raise ParallelError(f'Output directory exists: {result_dir}\n'
                                'Use --clean to override or --add to append.')

    manifest = open_manifest(parts_dir, settings, template_path, session_paths, result_dir, dest,
                             split_label, add)
    digest = manifest['settings_sha256']
    names = [s['name'] for s in manifest['sessions']]
    paths = {s['name']: s['path'] for s in manifest['sessions']}
    weights = [session_weight(paths[n], settings) for n in names]
    mine = names if shard is None else shard_of(names, weights, *shard)
    todo = [n for n in mine if read_done(parts_dir, n, digest) is None]
    todo.sort(key=lambda n: -weights[names.index(n)])  # longest first: no long session left for the end

    if shard is not None:
        log(f'Shard:     {shard[0]}/{shard[1]}: {len(mine)} of {len(names)} sessions')
    log(f'Parts:     {parts_dir}')
    if len(todo) < len(mine):
        log(f'           {len(mine) - len(todo)} session(s) already generated, {len(todo)} to go')
    if todo:
        n_jobs, threads, why = choose_jobs(jobs, [paths[n] for n in todo], settings)
        log(f'Parallel:  {n_jobs} session(s) at a time, {threads} thread(s) each ({why})')
        t0 = time.monotonic()
        done, failed = run_workers(parts_dir, manifest, todo, n_jobs, threads, verbose=verbose, log=log)
        wall = time.monotonic() - t0
        busy = sum(r['seconds'] for r in done.values())
        if done:
            log(f'Generated {len(done)} session(s) in {_duration(wall)} ({_duration(busy)} of session time, '
                f'{busy / max(wall, 1e-9):.1f}x)')
        if failed:
            raise ParallelError(f'{len(failed)} session(s) failed: {", ".join(failed)}. Nothing was merged; '
                                'the logs say why. Run the same command again to retry them '
                                '(the finished sessions are kept).')
    if shard is not None:
        missing = [n for n in names if read_done(parts_dir, n, digest) is None]
        if missing:
            log(f'This shard is done; {len(missing)} session(s) of other shards are still missing.')
        log(f'When all shards are done: nerve merge --dest {dest}' + (f' --split-label {split_label}' if split_label else ''))
        return None
    return finish(parts_dir, keep_parts=keep_parts, verbose=verbose, log=log)


def _shift_info(info, offset):
    # PNG samples name their frame by its index in the dataset ("PNG davis frame 12 (260x346)")
    if isinstance(info, str) and offset:
        return re.sub(r'^(PNG \S+ frame )(\d+)', lambda m: m.group(1) + str(int(m.group(2)) + offset), info, count=1)
    return info


def finish(parts_dir: str, keep_parts: bool = False, verbose: bool = False, log=_print) -> str:
    """Merge the generated parts into the dataset, then write data.yaml and view_samples/ (nerve merge)."""
    from nerve.generation import merge_datasets as md

    m = read_manifest(parts_dir)
    target = m['result_dir']
    settings = m['settings']
    if m.get('merged'):
        raise ParallelError(f'The parts in {parts_dir} were merged into {target} on {m["merged"]}.')
    names = [s['name'] for s in m['sessions']]
    records = {n: read_done(parts_dir, n, m['settings_sha256']) for n in names}
    missing = [n for n in names if records[n] is None]
    if missing:
        raise ParallelError(f'{len(missing)} of {len(names)} session(s) are not generated yet: '
                            f'{", ".join(missing[:5])}{" ..." if len(missing) > 5 else ""}')
    output_format = settings[0].get('output_format', 'reyolov8')
    layout = 'rvt' if output_format == 'rvt' else 'indexed'
    parts = [(n, _paths(parts_dir, n)['part'], records[n]['span']) for n in names]

    md.recover(target)  # an interrupted merge: put the old split back or finish deleting it
    marker = md.read_marker(target) if os.path.isdir(target) else None
    if marker and marker.get('merge_id') == m['merge_id']:  # merged before an interruption
        start = marker['start']
    else:
        log(f'Merging {len(parts)} session(s) into {target}')
        try:
            start = md.merge(target, parts, layout, add=m['add'], first_modality=settings[0]['data'],
                             merge_id=m['merge_id'], log=log)
        except md.MergeError as e:
            raise ParallelError(f'Merge failed, {target} is unchanged: {e}') from None

    offsets, nxt = [], start
    for _, _, span in parts:
        offsets.append(nxt)
        nxt += span

    if m['split_label']:
        from nerve.generation.creator import generate_data_yaml
        generate_data_yaml(m['dest'], settings, verbose=verbose)

    samples = []
    for (n, _, _), off in zip(parts, offsets):
        if len(samples) >= 3:
            break
        path = _paths(parts_dir, n)['samples']
        if os.path.isfile(path):
            with open(path, 'rb') as f:  # written by our own worker
                for s in pickle.load(f):
                    samples.append((s[0], s[1], _shift_info(s[2], off)) + tuple(s[3:]))
    if samples:
        from nerve.generation.creator import create_view_samples
        create_view_samples(target, samples[:3], output_format, verbose=verbose)

    m['merged'] = datetime.datetime.now().isoformat(timespec='seconds')
    _write_json_atomic(os.path.join(parts_dir, 'manifest.json'), m)
    marker_path = os.path.join(target, md.MERGE_MARKER)
    if os.path.isfile(marker_path):
        os.remove(marker_path)
    if keep_parts:
        log(f'Parts kept in {parts_dir} (their files are hard links into the dataset)')
    else:
        shutil.rmtree(parts_dir)
    return target


# --- worker process ---------------------------------------------------------------------------------

def _worker(argv):
    ap = argparse.ArgumentParser(prog='python -m nerve.generation.parallel worker',
                                 description='Generate one session of a parallel nerve generate (internal).')
    ap.add_argument('parts_dir')
    ap.add_argument('session')
    ap.add_argument('digest')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args(argv)

    t0 = time.monotonic()
    m = read_manifest(a.parts_dir)
    if m['settings_sha256'] != a.digest or settings_digest(m['settings']) != a.digest:
        raise ParallelError('The manifest changed since this session was started.')
    entry = next(s for s in m['sessions'] if s['name'] == a.session)
    p = _paths(a.parts_dir, a.session)
    print(f'nerve generate worker: session {a.session} on {socket.gethostname()} (pid {os.getpid()}), '
          f'{a.threads or "default"} thread(s)', flush=True)

    import torch
    import cv2
    if a.threads:
        torch.set_num_threads(a.threads)
        cv2.setNumThreads(a.threads)
    from nerve.generation.creator import generate_split

    if os.path.lexists(p['part']):
        shutil.rmtree(p['part'])
    first, nxt, samples = generate_split([entry['path']], m['settings'], p['part'], add=False,
                                         verbose=a.verbose)
    assert first == 0, first

    tmp = f'{p["samples"]}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p['samples'])

    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss if sys.platform == 'darwin' else rss * 1024  # bytes on macOS, KiB on Linux
    except ImportError:  # Windows
        rss = 0
    record = {
        'session': a.session,
        'span': nxt,
        'settings_sha256': a.digest,
        'seconds': time.monotonic() - t0,
        'max_rss_bytes': rss,
        'threads': a.threads,
        'host': socket.gethostname(),
        'finished': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    _write_json_atomic(p['done'], record)  # last: marks the session as done
    print(f'done: {nxt} indices, {record["seconds"]:.1f} s, peak {rss / GB:.2f} GB', flush=True)
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        sys.exit(_worker(sys.argv[2:]))
    sys.exit('usage: python -m nerve.generation.parallel worker PARTS_DIR SESSION DIGEST (internal)')
