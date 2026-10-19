"""
Command-line interface for the NERVE dataset toolkit.

Usage::

    nerve list [--split SPLIT] [--min-duration N] [--min-persons N]
               [--categories C ...] [--sensors S ...] [--max-size SIZE]
               [--format {table,json}] [--export PATH]

    nerve download [SESSION ...] [--split SPLIT] [--from-file PATH]
                   [--data-root PATH] [--min-persons N] ...

    nerve generate [--split SPLIT] [--from-file PATH] [--data-root PATH]
                   [--template NAME] [--dest PATH] [--jobs [N]] [--shard I/M]

    nerve merge --dest PATH [--split-label SPLIT]

    nerve train [--config PATH] [...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    """Add shared session filter flags to a subcommand parser."""
    grp = parser.add_argument_group("session filters")
    grp.add_argument("--split", choices=["train", "val", "test"])
    grp.add_argument("--from-file", metavar="PATH",
                     help="Session list file (one name per line)")
    grp.add_argument("--min-duration", type=float, metavar="SEC")
    grp.add_argument("--max-duration", type=float, metavar="SEC")
    grp.add_argument("--min-persons", type=int, metavar="N",
                     help="At least N people labelled at the same time (for at least one second)")
    grp.add_argument("--categories", nargs="+", metavar="CAT")
    grp.add_argument("--sensors", nargs="+", metavar="SENSOR",
                     choices=["davis346", "evk4", "ti_radar", "infineon_radar", "l515_depth", "l515_rgb"],
                     help="Sensors a session must have: davis346, evk4, ti_radar, infineon_radar, l515_depth, "
                          "l515_rgb (RGB labels; the RGB video is not distributed)")
    grp.add_argument("--groups", nargs="+", metavar="GROUP")
    grp.add_argument("--max-size", metavar="SIZE",
                     help="Max archive size, e.g. 2G, 500M")


def _parse_size(size_str: str | None) -> float | None:
    """Parse human-readable size like '2G' or '500M' to GB."""
    if size_str is None:
        return None
    size_str = size_str.strip().upper()
    if size_str.endswith("G"):
        return float(size_str[:-1])
    if size_str.endswith("GB"):
        return float(size_str[:-2])
    if size_str.endswith("M"):
        return float(size_str[:-1]) / 1000
    if size_str.endswith("MB"):
        return float(size_str[:-2]) / 1000
    if size_str.endswith("T"):
        return float(size_str[:-1]) * 1000
    return float(size_str)


def _resolve_sessions(args) -> list[str] | None:
    """Resolve session names from CLI args. Returns None to use filter_kwargs."""
    if hasattr(args, "sessions") and args.sessions:
        return args.sessions

    if args.from_file:
        from nerve.session_list import read_session_list
        return read_session_list(args.from_file)

    return None


def _build_filter_kwargs(args) -> dict:
    """Build kwargs dict for registry.filter_sessions from CLI args."""
    kwargs: dict = {}
    if args.split:
        kwargs["split"] = args.split
    if args.min_duration is not None:
        kwargs["min_duration"] = args.min_duration
    if args.max_duration is not None:
        kwargs["max_duration"] = args.max_duration
    if args.min_persons is not None:
        kwargs["min_persons"] = args.min_persons
    if args.categories:
        kwargs["categories"] = args.categories
    if args.sensors:
        kwargs["sensors"] = args.sensors
    if args.groups:
        kwargs["groups"] = args.groups

    max_gb = _parse_size(args.max_size)
    if max_gb is not None:
        kwargs["max_size_gb"] = max_gb

    names = _resolve_sessions(args)
    if names is not None:
        kwargs["names"] = names

    return kwargs


def cmd_list(args) -> None:
    from nerve.registry import filter_sessions, total_size

    kwargs = _build_filter_kwargs(args)
    sessions = filter_sessions(data_root=args.data_root, **kwargs)

    if args.format == "json":
        data = [
            {
                "name": s.name,
                "split": s.split,
                "group": s.group,
                "size_gb": round(s.size_gb, 2),
                "duration_s": s.duration_seconds,
            }
            for s in sessions
        ]
        print(json.dumps(data, indent=2))
        return

    gb = total_size(sessions)
    print(f"\n{'Name':<28} {'Split':<7} {'Group':<14} {'Size':>8} {'Duration':>10}")
    print("-" * 72)
    for s in sessions:
        dur = f"{s.duration_seconds:.1f}s" if s.duration_seconds else "?"
        size = f"{s.size_gb:.2f}GB"
        print(f"{s.name:<28} {s.split:<7} {s.group:<14} {size:>8} {dur:>10}")
    print("-" * 72)
    print(f"Total: {len(sessions)} sessions, {gb:.1f} GB\n")

    if args.export:
        from nerve.session_list import write_session_list
        names = [s.name for s in sessions]
        write_session_list(args.export, names,
                          header=f"NERVE query result — {len(names)} sessions")
        print(f"Exported to {args.export}")


def cmd_download(args) -> None:
    from nerve import remote

    data_root = args.data_root

    try:
        if args.utils:
            remote.download_utils(data_root=data_root)
            return

        names = _resolve_sessions(args)
        if names is not None and not args.dry_run:
            remote.download_sessions(names, data_root=data_root)
        else:
            kwargs = _build_filter_kwargs(args)
            remote.download_filtered(
                data_root=data_root, dry_run=args.dry_run, **kwargs
            )
    except RuntimeError as exc:  # no utils archive, no download link, MD5 mismatch
        print(f"Error: {exc}")
        sys.exit(1)


def cmd_download_pretrained(args) -> None:
    from nerve import pretrained

    try:
        if args.list:
            models = pretrained.list_pretrained(args.model, args.camera, args.input)
            if args.names:
                models = [m for m in models if m.name in set(args.names)]
            print(f"{'name':36s} {'recipe':24s} {'test AP':>18s} {'distance MAE':>14s} {'size':>8s}")
            for m in models:
                t = m.test
                if "clips" in t:  # ReYOLOv8n: 11-frame clips and whole sequences
                    ap = f"{t['clips']['ap']:.1f} / {t['sequences']['ap']:.1f}"
                    mae = f"{t['clips']['distance_mae']:.2f} / {t['sequences']['distance_mae']:.2f} m"
                else:
                    ap, mae = f"{t['ap']:.1f}", f"{t['distance_mae']:.2f} m"
                print(f"{m.name:36s} {m.recipe:24s} {ap:>18s} {mae:>14s} {m.size_bytes / 1e6:>6.0f} MB")
            print(f"{len(models)} model(s). Test split; ReYOLOv8n on clips / whole sequences.")
            return
        if not (args.names or args.all or args.model or args.camera or args.input):
            print("Name models, select them with --model/--camera/--input, or pass --all "
                  "(`nerve download-pretrained --list` shows them).")
            sys.exit(1)
        paths = pretrained.download_pretrained(args.names or None, model=args.model, camera=args.camera,
                                               input=args.input, dest=args.dest)
        print("\n".join(["Checkpoints:"] + [f"  {p}" for p in paths]))
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)


def _resolve_template(template_name: str) -> str:
    """Resolve a template name to the absolute path of its .template.json file."""
    from importlib.resources import files

    if os.path.isfile(template_name):
        return os.path.abspath(template_name)

    base = files("nerve.generation.templates")
    candidate = base.joinpath(f"{template_name}.template.json")
    if candidate.is_file():
        return str(candidate)

    available = [
        p.name.replace(".template.json", "")
        for p in base.iterdir()
        if hasattr(p, "name") and p.name.endswith(".template.json")
    ]
    raise FileNotFoundError(
        f"Template '{template_name}' not found.\n"
        f"Available templates: {', '.join(sorted(available))}\n"
        f"Or pass a direct path to a .json file."
    )


def _resolve_template_settings(template_path: str) -> list:
    """Load a template JSON and resolve the $NERVE_MAPPINGS sentinel."""
    import json as _json
    from importlib.resources import files

    mappings_res = files("nerve.data.mappings")
    # importlib may return a MultiplexedPath; resolve via a known child file
    sample = mappings_res.joinpath("rgb_to_davis.json")
    mappings_dir = str(sample).rsplit(os.sep, 1)[0]

    with open(template_path) as f:
        settings = _json.load(f)

    for entry in settings:
        for key, value in entry.items():
            if isinstance(value, str) and "$NERVE_MAPPINGS" in value:
                entry[key] = value.replace("$NERVE_MAPPINGS", mappings_dir)

    return settings


def cmd_generate(args) -> None:
    import os

    from nerve.config import get_data_root

    data_root = get_data_root(args.data_root)
    template_path = _resolve_template(args.template)
    settings = _resolve_template_settings(template_path)
    if any(entry.get("data") == "infineon_radar" for entry in settings):
        sys.exit("nerve generate supports the TI radar only: the Infineon radar (infineon_radar) is "
                 "raw data only.")
    dest = os.path.abspath(args.dest)
    split_label = args.split_label or (args.split if args.split else "")
    verbose = getattr(args, "verbose", False)
    clean = getattr(args, "clean", False)
    add = getattr(args, "add", False)

    names = _resolve_sessions(args)
    if names is None:
        from nerve.registry import filter_sessions
        kwargs = _build_filter_kwargs(args)
        sessions = filter_sessions(data_root=args.data_root, **kwargs)
        names = [s.name for s in sessions]

    session_paths = [str(data_root / n) for n in names]

    missing = [p for p in session_paths if not os.path.isdir(p)]
    if missing:
        print(f"Warning: {len(missing)} session(s) not found locally:")
        for m in missing[:5]:
            print(f"  {m}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")
        session_paths = [p for p in session_paths if os.path.isdir(p)]
        if not session_paths:
            print("No sessions available. Download them first.")
            sys.exit(1)

    print(f"Template:  {args.template} ({template_path})")
    print(f"Data root: {data_root}")
    print(f"Output:    {dest}")
    if split_label:
        print(f"Split:     {split_label}")
    print(f"Sessions:  {len(session_paths)}")

    result_dir = os.path.join(dest, split_label) if split_label else dest

    from nerve.generation import parallel

    try:
        parallel.check_output_location(result_dir, str(data_root), session_paths)
        jobs = None if args.jobs is None else parallel.parse_jobs(args.jobs)
        shard = None if args.shard is None else parallel.parse_shard(args.shard)
        if shard is not None and jobs is None:
            jobs = "auto"
        if shard is None and jobs == "auto":
            n_jobs, _, why = parallel.choose_jobs(jobs, session_paths, settings)
            if n_jobs == 1:
                print(f"Parallel:  1 session at a time ({why}): generating them one after another")
                jobs = None
        if jobs == 1 and shard is None:
            jobs = None
        if jobs is not None:
            target = parallel.generate(
                session_paths, settings, template_path, dest, split_label, result_dir,
                str(data_root), add=add, clean=clean, jobs=jobs, shard=shard,
                keep_parts=args.keep_parts, verbose=verbose)
            if target is not None:
                print(f"\nDataset generation complete: {target}")
            return
    except parallel.ParallelError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # one session after another, in this process
    if clean and os.path.isdir(result_dir):
        import shutil
        shutil.rmtree(result_dir)

    if os.path.isdir(result_dir) and not add:
        print(f"Output directory exists: {result_dir}")
        print("Use --clean to override or --add to append.")
        sys.exit(1)

    from nerve.generation.creator import create_view_samples, generate_data_yaml, generate_split

    _, _, collected = generate_split(session_paths, settings, result_dir, add=add, verbose=verbose)

    if split_label:
        generate_data_yaml(dest, settings, verbose=verbose)

    if collected:
        output_format = settings[0].get("output_format", "reyolov8")
        create_view_samples(result_dir, collected, output_format, verbose=verbose)

    print(f"\nDataset generation complete: {result_dir}")


def cmd_merge(args) -> None:
    import os

    from nerve.generation import parallel

    dest = os.path.abspath(args.dest)
    result_dir = os.path.join(dest, args.split_label) if args.split_label else dest
    try:
        target = parallel.finish(parallel.parts_dir_for(result_dir), keep_parts=args.keep_parts,
                                 verbose=args.verbose)
    except parallel.ParallelError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"\nDataset generation complete: {target}")


def cmd_enrich(args) -> None:
    from nerve.metadata import enrich_from_local

    data_root = args.data_root
    count = enrich_from_local(data_root=data_root, verbose=True)
    print(f"\nCached metadata for {count} sessions.")
    if count == 0:
        print("No locally extracted sessions found. Download some sessions first.")


def cmd_precompute_radar_cache(args) -> None:
    from pathlib import Path

    from nerve.radar import available_backends
    from nerve.radar.cache import build_cache
    from nerve.radar.cached_backend import CACHE_FILENAME

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    radar_subdir = args.radar_subdir

    if args.path:
        targets = [Path(p).expanduser().resolve() for p in args.path]
    else:
        from nerve.config import get_data_root

        names = _resolve_sessions(args)
        if names is None:
            from nerve.registry import filter_sessions
            kwargs = _build_filter_kwargs(args)
            sessions = filter_sessions(data_root=args.data_root, **kwargs)
            names = [s.name for s in sessions]

        if not names:
            print(
                "No sessions selected. Pass session names as positional "
                "arguments, --from-file, or use --split / --sensors filters.",
                file=sys.stderr,
            )
            sys.exit(1)

        data_root = get_data_root(args.data_root)
        targets = [Path(data_root) / n / radar_subdir for n in names]

    backends = available_backends()
    print(f"Available radar backends: {backends}")
    if args.backend:
        print(f"Using backend: {args.backend}")
    else:
        from nerve.radar.cached_backend import CachedBackend
        from nerve.radar import _REGISTRY

        sources = [n for n, c in _REGISTRY.items() if c is not CachedBackend]
        if not sources:
            print(
                "Error: no source backend is available; "
                "the cached backend alone cannot generate a cache. "
                "Implement and register a custom RadarBackend, "
                "then re-run.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Using backend (auto): {sources[0]}")

    successes: list[Path] = []
    skipped: list[Path] = []
    failures: list[tuple[Path, str]] = []

    for target in targets:
        if not target.is_dir():
            print(f"  ! Skip {target}: not a directory")
            skipped.append(target)
            continue

        cache_path = target / CACHE_FILENAME
        if cache_path.is_file() and not args.force:
            print(f"  - Skip {target}: cache already exists "
                  f"(pass --force to overwrite)")
            skipped.append(target)
            continue

        print(f"\n{'=' * 70}\nPrecomputing cache for {target}\n{'=' * 70}")

        bar = None
        last_total = [0]

        def progress(current, total):
            if tqdm is not None:
                if bar is None or last_total[0] != total:
                    pass
            else:
                if current == total or current == 1 or current % 50 == 0:
                    print(f"  frame {current}/{total}")

        if tqdm is not None:
            with tqdm(total=0, unit="frame",
                      desc=str(target.name)) as bar:
                def progress(current, total):
                    if bar.total != total:
                        bar.total = total
                        bar.refresh()
                    bar.n = current
                    bar.refresh()

                try:
                    out = build_cache(
                        target,
                        backend_name=args.backend,
                        include_range_doppler=not args.no_fft,
                        force=args.force,
                        progress_callback=progress,
                    )
                    successes.append(out)
                    bar.close()
                    print(f"  -> {out} "
                          f"({out.stat().st_size / (1024 * 1024):.1f} MB)")
                except Exception as exc:  # noqa: BLE001
                    bar.close()
                    print(f"  ! Failed: {exc}")
                    failures.append((target, str(exc)))
        else:
            try:
                out = build_cache(
                    target,
                    backend_name=args.backend,
                    include_range_doppler=not args.no_fft,
                    force=args.force,
                    progress_callback=progress,
                )
                successes.append(out)
                print(f"  -> {out} "
                      f"({out.stat().st_size / (1024 * 1024):.1f} MB)")
            except Exception as exc:  # noqa: BLE001
                print(f"  ! Failed: {exc}")
                failures.append((target, str(exc)))

    print(f"\n{'=' * 70}")
    print(f"Done. {len(successes)} cache(s) written, "
          f"{len(skipped)} skipped, {len(failures)} failed.")
    if failures:
        print("Failures:")
        for path, msg in failures:
            print(f"  - {path}: {msg}")
        sys.exit(1)


def cmd_reconstruct(args) -> None:
    import subprocess
    from pathlib import Path
    from nerve.config import get_data_root

    recon_dir = Path(__file__).parent / "extraction" / "reconstruction"
    script = recon_dir / "run_reconstruction.py"
    default_weights = recon_dir / "weights" / "E2VID_lightweight.pth.tar"

    weights = args.weights or str(default_weights)
    if not Path(weights).exists():
        print(f"Error: model weights not found at {weights}", file=sys.stderr)
        print("Download E2VID_lightweight.pth.tar (E2VID, Rebecq et al.) from "
              "https://download.ifi.uzh.ch/rpg/web/data/E2VID/models/E2VID_lightweight.pth.tar "
              f"and place it in {recon_dir / 'weights' / ''}, or pass --weights PATH", file=sys.stderr)
        sys.exit(1)

    if args.input:
        inputs = [args.input]
        outputs = [args.output_dir or str(Path(args.input).parent)]
    elif args.session:
        data_root = get_data_root(args.data_root)
        session_dir = data_root / args.session
        if not session_dir.is_dir():
            for sub in ("train", "val", "test"):
                candidate = data_root / sub / args.session
                if candidate.is_dir():
                    session_dir = candidate
                    break
            else:
                print(f"Session not found: {args.session}", file=sys.stderr)
                sys.exit(1)

        sensors = args.sensors or ["davis", "prophesee"]
        inputs = []
        outputs = []
        for sensor in sensors:
            events = session_dir / sensor / "events.hdf5"
            if events.exists():
                inputs.append(str(events))
                outputs.append(str(session_dir / sensor))
            else:
                print(f"  Skipping {sensor}/ (no events.hdf5)")
    else:
        print("Error: provide --session or --input.", file=sys.stderr)
        sys.exit(1)

    for inp, out in zip(inputs, outputs):
        print(f"  Reconstructing {inp} -> {out}/ ...")
        cmd = [
            sys.executable, str(script),
            "-i", inp,
            "-o", out,
            "-c", weights,
            "-t", args.output_type,
            "--fps", str(args.fps),
        ]
        if args.use_gpu:
            cmd.append("--use_gpu")
        subprocess.run(cmd, cwd=str(recon_dir), check=True)
        print(f"    -> {out}/reconstruction.mp4")
        print(f"    -> {out}/events.mp4")


def _session_dir(data_root, name):
    """A session directory under the data root, also looking in train/, val/ and test/."""
    from nerve.config import get_data_root

    root = get_data_root(data_root)
    for candidate in (root / name, root / "train" / name, root / "val" / name, root / "test" / name):
        if candidate.is_dir():
            return candidate
    print(f"Session not found: {name}", file=sys.stderr)
    sys.exit(1)


def cmd_visualize(args) -> None:
    from nerve.extraction.plot.visualize_annotations import (
        render_annotations,
        visualize_session_sensor,
    )

    if args.input:
        if args.output is None:
            print("Error: at least one -o OUTPUT_PATH MODE pair is required "
                  "when using --input.", file=sys.stderr)
            sys.exit(1)
        render_annotations(
            args.input,
            [(p, m) for p, m in args.output],
            background=args.background or "",
            background_delay_ms=args.background_delay,
            from_ms=args.from_ms,
            to_ms=args.to_ms,
        )
        return

    if not args.session:
        print("Error: provide --session (or --input for raw mode).",
              file=sys.stderr)
        sys.exit(1)

    session_dir = _session_dir(args.data_root, args.session)
    sensors = args.sensors or ["rgb", "davis", "prophesee"]
    modes = args.modes or ["only_base", "only_human_pose", "only_human_seg", "all"]

    for sensor in sensors:
        sensor_dir = session_dir / sensor
        ann_file = sensor_dir / "annotations" / "annotations.json"
        if not ann_file.exists():
            print(f"  Skipping {sensor}/ (no annotations)")
            continue
        print(f"  Rendering {sensor}/ ...")
        created = visualize_session_sensor(
            sensor_dir,
            modes=modes,
            background=args.background or "",
            background_delay_ms=args.background_delay,
            from_ms=args.from_ms,
            to_ms=args.to_ms,
        )
        for p in created:
            print(f"    -> {p}")


def cmd_review(args) -> None:
    from nerve.extraction.plot.review_session import LABELLED, STREAMS, SessionReview

    def parse(items, allowed, option):
        offsets = {}
        for item in items or []:
            stream, _, ms = item.partition("=")
            if stream not in allowed or not ms:
                print(f"Error: {option} expects NAME=MS with NAME one of {', '.join(allowed)}",
                      file=sys.stderr)
                sys.exit(1)
            offsets[stream] = float(ms)
        return offsets

    review = SessionReview(_session_dir(args.data_root, args.session),
                           offsets_ms=parse(args.offset, STREAMS, "--offset"),
                           label_offsets_ms=parse(args.label_offset, LABELLED, "--label-offset"),
                           raw_timings=args.raw_timings)
    try:
        path, n = review.write(args.output or f"{args.session}_review.webm", start_s=args.start,
                               duration_s=args.duration, fps=args.fps, window_ms=args.window_ms)
    finally:
        review.close()
    print(f"{n} frames -> {path}")


def cmd_train(args) -> None:
    from nerve.training.train import (
        import_exp_from_file,
        train_yolox,
        train_yolov8,
        train_reyolov8,
        train_rvt,
    )

    if args.no_wandb:
        os.environ["WANDB_MODE"] = "disabled"
    elif args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    print("=" * 70)
    print("NERVE Training Runner")
    print("=" * 70)
    print(f"\nLoading experiment from: {args.config}")

    Exp = import_exp_from_file(args.config)
    exp = Exp()
    print("\n" + str(exp))

    config = exp.to_dict()
    model_type = config.get("model_type", "unknown")

    # Forward CLI overrides into the config dict
    if args.batch_size is not None:
        config["batch"] = args.batch_size
        config["batch_size"] = args.batch_size
    if args.epochs is not None:
        config["epochs"] = args.epochs
        config["max_epochs"] = args.epochs
    if args.device:
        config["device"] = args.device
    if args.resume:
        config["resume"] = args.resume
    if args.experiment_name:
        config["name"] = args.experiment_name
    if args.pretrained:
        config["pretrained"] = os.path.abspath(args.pretrained)
    if args.seed is not None:
        # a seeded run gets its own output directory (<experiment>_seed<N>) unless -expn names one
        config["seed"] = args.seed
        if not args.experiment_name:
            config["name"] = f"{config.get('name') or config.get('exp_name')}_seed{args.seed}"
        if "exp_name" in config:  # YOLOX and RVT name their output after it (ultralytics rejects unknown keys)
            config["exp_name"] = config["name"]
    if args.fp16:
        config["fp16"] = True
        config["amp"] = True
    if args.verbose:
        config["verbose"] = True

    # Build a lightweight namespace that the trainer functions expect as `args`
    train_args = argparse.Namespace(
        batch_size=args.batch_size,
        epochs=args.epochs,
        imgsz=None,
        workers=None,
        lr=None,
        device=args.device or "",
        resume=args.resume,
        experiment_name=args.experiment_name,
        cache=False,
        verbose=args.verbose,
        fp16=args.fp16,
        wandb_project=args.wandb_project,
        no_wandb=args.no_wandb,
    )

    print(f"\nModel Type: {model_type.upper()}")
    print("=" * 70)

    try:
        if model_type == "yolox":
            result_dir = train_yolox(config, train_args)
        elif model_type == "yolov8":
            result_dir = train_yolov8(config, train_args)
        elif model_type == "reyolov8":
            result_dir = train_reyolov8(config, train_args)
        elif model_type == "rvt":
            result_dir = train_rvt(config, train_args)
        else:
            print(f"Unknown model type: {model_type}")
            sys.exit(1)

        print("\n" + "=" * 70)
        print("Training completed successfully!")
        if result_dir:
            print(f"Results saved to: {result_dir}")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n" + "=" * 70)
        print("Training interrupted by user")
        print("=" * 70)


def main(argv: list[str] | None = None) -> None:
    def data_root_parent(default):
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument(
            "--data-root", metavar="PATH", default=default,
            help="Override data root directory (default: $NERVE_DATA_ROOT or ~/.nerve/data/)",
        )
        return p

    # Subcommands accept --data-root too, but must not overwrite a value given
    # before the subcommand (`nerve --data-root X list`) with their own default.
    shared = data_root_parent(argparse.SUPPRESS)

    parser = argparse.ArgumentParser(
        prog="nerve",
        description="NERVE dataset toolkit — download, explore, process, train",
        parents=[data_root_parent(None)],
    )

    subs = parser.add_subparsers(dest="command")

    # --- list ---
    p_list = subs.add_parser("list", help="List and filter sessions",
                             parents=[shared])
    _add_filter_args(p_list)
    p_list.add_argument("--format", choices=["table", "json"], default="table")
    p_list.add_argument("--export", metavar="PATH",
                        help="Export matching session names to a .txt file")

    # --- download ---
    p_dl = subs.add_parser("download", help="Download sessions from 4TU",
                           parents=[shared])
    p_dl.add_argument("sessions", nargs="*", metavar="SESSION",
                      help="Specific session names to download")
    _add_filter_args(p_dl)
    p_dl.add_argument("--utils", action="store_true",
                      help="Download the utils.tar.gz archive")
    p_dl.add_argument("--dry-run", action="store_true",
                      help="Show what would be downloaded without downloading")

    # --- download-pretrained ---
    p_dlp = subs.add_parser("download-pretrained",
                            help="Download the pretrained weights of the DVS-only vs DVS+Radar comparison from 4TU")
    p_dlp.add_argument("names", nargs="*", metavar="NAME",
                       help="Models to download, e.g. yolov8n_evk4_dvs-radar (see --list)")
    p_dlp.add_argument("--model", help="yolov8n, yolox-tiny, reyolov8n or rvt-tiny")
    p_dlp.add_argument("--camera", help="davis346 or evk4")
    p_dlp.add_argument("--input", help="dvs or dvs-radar")
    p_dlp.add_argument("--all", action="store_true", help="Download every model")
    p_dlp.add_argument("--list", action="store_true", help="List the models and their test scores; download nothing")
    p_dlp.add_argument("--dest", metavar="PATH", default=None,
                       help="Target folder (default: $NERVE_PRETRAINED or ~/.nerve/pretrained/)")

    # --- generate ---
    p_gen = subs.add_parser("generate", help="Generate training dataset",
                            parents=[shared])
    _add_filter_args(p_gen)
    p_gen.add_argument("--template", required=True,
                       help="Template name (e.g. reyolov8_distance) or path to a .json file")
    p_gen.add_argument("--dest", required=True,
                       help="Output dataset directory")
    p_gen.add_argument("--split-label",
                       help="Split name for output directory (train/val/test)")
    p_gen.add_argument("--clean", action="store_true",
                       help="Remove existing output directory before generating")
    p_gen.add_argument("--add", action="store_true",
                       help="Append to an existing dataset instead of failing")
    p_gen.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose output")
    p_gen.add_argument("--jobs", "-j", nargs="?", const="auto", metavar="N",
                       help="Generate N sessions at a time, each in a process of its own, and merge "
                            "them into the same dataset as without --jobs; 'auto' (or no N): as many "
                            "as the CPUs and the memory allow. Rerun the command to finish an "
                            "interrupted run")
    p_gen.add_argument("--shard", metavar="I/M",
                       help="Generate only share I (0 to M-1) of M of the sessions, without merging "
                            "(one array task each on a cluster; combines with --jobs, default auto); "
                            "then `nerve merge` with the same --dest and --split-label")
    p_gen.add_argument("--keep-parts", action="store_true",
                       help="With --jobs: keep the per-session parts (hard links into the dataset) "
                            "after merging them")

    # --- merge ---
    p_merge = subs.add_parser(
        "merge", help="Merge the sessions of `nerve generate --shard` (or of an interrupted "
                      "--jobs run) into the dataset", parents=[shared])
    p_merge.add_argument("--dest", required=True, help="--dest of the nerve generate runs")
    p_merge.add_argument("--split-label", help="--split-label of the nerve generate runs")
    p_merge.add_argument("--keep-parts", action="store_true",
                         help="Keep the per-session parts after merging them")
    p_merge.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")

    # --- enrich ---
    subs.add_parser(
        "enrich",
        help="Scan local sessions and cache their metadata (duration, sensors, etc.)",
        parents=[shared],
    )

    # --- precompute-radar-cache ---
    p_prc = subs.add_parser(
        "precompute-radar-cache",
        help=("Pre-extract per-frame radar point clouds and Range-Doppler "
              "maps to a portable HDF5 file, so that downstream users "
              "without the radar DSP library can still generate datasets."),
        parents=[shared],
    )
    p_prc.add_argument(
        "sessions", nargs="*", metavar="SESSION",
        help="Session names (resolved against --data-root). Mutually "
             "exclusive with --path.",
    )
    _add_filter_args(p_prc)
    p_prc.add_argument(
        "--path", nargs="+", metavar="DIR",
        help="One or more radar recording directories (e.g. "
             "/data/.../session/ti_radar). Mutually exclusive with "
             "session-name resolution.",
    )
    p_prc.add_argument(
        "--radar-subdir", default="ti_radar",
        help="Subdirectory inside each session that holds the radar "
             "recording (default: ti_radar).",
    )
    p_prc.add_argument(
        "--backend", default=None,
        help="Source radar backend identifier. Defaults "
             "to the first registered non-cached backend.",
    )
    p_prc.add_argument(
        "--no-fft", action="store_true",
        help="Skip Range-Doppler maps to produce a much smaller cache "
             "(point cloud only). Use only if your dataset settings "
             "have store_fft=false.",
    )
    p_prc.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing radar_cache.h5.",
    )

    # --- visualize ---
    p_vis = subs.add_parser(
        "visualize",
        help="Render annotation overlay videos for a session",
        parents=[shared],
    )
    p_vis.add_argument(
        "--session", type=str, default=None,
        help="Session name (e.g. 2023-10-26_15-34-07). "
             "Renders all requested sensors.",
    )
    p_vis.add_argument(
        "--sensors", nargs="+", default=None,
        metavar="SENSOR",
        help="Sensor directories to visualize (default: rgb davis prophesee)",
    )
    p_vis.add_argument(
        "--modes", nargs="+", default=None,
        metavar="MODE",
        choices=["all", "only_base", "only_human_pose", "only_human_seg"],
        help="Visualization modes (default: all four)",
    )
    p_vis.add_argument(
        "-i", "--input", type=str, default=None,
        help="Raw mode: path to a specific annotations.json",
    )
    p_vis.add_argument(
        "-o", "--output", action="append", nargs=2,
        metavar=("PATH", "MODE"),
        help="Raw mode: output path and mode (repeatable)",
    )
    p_vis.add_argument(
        "-b", "--background", type=str, default=None,
        help="Background video (.mp4) for compositing",
    )
    p_vis.add_argument(
        "--background-delay", type=int, default=0,
        help="Temporal offset for background video (ms)",
    )
    p_vis.add_argument(
        "--from-ms", type=int, default=-1,
        help="Start rendering from this timestamp (ms)",
    )
    p_vis.add_argument(
        "--to-ms", type=int, default=-1,
        help="Stop rendering at this timestamp (ms)",
    )

    # --- review ---
    p_rev = subs.add_parser(
        "review",
        help="Render a synchronized multi-sensor review video of a session "
             "(events, depth, radar and annotations at the same instant)",
        parents=[shared],
    )
    p_rev.add_argument("--session", type=str, required=True, help="Session name.")
    p_rev.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output video, .webm (plays in browsers and VS Code) or .mp4 "
             "(default: SESSION_review.webm)",
    )
    p_rev.add_argument(
        "--start", type=float, default=0.0,
        help="Start, in seconds after the first camera stream starts (default: 0)",
    )
    p_rev.add_argument(
        "--duration", type=float, default=None,
        help="Length in seconds (default: until the last stream ends)",
    )
    p_rev.add_argument("--fps", type=float, default=30.0, help="Frames per second (default: 30)")
    p_rev.add_argument(
        "--window-ms", type=float, default=None,
        help="Event accumulation window in ms (default: one frame, 1000/fps)",
    )
    p_rev.add_argument(
        "--offset", action="append", metavar="STREAM=MS",
        help="Shift a stream (data and labels) on the host clock to try a timing correction, "
             "e.g. davis=-40 (streams: davis, prophesee, rgb, ti_radar, infineon_radar). Repeatable.",
    )
    p_rev.add_argument(
        "--label-offset", action="append", metavar="CAMERA=MS",
        help="Show a camera's labels later (positive) or earlier than its own data, to check the "
             "label timing, e.g. davis=200 (cameras: davis, prophesee, rgb). Repeatable.",
    )
    p_rev.add_argument(
        "--raw-timings", action="store_true",
        help="Place the event cameras by timings.json alone, without the empirical stream delay "
             "the dataset uses to pair them with the RGB labels.",
    )

    # --- reconstruct ---
    p_rec = subs.add_parser(
        "reconstruct",
        help="Reconstruct intensity frames from event camera data (E2VID)",
        parents=[shared],
    )
    p_rec.add_argument(
        "--session", type=str, default=None,
        help="Session name. Reconstructs events for the requested sensor directories.",
    )
    p_rec.add_argument(
        "--sensors", nargs="+", default=None,
        metavar="SENSOR",
        help="Sensor directories to reconstruct (default: davis prophesee)",
    )
    p_rec.add_argument(
        "-i", "--input", type=str, default=None,
        help="Raw mode: path to a specific events.hdf5 file",
    )
    p_rec.add_argument(
        "--output-dir", type=str, default=None,
        help="Raw mode: output directory (default: same directory as input)",
    )
    p_rec.add_argument(
        "--weights", type=str, default=None,
        help="Path to E2VID model weights (.pth.tar)",
    )
    p_rec.add_argument(
        "--fps", type=float, default=60.0,
        help="Output video frame rate (default: 60)",
    )
    p_rec.add_argument(
        "--output-type", type=str, default="lossy-video",
        choices=["img", "lossy-video", "lossless-video"],
        help="Output format (default: lossy-video)",
    )
    p_rec.add_argument(
        "--use-gpu", action="store_true",
        help="Use GPU for reconstruction",
    )

    # --- train ---
    p_train = subs.add_parser("train", help="Train a model",
                              parents=[shared])
    p_train.add_argument("--config", required=True,
                         help="Experiment config file (.py with Exp class)")
    p_train.add_argument("-b", "--batch-size", type=int, default=None,
                         help="Batch size (overrides config)")
    p_train.add_argument("--epochs", type=int, default=None,
                         help="Number of epochs (overrides config)")
    p_train.add_argument("--device", type=str, default="",
                         help="Device to use (e.g. 0, 1, cpu)")
    p_train.add_argument("--resume", type=str, default=None,
                         help="Path to checkpoint to resume training from")
    p_train.add_argument("-expn", "--experiment-name", type=str, default=None,
                         help="Experiment name (overrides config)")
    p_train.add_argument("--pretrained", type=str, default=None,
                         help="Weights to start from (overrides the experiment's pretrained)")
    p_train.add_argument("--seed", type=int, default=None,
                         help="Random seed (overrides config); the run is named <experiment>_seed<N> "
                              "unless -expn is given")
    p_train.add_argument("--verbose", "-v", action="store_true",
                         help="Verbose output")
    p_train.add_argument("--fp16", action="store_true",
                         help="Use FP16 mixed precision training")
    p_train.add_argument("--no-wandb", action="store_true",
                         help="Disable Weights & Biases logging")
    p_train.add_argument("--wandb-project", type=str, default=None,
                         help="W&B project name")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "list":
        cmd_list(args)
    elif args.command == "download":
        cmd_download(args)
    elif args.command == "download-pretrained":
        cmd_download_pretrained(args)
    elif args.command == "enrich":
        cmd_enrich(args)
    elif args.command == "precompute-radar-cache":
        cmd_precompute_radar_cache(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "merge":
        cmd_merge(args)
    elif args.command == "visualize":
        cmd_visualize(args)
    elif args.command == "review":
        cmd_review(args)
    elif args.command == "reconstruct":
        cmd_reconstruct(args)
    elif args.command == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
