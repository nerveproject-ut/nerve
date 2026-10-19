# NERVE: Neuromorphic Vision and Radar Ensemble

Toolkit for the [NERVE dataset](https://data.4tu.nl/private_datasets/P__tQrgzZrxjxOrW-m8z5aanY6Ty9r8440mntZGDj20) on 4TU.ResearchData: download sessions selectively, explore them, convert raw sensor data, generate training sets and train event-based detectors, from the command line or Python.

The dataset is described in the IJCNN 2026 paper [NERVE: A Neuromorphic Vision and Radar Ensemble for Multi-Sensor Fusion Research](https://doi.org/10.1109/IJCNN69854.2026.11729325); please cite it if you use NERVE (see [Citation and license](#citation-and-license)).

## Pretrained models

Sixteen pretrained detectors are on 4TU with the dataset: YOLOv8n, YOLOX-Tiny, ReYOLOv8n and RVT-Tiny, each for the DAVIS346 and the EVK4, with events only (`dvs`) and with events plus TI radar (`dvs-radar`). Their test scores below are new results, obtained after bug fixes in the toolkit; `nerve download-pretrained --list` prints them without downloading anything:

```
$ nerve download-pretrained --list
name                                 recipe                              test AP   distance MAE     size
yolov8n_davis346_dvs                 yolov8_davis_dvs.py                    36.9         0.69 m      8 MB
yolov8n_davis346_dvs-radar           yolov8_davis_radar.py                  37.9         0.60 m      8 MB
yolov8n_evk4_dvs                     yolov8_evk4_dvs.py                     36.7         0.58 m      8 MB
yolov8n_evk4_dvs-radar               yolov8_evk4_radar.py                   36.8         0.46 m      8 MB
yolox-tiny_davis346_dvs              yolox_davis_dvs.py                     22.2         0.50 m     23 MB
yolox-tiny_davis346_dvs-radar        yolox_davis_radar.py                   29.9         0.50 m     23 MB
yolox-tiny_evk4_dvs                  yolox_evk4_dvs.py                      26.8         0.53 m     23 MB
yolox-tiny_evk4_dvs-radar            yolox_evk4_radar.py                    34.2         0.49 m     23 MB
reyolov8n_davis346_dvs               reyolov8_davis_dvs.py           40.8 / 28.3  0.55 / 0.45 m     11 MB
reyolov8n_davis346_dvs-radar         reyolov8_davis_radar.py         41.5 / 44.0  0.51 / 0.55 m     11 MB
reyolov8n_evk4_dvs                   reyolov8_evk4_dvs.py            50.1 / 50.7  0.30 / 0.26 m     11 MB
reyolov8n_evk4_dvs-radar             reyolov8_evk4_radar.py          52.3 / 53.3  0.36 / 0.35 m     11 MB
rvt-tiny_davis346_dvs                rvt_davis_dvs.py                       45.3         0.66 m     33 MB
rvt-tiny_davis346_dvs-radar          rvt_davis_radar.py                     44.6         0.60 m     33 MB
rvt-tiny_evk4_dvs                    rvt_evk4_dvs.py                        48.0         0.47 m     33 MB
rvt-tiny_evk4_dvs-radar              rvt_evk4_radar.py                      48.2         0.48 m     33 MB
16 model(s). Test split; ReYOLOv8n on clips / whole sequences.
```

`test AP` is the AP on the test split of the training dataset the model was trained on (the `dataset` of `list_pretrained()`, e.g. `yolo_evk4`): COCO AP (pycocotools) for YOLOv8n, YOLOX-Tiny and RVT-Tiny, the mAP50-95 of its own validator for ReYOLOv8n, on clips and on whole sequences. `distance MAE` is the mean absolute error of the predicted distance. AP50 is in `list_pretrained()` as well. On a dataset generated anew the scores differ slightly. `nerve download-pretrained NAME` downloads a model; see [Training](#training).

- [Dataset](#dataset)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [Python API](#python-api)
- [Radar backends](#radar-backends)
- [Dataset generation](#dataset-generation)
- [Training](#training)
- [Walkthrough notebooks](#walkthrough-notebooks)
- [Package layout](#package-layout)
- [Session quality](#session-quality)
- [Extending NERVE](#extending-nerve)
- [Citation and license](#citation-and-license)

## Dataset

Indoor recordings of people in office and lab scenes, captured by five synchronised sensors, with automatically generated COCO annotations mapped into every camera's view.

| | |
|---|---|
| Sessions | 116 (94 train / 11 val / 11 test), October 2023 to January 2024 |
| Duration | ~257 minutes |
| Size | ~474 GB of per-session `.tar.gz` archives, ~668 GB extracted |
| Annotated frames | 921,349 on the RGB view, 2.76 M over the three camera views |
| Annotations | 9.7 M on the RGB view, 25.2 M over the three camera views |
| Classes | 56 COCO classes occur; the 16 below have at least 5,000 RGB annotations each and are the recommended benchmark classes |
| Formats | HDF5 events and radar, COCO JSON, MP4 depth, SensorML-style JSON metadata |
| Download | [4TU.ResearchData](https://data.4tu.nl/private_datasets/P__tQrgzZrxjxOrW-m8z5aanY6Ty9r8440mntZGDj20), one archive per session; `nerve download` fetches, verifies and extracts them (see [Quick start](#quick-start)). The training datasets and pretrained weights of the DVS-only vs DVS+Radar comparison are there too (see [Training](#training)) |

<details>
<summary>The 16 benchmark classes (RGB-view annotation counts)</summary>

| Class | Annotations | Class | Annotations |
|---|--:|---|--:|
| chair | 3,520,092 | dining table | 257,684 |
| person | 2,241,868 | mouse | 158,385 |
| laptop | 1,303,015 | keyboard | 127,902 |
| tv | 490,378 | book | 41,683 |
| cup | 483,293 | wine glass | 25,811 |
| bottle | 423,530 | refrigerator | 24,898 |
| potted plant | 283,368 | remote | 12,664 |
| cell phone | 273,196 | apple | 5,555 |

</details>

### Sensors

![NERVE sensor setup](walkthroughs/figures/Picture2.png)

| Sensor | Type | Output |
|---|---|---|
| Prophesee EVK4 | event camera | 1280 x 720 events |
| iniVation DAVIS346 | event camera | 346 x 260 events |
| TI AWR1443BOOST | 77 GHz FMCW radar, 3 TX x 4 RX | raw ADC, ~11 Hz |
| Infineon Position2Go | 24 GHz FMCW radar, 1 TX x 2 RX | raw ADC, 4 Hz, in 54 of the 116 sessions; raw data only |
| Intel RealSense L515 | RGB-D (LiDAR) | 1280 x 720 depth at 30 Hz; RGB used for labelling only |

The RGB video is not distributed, for privacy. Calibration (intrinsics, distortion, extrinsics) ships with the package in `nerve/data/mappings/`, and each session's `timings.json` holds the stream start times in the form the NERVE tools read them (`GetDelay_ms` in `nerve.extraction.mapping`).

The TI radar records 128 chirp loops of 256 samples (77.0 to 78.8 GHz, 30 MHz/µs, 5 Msps) every 90 ms, which gives range bins of 0.098 m and an unambiguous range of 25 m; `radar_cache.h5` covers 0 to 20 m (206 range bins).

### Session archive

```
2023-10-26_15-37-59/
├── session_metadata.json            # sensors, duration, per-class annotation statistics
├── timings.json                     # start time of every stream
├── davis/events.hdf5                # DAVIS346 events (t, x, y, p)
├── davis/annotations/annotations.json
├── prophesee/events.hdf5            # EVK4 events (x, y, p, t)
├── prophesee/evk4_events.bias       # EVK4 bias settings (all six at the default, 0)
├── prophesee/annotations/annotations.json
├── rgb/annotations/annotations.json # labels in RGB space (the source of the others)
├── L515_depth.mp4                   # 16-bit depth (gray16le)
├── L515_depth_confidence.mp4
├── L515_depth_unit.txt              # metres per depth count
├── radar_and_davis346_events.rad    # raw DAVIS346 + Infineon recording
├── infineon_radar/                  # Infineon ADC frames captured during the session, if any (raw only)
└── ti_radar/                        # TI ADC frames (recording.xml, captured_data/set000/data.h5, chirp config)
    └── radar_cache.h5
```

Sessions converted with an older toolkit version keep the EVK4 events in `evk4_events.hdf5` at the top level. `python -m nerve.migrate_sessions` moves them and writes the Infineon frames captured during that recording to `infineon_radar/`, and `python -m nerve.validate_sessions` reports missing or unexpected files.

Annotation fields: `bbox`, `area`, `category_id`, `conf`, `segmentation` (polygons), `keypoints` (17 COCO keypoints for people; empty where the pose model found none), `parts` (body-part segmentation), `track_id` (stable across frames), `avg_distance` (metres, from L515 depth; -1 where the depth is unreliable, mostly for small objects) and `distance_points` (an `x, y, distance` mesh over the object). Walkthrough 03 explains how they are computed. The DAVIS346 and EVK4 labels are the RGB labels projected into those views at the object's distance; a label without a known distance is projected at the nearest known distance of the same track, else at the median of its class or of the recording, and keeps `avg_distance` -1. Labels whose box collapses at the border of those views (no width or height: the object lies just outside, or the EVK4 fisheye model folds back) are left out. Every image entry names `images/0.jpg`, a black placeholder of the view's size: the RGB video is not distributed and the DAVIS346 frames were not recorded.

The depth recording of session 2023-12-07_12-01-51 holds a single frame, so its metadata does not list `l515_depth` as available. Its labels come from the same labeller run on the RGB video without depth, so none of its distances are known and its DAVIS346 and EVK4 labels are projected as if every object were 3 m away (for people 2 to 5 m away that is at most 4 px off in the DAVIS346 view and 8 px in the EVK4 view). Its EVK4 stream starts 3.704 s after the first RGB frame, as measured, instead of with it.

In 19 other sessions, 1,655 depth frames (0.36 % of all) are blank, with no depth anywhere in the frame (at most 335 frames, 11 s, in 2024-01-08_11-06-59); skip them when you use the depth.

## Installation

Python 3.9 or later, in a virtual environment:

```bash
git clone https://github.com/nerveproject-ut/nerve.git
cd nerve
python -m venv .venv && source .venv/bin/activate   # or: conda create -n nerve python=3.10 && conda activate nerve
pip install -e .                  # download and explore
pip install -e ".[all]"           # plus extraction, processing, training and the notebooks
```

The extras `extraction`, `processing`, `training`, `hyperopt` (training plus Optuna, for the hyperparameter search) and `walkthroughs` can also be installed separately. Converting EVK4 `.raw` files additionally needs Prophesee's [OpenEB](https://github.com/prophesee-ai/openeb), which is not on PyPI. Label extraction with distances reads the L515 depth video with the `ffmpeg` and `ffprobe` programs, which pip does not install either (`conda install -c conda-forge ffmpeg`, or your system's package); `nerve visualize` and `nerve reconstruct` also use ffmpeg when it is there (H.264) and fall back to OpenCV (MPEG-4) otherwise.

Data goes to `~/.nerve/data` unless you set `NERVE_DATA_ROOT` or pass `--data-root` (CLI) / `data_root=` (Python), which takes precedence:

```bash
export NERVE_DATA_ROOT=/mnt/big_disk/nerve
```

## Quick start

```bash
nerve list --split val                                   # browse; no download needed
nerve download --split val                               # download and extract
nerve generate --split val --template reyolov8_distance --dest ./datasets/reyolo
nerve train --config nerve/training/experiments/templates/reyolov8_distance.py
```

```python
from nerve import registry, remote

for s in registry.filter_sessions(split="train", min_persons=2, max_size_gb=1.0):
    print(s.name, f"{s.size_gb:.2f} GB", f"{s.duration_seconds:.0f} s")

remote.download_session("2023-10-26_15-37-59")
```

## Command line

`list`, `download`, `generate` and `precompute-radar-cache` share the session filters `--split`, `--from-file` (one session name per line), `--min-duration`, `--max-duration`, `--min-persons`, `--categories`, `--sensors`, `--groups` and `--max-size` (e.g. `2G`), plus `--data-root`. `--sensors` takes `davis346`, `evk4`, `ti_radar`, `infineon_radar`, `l515_depth` and `l515_rgb` (labels in RGB space; the RGB video itself is not distributed). `--min-persons N` keeps sessions in which at least N people are labelled at the same time, in frames that add up to at least one second (`max_persons_at_once` in the registry; the number of person track IDs over-counts people, because tracks break).

| Command | Purpose | Notable options |
|---|---|---|
| `nerve list` | browse the bundled registry | `--format json`, `--export sessions.txt` |
| `nerve download [NAMES]` | download and extract archives, resuming interrupted downloads | `--dry-run` |
| `nerve download-pretrained [NAMES]` | download the pretrained weights of the DVS-only vs DVS+Radar comparison | `--list`, `--model`, `--camera`, `--input`, `--all`, `--dest` |
| `nerve enrich` | cache the metadata of local sessions | |
| `nerve generate` | build a training set | `--template`, `--dest`, `--split-label`, `--clean`, `--add`, `--jobs`, `--shard` |
| `nerve merge` | merge the sessions of `nerve generate --shard` runs into the dataset | `--dest`, `--split-label`, `--keep-parts` |
| `nerve precompute-radar-cache [NAMES]` | store radar outputs in `radar_cache.h5` | `--path`, `--backend`, `--no-fft`, `--force` |
| `nerve visualize` | render annotation overlay videos | `--session`, `--sensors`, `--modes` |
| `nerve review` | check alignment: all sensors and labels at the same instant, as a video | `--session`, `--start`, `--duration`, `--offset STREAM=MS` |
| `nerve reconstruct` | E2VID intensity video from events | `--session`, `--sensors`, `--use-gpu` |
| `nerve train` | train a model from an experiment file | `--config`, `--seed`, `--pretrained`, `--device`, `--epochs`, `--no-wandb` |

```bash
nerve list --min-persons 3 --categories person laptop --export busy.txt
nerve download --from-file busy.txt --dry-run
nerve generate --from-file busy.txt --split-label train --template rvt_distance --dest ./rvt --add
```

`nerve review` shows every sensor at the same instant: the DAVIS346 and EVK4 events with their labels, the L515 depth with the RGB labels and the projected TI radar detections, and a top view of the radar detections next to the labelled people. Radar frames are placed by their timestamps, and the event cameras the way the dataset pairs them with the RGB labels (`timings.json` plus the empirical DAVIS delay in `empiric_delay_ms`; `--raw-timings` leaves that out). `--offset` shifts a whole stream and `--label-offset` a camera's labels against its own data, to try timing corrections. It writes WebM (plays in browsers and VS Code) at about 0.1 s per frame. In Jupyter, `SessionReview(session_dir).player()` from `nerve.extraction.plot.review_session` gives the same view with play, step and offset controls.

## Python API

```python
from nerve import registry, remote
from nerve.session_list import read_session_list, write_session_list, export_session_list, resolve_session_paths

sessions = registry.filter_sessions(split="train", min_duration=30, categories=["person"],
                                    sensors=["ti_radar"], max_size_gb=5)
print(len(sessions), f"{registry.total_size(sessions):.1f} GB")
info = registry.get_session("2023-10-26_15-37-59")   # SessionInfo: name, split, size_gb, duration_seconds,
                                                     # sensors_available, annotations, aggregate, ...

remote.download_sessions(registry.session_names(sessions), data_root="./data")
remote.download_split("val")
remote.download_filtered(split="train", min_persons=2, dry_run=True)

write_session_list("mine.txt", registry.session_names(sessions))
export_session_list("test", "test_sessions.txt")
paths = resolve_session_paths("mine.txt", data_root="./data")   # the folder of each listed session
```

Event representations, label mapping and dataset generation are covered in the [walkthroughs](#walkthrough-notebooks).

## Radar backends

Turning raw FMCW ADC data into point clouds and Range-Doppler maps needs a DSP chain (range and Doppler FFTs, MIMO decoding, CFAR detection, angle estimation). The library used to produce the dataset cannot be redistributed, so every session archive ships its output precomputed, and `nerve.radar` defines an interface with interchangeable backends:

- **`cached`** (included) reads the precomputed `radar_cache.h5` in `ti_radar/`: per frame a point cloud `(N, 6)` with `x, y, z` (m) and `vx, vy, vz` (m/s), and a Range-Doppler magnitude map `(range bins, Doppler bins)`. No other backend is needed to use the TI radar, also for dataset generation. The Infineon radar ships its raw frames only.
- **Source backends** read the raw ADC data (`captured_data/set000/data.h5`, also included), for example to run your own detection. Implement one by subclassing `RadarBackend` and registering it:

```python
import numpy as np
from nerve.radar import RadarBackend, register_backend, open_recording, available_backends, get_backend
from nerve.radar.cache import build_cache

class MyBackend(RadarBackend):
    @classmethod
    def from_recording(cls, recording_path, capture_number=0, radar_index=0): ...
    def get_num_frames(self) -> int: ...
    def get_frame_period(self) -> float: ...                   # seconds
    def get_point_cloud(self, frame_idx) -> np.ndarray: ...    # (N, D): x, y, z first, then velocity
    def get_range_doppler(self, frame_idx) -> np.ndarray: ...  # (range bins, Doppler bins)
    def get_raw_adc(self, frame_idx) -> np.ndarray: ...

register_backend("my_backend", MyBackend)
print(available_backends())                                    # ['my_backend', 'cached']

session = "data/2023-10-26_15-37-59"
radar = open_recording(f"{session}/ti_radar")                  # tries "cached" first, then source backends
cached = get_backend("cached").from_recording(f"{session}/ti_radar")    # this backend only
build_cache(f"{session}/ti_radar", backend_name="my_backend", force=True)   # writes ti_radar/radar_cache.h5
```

`build_cache` writes a source backend's output to `radar_cache.h5` in the recording folder, as `nerve precompute-radar-cache --backend NAME` does; `force=True` (`--force`) replaces the cache that came with the session, which only a new download brings back. The command line runs in a process of its own and finds a source backend only through a module `nerve/radar/local_backends.py`: put the `register_backend` call there, and `nerve.radar` imports that module, if it exists, before it first looks up a backend. Dataset generation opens recordings like `open_recording`, so it uses the caches unless told otherwise. To force a backend, set `"radar_backend": "cached"` (or your backend's name) in the radar entry of a template.

## Dataset generation

`nerve generate --template NAME` reads a JSON template from `nerve/generation/templates/` (or a path to your own) that selects the sensors, event representation, resolution, clip mode and radar fusion. Calibration paths in templates use the `$NERVE_MAPPINGS` placeholder.

| Template | Model | Output |
|---|---|---|
| `yolox_yolov8_png` | YOLOX, YOLOv8 | DAVIS346, a frame every 50 ms: a PNG of the event counts of either polarity (capped at 15) and their mean, + COCO JSON |
| `yolox_yolov8_event_rep` | YOLOX, YOLOv8 | DAVIS346, a frame every 50 ms: VTEI with 10 bins, each scaled to 0..1, as `.npy` (more channels than a PNG holds), + COCO JSON. The YOLOX and YOLOv8 trainers here read images, so `.npy` frames need a loader of your own; with `"bins"` of 3 or fewer the frames are PNG |
| `yolox_yolov8_fused_radar` | YOLOX, YOLOv8 | DAVIS346 as `yolox_yolov8_png`, a frame per radar frame (90 ms); also the TI radar's detections projected into the view with their distance (`ti_radar/`), and both fused into one PNG (`davis_radar/`: the two polarities and the radar), with `data_radar.yaml` for it |
| `yolox_yolov8_distance` | YOLOX, YOLOv8 | as `yolox_yolov8_fused_radar` with 16.6 ms of events per frame (capped at 5) |
| `yolox_yolov8_distance_prop` | YOLOX, YOLOv8 | the same for the EVK4: 16.67 ms of events, noise-filtered, averaged down to 640 x 360 |
| `reyolov8_sequence` | ReYOLOv8 | DAVIS346, a frame every 50 ms: VTEI with 5 bins (5 channels), one HDF5 sequence per session (key `1mp`) + `.npy` labels |
| `reyolov8_distance` | ReYOLOv8 | DAVIS346, a frame per radar frame: VTEI with 5 bins over 16.67 ms + the radar distance image (6 channels); every box with its distance |
| `reyolov8_distance_prop` | ReYOLOv8 | the same for the EVK4 at 640 x 360 |
| `rvt_sequence` | RVT | DAVIS346, a frame every 50 ms: stacked histogram with 10 bins per polarity (20 channels), per sequence `event_representations.h5` + `labels.npz` |
| `rvt_distance` | RVT | DAVIS346, a frame per radar frame: VTEI with 5 bins over 16.67 ms + the radar distance image + a decaying memory of the radar returns (7 channels; DVS-only training reads the first 5); every box with its distance |
| `rvt_distance_prop` | RVT | the same for the EVK4 at 640 x 360 |

The suffix `_prop` uses the EVK4 instead of the DAVIS346. A template with the TI radar writes a frame per radar frame, every 90 ms, and its event image holds the last window of events before that moment (16.6 or 16.67 ms; 50 ms in `yolox_yolov8_fused_radar`). The COCO JSON of every template keeps each box's distance (`avg_distance`, -1 where it is not known). Generation supports the TI radar only; the Infineon radar is raw data for your own processing. Event representations (`process_events` in `nerve.processing.event_representations`) are `shist`, `voxel_grid`, `vtei` (Volume of Ternary Event Images) and `mdes` (Mixed Density Event Stacks).

Generation leaves out the stretches that cannot be used (see [Session quality](#session-quality)) and labels whose box collapses at the border of the camera view. `"skip_invalid_intervals": false` and `"keep_collapsed_boxes": true` in the first entry of a template keep them. TI radar frames are placed in time by their sequence numbers, which count lost frames too, so a loss leaves a gap and the frames after it keep their time.

### Several sessions at a time

Without `--jobs`, the sessions are generated one after another in one process, which keeps about two CPU cores busy. `--jobs N` generates N sessions at a time, each in a process of its own, and merges them into the dataset that generating them one after another gives: the same files, frame and sequence numbers, COCO files, `data.yaml` and `view_samples/`. `--jobs` without a number (or `--jobs auto`) runs one session per two CPUs, as many as fit into the available memory, the longest sessions first:

```bash
nerve generate --split train --template rvt_distance --dest ./rvt --jobs
```

Each session is generated into `<split>.parts/` next to the split directory (with its log in `<split>.parts/logs/`), and the sessions are merged when all are done: their files are hard-linked into the dataset, not copied, and the parts are deleted afterwards (`--keep-parts` keeps them). A session that fails does not stop the others, but nothing is merged until all have been generated; running the same command again generates only the sessions that are missing, also after an interruption. `--add` appends to an existing dataset as without `--jobs`; the merge builds the new split next to the existing one and swaps it in, and never writes to the files of the existing dataset. One session needs up to about 14 GB of memory (the longest ones; most need 2 to 5 GB), so `--jobs N` needs N times that for the largest sessions running together. The workers use the devices that a run without `--jobs` uses (a visible GPU too); generation needs no GPU.

On a cluster, `--shard I/M` generates share I (0 to M-1) of M of the sessions, so that each task of an array job generates one share (shares of about equal length, the same division in every task), and `nerve merge` merges the shares when all tasks are done. With SLURM:

```bash
#!/bin/bash
#SBATCH --array=0-7
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
nerve generate --split train --template rvt_distance --dest /scratch/rvt \
    --shard $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT --jobs
```

```bash
sbatch --dependency=afterok:<array job id> --wrap "nerve merge --dest /scratch/rvt --split-label train"
```

Every task has to select the same sessions with the same template. `python -m nerve.generation.merge_datasets --source A/train --target B/train --add` appends a dataset that was generated separately to another one.

## Training

`nerve train --config FILE` runs an experiment file that defines an `Exp` class. Ready-made ones for YOLOX, YOLOv8 and ReYOLOv8 (detection and distance) are in `nerve/training/experiments/templates/`; RVT uses `RVTBase`. Point `dataset_path` / `data_yaml` at the generated dataset:

```python
from nerve.training.experiments import ReYOLOv8Base

class Exp(ReYOLOv8Base):
    def __init__(self):
        super().__init__(dataset_path="./datasets/reyolo", data_yaml="./datasets/reyolo/data.yaml")
        self.channels = 6            # event bins of the generation template (5) + 1 radar channel
        self.process_distance = True
```

Runs are seeded: every experiment uses seed 1 unless it sets `seed` or you pass `--seed N`, which also names the run `<experiment>_seed<N>` so that runs with different seeds do not overwrite each other. With the same seed, code, data, software and GPU type a run repeats exactly. `--pretrained FILE` starts from other weights than the experiment's.

`python -m nerve.training.hyperparameter_tuning -f EXPERIMENT --n-trials N` searches the hyperparameters of a YOLOX or ReYOLOv8 experiment with Optuna (`pip install -e ".[hyperopt]"`); `yolox_hyperopt_template.py` and `reyolov8_hyperopt_template.py` in `nerve/training/experiments/templates/` are starting points, and `--help` lists the search spaces, metrics and multi-GPU options.

`nerve/training/experiments/recipes/` holds the experiment files of the DVS-only vs DVS+Radar comparison: per model family and camera, a DVS-only and a DVS+Radar recipe that differ only in the radar input. `python -m nerve.training.compare run MODEL CAMERA --seeds 0 1 2` trains both for every seed, scores them on the test split and summarises them; for RVT-Tiny it first trains the DVS-only model that both inputs continue from (`rvt_<camera>_pretrain.py`).

The six datasets on which those models were trained and evaluated are on [4TU.ResearchData](https://data.4tu.nl/private_datasets/P__tQrgzZrxjxOrW-m8z5aanY6Ty9r8440mntZGDj20) as well, next to the session archives: `training_dataset_<name>.tar.gz` for `yolo_davis`, `yolo_evk4`, `reyolo_davis`, `reyolo_evk4`, `rvt_davis` and `rvt_evk4`, generated with the templates `yolox_yolov8_distance`, `reyolov8_distance` and `rvt_distance` (`_prop` for the EVK4) by an earlier version of the toolkit, which left out more stretches and placed the TI radar frames one frame period apart; generating them anew gives slightly different datasets. Unpack them into `$NERVE_DATASETS` and correct their paths: the `data*.yaml` files still name the folder the datasets were generated in, so set their `path:` to the new folder, e.g. `sed -i "s|^path: .*|path: $NERVE_DATASETS/yolo_davis|" $NERVE_DATASETS/yolo_davis/data*.yaml`.

**Pretrained weights.** The 16 models of that comparison (four families, two cameras, two inputs) are on 4TU as well. `nerve download-pretrained --list` shows them with their recipes and test scores, and `nerve download-pretrained NAME` (or `--model`, `--camera`, `--input`, `--all`) downloads them to `$NERVE_PRETRAINED` (default `~/.nerve/pretrained/`) and checks their MD5 sums. `--list` names each model's recipe, which the evaluation scripts in `nerve/training/` take together with the checkpoint; an RVT-Tiny model comes with the `hparams.yaml` of its training run, which `python -m nerve.training.eval_rvt` takes with `--hparams` (and the dataset with `--data-path`).

Their test scores are listed at the top of this README, under [Pretrained models](#pretrained-models).

```python
from nerve.pretrained import list_pretrained, download_pretrained
ckpt, = download_pretrained(["yolov8n_evk4_dvs-radar"])   # path of the checkpoint
```

ReYOLOv8, YOLOX and RVT need modified upstream code, which is vendored: `nerve/training/reyolov8/ultralytics/` (a fork of ultralytics 8.0.41 with recurrent backbones), `nerve/training/yoloX/` (YOLOX with a distance head) and `nerve/training/rvt/` (RVT with a distance head and radar inputs). The ReYOLOv8 trainer runs in a subprocess that imports the vendored fork, so it does not conflict with the current `ultralytics` installed for YOLOv8 and label extraction.

## Walkthrough notebooks

Install with `pip install -e ".[walkthroughs]"` and open `walkthroughs/`. Each notebook downloads the smallest session (~0.4 GB) on first use; 06 and 07 only use the bundled metadata.

| Notebook | Content |
|---|---|
| [01 Sensor setup](walkthroughs/01_sensor_setup.ipynb) | sensors, file formats, timing and calibration of one session |
| [02 Raw data exploration](walkthroughs/02_raw_data_exploration.ipynb) | event rate and event frames; radar Range-Doppler maps and point clouds |
| [02b Raw data conversion](walkthroughs/02b_raw_data_conversion.ipynb) | `.rad` and `.raw` to HDF5, Infineon conversion, depth decoding, E2VID |
| [03 Label extraction](walkthroughs/03_label_extraction.ipynb) | detection, segmentation, pose, tracking and distance; running the extractor on a video |
| [04 Cross-sensor mapping](walkthroughs/04_cross_sensor_mapping.ipynb) | mapping labels from RGB to the event cameras, radar to RGB, temporal offsets |
| [05 Event representations](walkthroughs/05_event_representations.ipynb) | shist, voxel grid, VTEI and MDES |
| [06 Dataset generation](walkthroughs/06_dataset_generation.ipynb) | templates, pipeline and output layouts |
| [07 Dataset exploration](walkthroughs/07_dataset_exploration.ipynb) | statistics over all sessions; planning a partial download |

## Package layout

```
nerve/
├── cli.py                  # the nerve command
├── registry.py             # session registry and filters (bundled metadata, no download needed)
├── remote.py               # downloads from 4TU.ResearchData: resumed, MD5-checked, extracted
├── session_list.py         # session list files
├── config.py               # data root, 4TU links, default folders
├── metadata.py             # metadata cache of local sessions (nerve enrich)
├── quality.py              # known faults of the sessions, left out by generation
├── pretrained.py           # pretrained weights (nerve download-pretrained)
├── migrate_sessions.py, validate_sessions.py, clean_sessions.py   # update, check and tidy session folders
├── data/                   # session registry, calibration (mappings/), categories, session faults,
│                           # pretrained-weight registry
├── extraction/             # raw-data readers and conversion (access/), label extraction (label_extractor.py,
│                           # segmentation/), label mapping between sensors (mapping/), E2VID for
│                           # nerve reconstruct (reconstruction/), nerve visualize and nerve review (plot/)
├── processing/             # event histograms and representations (shist, voxel grid, VTEI, MDES)
├── radar/                  # radar backend interface, the cached backend, radar_cache.h5 builder (cache.py)
├── generation/             # nerve generate and merge: pipeline (creator.py), data sources (sources.py),
│                           # templates/, parallel generation (parallel.py, merge_datasets.py)
└── training/               # nerve train (train.py), experiment files (experiments/: base classes, templates/,
                            # recipes/), the comparison (compare.py), evaluation (eval_*.py), vendored
                            # YOLOX (yoloX/), RVT (rvt/) and ReYOLOv8 (reyolov8/)
walkthroughs/               # the notebooks
tools/compare_datasets.py   # compares two generated datasets file by file
NERVE_setup.blend           # 3D model of the sensor rig (Blender)
```

## Session quality

`nerve/data/session_quality.json` lists, per session, the stretches in which the labels (`labels`), the DAVIS346 (`davis`) or the TI radar (`ti_radar`) cannot be used, in seconds after the first RGB frame (the clock of the labels). Some of its entries:

```json
"sessions": {
  "2023-11-20_16-02-35": {"labels": [[285.892, 286.225]], "davis": [[48.9, 49.66]]},
  "2023-12-15_15-27-21": {"ti_radar": [[59.607, 63.657]]},
  "2024-01-09_14-30-52": {"davis": [[89.4, 90.11], [105.4, 106.36]]},
  ...
}
```

`nerve generate` leaves out the `labels` stretches and those of the streams a template reads; `"skip_invalid_intervals": false` in the first entry of the template keeps them. `nerve.quality` gives them for your own processing:

```python
from nerve.quality import invalid_intervals, overlaps
bad = invalid_intervals("2023-12-15_15-27-21", ["davis", "ti_radar"])   # [(59.607, 63.657)]
overlaps(bad, 60.0, 60.05)                                              # True
```

## Extending NERVE

| To add | Do this |
|---|---|
| An event representation (e.g. a spike encoding for SNNs) | write `f(x, y, t, p, bins, height, width, device)` in `nerve/processing/event_representations.py`, add a branch for it in `process_events`, and set `"event_representation"` in a template |
| A sensor or data source | subclass `DataSource` in `nerve/generation/sources.py` (`GetFramePeriod_ms`, `__next__`, `__len__`, `Close`, `StoreData`) and add a branch for its `"data"` name in `extract_from_single_session` in `nerve/generation/creator.py` |
| A radar DSP | implement and register a `RadarBackend` (see [Radar backends](#radar-backends)) |
| A model | subclass `BaseConfig` in `nerve/training/experiments/` |

If a new representation changes the number of channels, set `channels` in the experiment file accordingly.

## Citation and license

If you use the NERVE dataset or this toolkit, please cite the paper:

O. Mansour, P. Martinello, E. Milon, Y. Xu, M. Sifalakis, G. Tang and A. Yousefzadeh, "NERVE: A Neuromorphic Vision and Radar Ensemble for Multi-Sensor Fusion Research," *2026 International Joint Conference on Neural Networks (IJCNN)*, Maastricht, Netherlands, 2026, pp. 1-7, doi: [10.1109/IJCNN69854.2026.11729325](https://doi.org/10.1109/IJCNN69854.2026.11729325).

```bibtex
@inproceedings{mansour2026nerve,
  author    = {Mansour, Omar and Martinello, Pietro and Milon, Ethan and Xu, Yingfu and
               Sifalakis, Manolis and Tang, Guangzhi and Yousefzadeh, Amirreza},
  title     = {{NERVE}: A Neuromorphic Vision and Radar Ensemble for Multi-Sensor Fusion Research},
  booktitle = {2026 International Joint Conference on Neural Networks (IJCNN)},
  address   = {Maastricht, Netherlands},
  year      = {2026},
  pages     = {1--7},
  doi       = {10.1109/IJCNN69854.2026.11729325},
}
```

The data are on [4TU.ResearchData](https://data.4tu.nl/private_datasets/P__tQrgzZrxjxOrW-m8z5aanY6Ty9r8440mntZGDj20). `CITATION.cff` has the same information in machine-readable form, and every session archive carries it too: `metadata.citation` and `metadata.license` in `session_metadata.json`, and `citation` and `paper` in the `info` block of the three label files. The paper's abstract gives about 914,000 frames and 9.6 million RGB annotations; the numbers under [Dataset](#dataset) are counted on the released files. The dataset, the pretrained weights and this toolkit are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (see `LICENSE`), except for the third-party code they include, which keeps its own license: YOLOX in `nerve/training/yoloX/` (Apache-2.0, `nerve/training/yoloX/LICENSE`), RVT in `nerve/training/rvt/` (MIT, `nerve/training/rvt/LICENSE`), ReYOLOv8 with its fork of ultralytics 8.0.41 in `nerve/training/reyolov8/` (GPL-3.0, `nerve/training/reyolov8/LICENSE`) and Self-Correction Human Parsing in `nerve/extraction/segmentation/` (MIT, `nerve/extraction/segmentation/LICENSE`). The pretrained weights were trained with ultralytics (YOLOv8n; AGPL-3.0, which writes its own license field into every checkpoint it saves), ReYOLOv8 (ReYOLOv8n), YOLOX (YOLOX-Tiny) and RVT (RVT-Tiny).
