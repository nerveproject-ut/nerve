"""Small helpers shared by the walkthrough notebooks.

Everything here is plotting or file-access glue; the processing itself is
done by the ``nerve`` package.
"""

import contextlib
import io
import json
from pathlib import Path

import cv2
import h5py
import matplotlib.patches as patches
import numpy as np

from nerve import config, remote
from nerve.registry import all_sessions


def example_session():
    """Download (or reuse) the smallest session and return its directory."""
    smallest = min(all_sessions(), key=lambda s: s.size_bytes)
    if (Path(config.get_data_root()) / smallest.name).is_dir():
        with contextlib.redirect_stdout(io.StringIO()):  # skip the "already exists" path message
            session_dir = Path(remote.download_session(smallest.name))
    else:
        session_dir = Path(remote.download_session(smallest.name))
    print(f"Example session: {smallest.name} "
          f"({smallest.size_bytes / 1e9:.2f} GB archive, split={smallest.split})")
    return session_dir


def evk4_events_path(session_dir):
    """EVK4 events file: prophesee/events.hdf5, or evk4_events.hdf5 at the session root."""
    path = session_dir / "prophesee" / "events.hdf5"
    return path if path.is_file() else session_dir / "evk4_events.hdf5"


def load_coco(session_dir, pov):
    """Load ``<pov>/annotations/annotations.json`` of a session."""
    path = session_dir / pov / "annotations" / "annotations.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_video_frame(video_path, time_ms):
    """BGR frame of ``video_path`` closest to ``time_ms``, or ``None``."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(time_ms * cap.get(cv2.CAP_PROP_FPS) / 1000.0)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def depth_background(session_dir, image_entry):
    """Grayscale L515 depth frame matching a COCO image entry (RGB frames are not distributed)."""
    frame = read_video_frame(session_dir / "L515_depth.mp4", image_entry["time_ms"])
    if frame is None:
        return np.zeros((image_entry["height"], image_entry["width"]), dtype=np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def event_frame(events_path, t_start_us, t_end_us):
    """Accumulate events in ``[t_start_us, t_end_us)`` into a gray/white/black image.

    Returns ``(frame, n_events)``; white = positive, black = negative polarity.
    """
    with h5py.File(events_path, "r") as f:
        ev = f["events"]
        width, height = int(ev.attrs["width"]), int(ev.attrs["height"])
        t = ev["t"][:]
        lo, hi = np.searchsorted(t, [t_start_us, t_end_us])
        chunk = ev[lo:hi]
    frame = np.full((height, width, 3), 128, dtype=np.uint8)
    pos = chunk["p"] > 0
    frame[chunk["y"][pos], chunk["x"][pos]] = 255
    frame[chunk["y"][~pos], chunk["x"][~pos]] = 0
    return frame, len(chunk)


def person_skeleton(coco):
    """Zero-based keypoint edges of the COCO ``person`` category."""
    person = next(c for c in coco["categories"] if c["name"] == "person")
    return np.array(person["skeleton"]) - 1


def draw_annotation(ax, ann, skeleton=None, color="lime", label=None, kp_thresh=0.5, linewidth=2):
    """Draw a COCO bounding box, optional label and pose skeleton on ``ax``."""
    x, y, w, h = ann["bbox"]
    ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=linewidth))
    if label:
        ax.text(x, y - 3, label, color="white", fontsize=7, weight="bold",
                bbox=dict(facecolor=color, alpha=0.7, pad=1))
    if skeleton is not None and ann.get("keypoints"):
        kps = np.array(ann["keypoints"], dtype=float).reshape(-1, 3)
        for i, j in skeleton:
            if kps[i, 2] > kp_thresh and kps[j, 2] > kp_thresh:
                ax.plot(kps[[i, j], 0], kps[[i, j], 1], "-", color="cyan", linewidth=2)
        vis = kps[:, 2] > kp_thresh
        ax.scatter(kps[vis, 0], kps[vis, 1], c="yellow", s=20, edgecolors="k",
                   linewidths=0.5, zorder=5)
