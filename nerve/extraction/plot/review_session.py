"""
Synchronized multi-sensor review of a session: a video in which every sensor
is shown at the same instant, to check that annotations, sensor streams and
radar line up in time and space.

Each frame shows one instant of the recording host's clock:

- DAVIS346 and EVK4: the events of a short window ending at that instant,
  with that camera's annotations;
- L515: the depth frame with the RGB-space annotations and the TI radar
  detections projected into it (``ti_radar_to_rgb.json``);
- radar: a top view of the TI detections in the RGB camera frame, with the
  annotated people at their annotated distance, and the Infineon
  Range-Doppler map (computed from its raw frames, static reflections
  removed) where the session has Infineon frames.

Radar frames are placed on the host clock by their own Unix timestamps and
the L515 depth video by ``timings.json``.  The event cameras are placed the
way the dataset pairs them with the RGB labels (label mapping and dataset
generation): from ``timings.json`` plus the codebase's empirical stream delay
(``empiric_delay_ms``), which for the DAVIS346 differs from the plain
``timings.json`` start by 500 - 2 x (DAVIS start - RGB start) ms;
``raw_timings=True`` uses the plain start instead.  Within a camera panel,
annotations are paired with that camera's data as in the dataset: an
annotation's ``time_ms`` counts from the first event (or video frame) of the
stream.
The captions show how far the nearest annotation or radar frame of each
stream is from the displayed instant.  ``offsets_ms`` shifts whole streams
(data and labels) on the host clock to try out cross-sensor timing
corrections; ``label_offsets_ms`` shifts a camera's labels against its own
data (positive: labels shown later) to check the label timing.

Usage::

    nerve review --session 2023-10-26_15-37-59 -o review.webm

    from nerve.extraction.plot.review_session import SessionReview
    review = SessionReview("~/.nerve/data/2023-10-26_15-37-59")
    image = review.frame(review.start + 5.0)   # BGR image, 5 s into the session

WebM (VP8) plays in browsers and in VS Code; ``.mp4`` writes MPEG-4 Part 2
for other players.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from nerve.extraction.mapping.geometry import empiric_delay_ms, mapPoints
from nerve.extraction.utils.cameraParams import Mapping

PANEL_W, PANEL_H, HEADER_H = 640, 360, 28
STREAMS = ("davis", "prophesee", "rgb", "ti_radar", "infineon_radar")
LABELLED = ("davis", "prophesee", "rgb")
FONT = cv2.FONT_HERSHEY_SIMPLEX
PERSON, OTHER, TEXT = (60, 220, 60), (0, 160, 255), (235, 235, 235)
MAX_RANGE_M = 8.0


class _Labels:
    """Annotation frames of a COCO file: times (ms) and boxes per frame."""

    def __init__(self, path):
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        boxes = defaultdict(list)
        for a in coco["annotations"]:
            boxes[a["image_id"]].append((names.get(a["category_id"], "?"), a.get("track_id"),
                                         a["bbox"], a.get("avg_distance")))
        images = sorted((i["time_ms"], i["id"]) for i in coco["images"] if i.get("time_ms") is not None)
        self.times = np.array([t for t, _ in images], dtype=np.float64)
        self.boxes = [boxes.get(i, []) for _, i in images]
        self.period_ms = 1000.0 / float(coco.get("info", {}).get("fps", 60.0))

    def at(self, t_ms):
        """Boxes of the annotation frame nearest to ``t_ms`` and its offset (ms), or ``([], None)``."""
        i = int(np.searchsorted(self.times, t_ms))
        near = [j for j in (i - 1, i) if 0 <= j < len(self.times)]
        if not near:
            return [], None
        j = min(near, key=lambda k: abs(self.times[k] - t_ms))
        dt = float(self.times[j] - t_ms)
        return (self.boxes[j], dt) if abs(dt) <= self.period_ms else ([], None)


class _Events:
    """Event camera recording, read by time window through its support index."""

    def __init__(self, path):
        self._file = h5py.File(path, "r")
        self._events = self._file["events"]
        self.width = int(self._events.attrs["width"])
        self.height = int(self._events.attrs["height"])
        support = self._file["support_indexes"]  # first event at or after t0 + k * timestep
        self._index, self._step = support[:], int(support.attrs["timestep_uS"])
        self._t0 = int(self._events[0]["t"])
        self.duration = float(self._events.attrs["total_time_uS"]) / 1e6

    def image(self, t_end_us, window_us, scale, min_events=1):
        """Events in (t_end - window, t_end] (us after the first event), summed by polarity per pixel:
        ON brighter, OFF darker than gray; pixels with fewer than ``min_events`` events stay gray."""
        h, w = round(self.height * scale), round(self.width * scale)
        acc = np.zeros((h, w), np.int32)
        a, b = t_end_us - window_us, t_end_us
        k0, k1 = int(a // self._step), -int(-b // self._step)
        if b > 0 and k0 < len(self._index):
            lo = int(self._index[max(k0, 0)])
            hi = int(self._index[k1]) if k1 < len(self._index) else len(self._events)
            if hi > lo:
                ev = self._events[lo:hi]
                t = ev["t"] - self._t0
                ev = ev[(t > a) & (t <= b)]
                ys = np.minimum((ev["y"] * scale).astype(np.int32), h - 1)
                xs = np.minimum((ev["x"] * scale).astype(np.int32), w - 1)
                np.add.at(acc, (ys, xs), np.where(ev["p"] > 0, 1, -1))
                if min_events > 1:
                    count = np.zeros((h, w), np.int32)
                    np.add.at(count, (ys, xs), 1)
                    acc[count < min_events] = 0
        return np.clip(128 + 48 * acc, 0, 255).astype(np.uint8)

    def close(self):
        self._file.close()


class _Video:
    """Frames of a video by index, read sequentially where possible."""

    def __init__(self, path):
        self._cap = cv2.VideoCapture(str(path))
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._pos, self._frame = -1, None

    def frame(self, k):
        if not 0 <= k < self.count:
            return None
        if k != self._pos:
            if k != self._pos + 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = self._cap.read()
            self._pos, self._frame = k, (frame if ok else None)
        return self._frame

    def close(self):
        self._cap.release()


class _Radar:
    """Radar frames from the radar backends, placed in time as nerve generate places them: frame k at the first
    frame's Unix timestamp + (seq_k - seq_0) frame periods. The sequence numbers count lost frames too; the
    stored timestamps follow the host's arrival times, which lag behind after frames were lost."""

    def __init__(self, rdir, start=None):
        from nerve.radar import open_recording
        rdir = Path(rdir)
        self.recording = open_recording(str(rdir))
        self.period = float(self.recording.get_frame_period())
        data = rdir / "captured_data" / "set000" / "data.h5"
        if data.is_file():
            with h5py.File(data, "r") as f:
                group = f["radar/dataset_1"]
                stamps = group["timestamps"][:].astype(np.float64).ravel()
                seq = group["sequencenumbers"][:].astype(np.int64).ravel() if "sequencenumbers" in group else None
            if seq is not None and len(seq) == len(stamps) > 0 and np.all(np.diff(seq) >= 1):
                self.times = stamps[0] + self.period * (seq - seq[0])
            else:
                self.times = stamps
        elif start is not None:  # cache only: evenly spaced from the stream start
            self.times = start + self.period * np.arange(self.recording.get_num_frames())
        else:
            raise FileNotFoundError(f"{data} is needed for the frame timestamps")
        self.db_range = (0.0, 1.0)
        cache = rdir / "radar_cache.h5"
        if cache.is_file():
            with h5py.File(cache, "r") as f:
                if "range_doppler" in f:
                    db = 20 * np.log10(f["range_doppler"][()] + 1e-6)
                    self.db_range = tuple(np.percentile(db, [5, 99.9]))

    def at(self, t):
        """Latest frame at or before Unix time ``t`` and its age (s), or ``(None, None)``."""
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        if i < 0 or t - self.times[i] > 1.5 * self.period:
            return None, None
        return i, float(t - self.times[i])

    def close(self):
        self.recording.close()


class _InfineonRaw:
    """Infineon frames read from their raw ADC data, placed in time by their Unix timestamps. Range-Doppler
    magnitudes are computed on demand: static reflections removed, 28 range bins of 0.75 m, 16 Doppler bins
    with zero Doppler in the middle, averaged over the two receive channels."""

    def __init__(self, rdir):
        self._file = h5py.File(Path(rdir) / "captured_data" / "set000" / "data.h5", "r")
        group = self._file["radar/dataset_1"]
        self._data, self.times = group["data"], group["timestamps"][:]
        self.period = float(np.median(np.diff(self.times))) if len(self.times) > 1 else 0.25
        picks = np.unique(np.linspace(0, len(self.times) - 1, min(len(self.times), 24)).astype(int))
        db = 20 * np.log10(np.stack([self.range_doppler(i) for i in picks]) + 1e-6)
        db = db[db > -100]  # leave out the zero-Doppler bin, emptied by the static-reflection removal
        self.db_range = tuple(np.percentile(db, [5, 99.9])) if db.size else (0.0, 1.0)

    def range_doppler(self, i):
        adc = self._data[i][:, 0].astype(np.float32)  # (chirps, RX, samples, I/Q)
        iq = adc[..., 0] + 1j * adc[..., 1]
        iq -= iq.mean(axis=0, keepdims=True)
        cube = np.fft.fft(iq * np.hanning(iq.shape[-1]), axis=-1)[..., :28]
        cube = np.fft.fftshift(np.fft.fft(cube * np.hanning(iq.shape[0])[:, None, None], axis=0), axes=0)
        return np.abs(cube).mean(axis=1).T  # (range bins, Doppler bins)

    at = _Radar.at

    def close(self):
        self._file.close()


def _mapping(name):
    return Mapping.from_dict(json.loads((files("nerve.data.mappings") / name).read_text()))


def _ms(seconds_or_ms, scale=1.0):
    return "-" if seconds_or_ms is None else f"{seconds_or_ms * scale:+.0f} ms"


def _draw_boxes(img, boxes, scale, offset=(0, 0)):
    for name, track, (x, y, w, h), dist in boxes:
        color = PERSON if name == "person" else OTHER
        p0 = (int(x * scale + offset[0]), int(y * scale + offset[1]))
        p1 = (int((x + w) * scale + offset[0]), int((y + h) * scale + offset[1]))
        cv2.rectangle(img, p0, p1, color, 2 if name == "person" else 1)
        if name == "person":
            label = f"{track}" + (f" {dist:.1f}m" if dist and dist > 0 else "")  # -1: unknown
            cv2.putText(img, label, (p0[0] + 2, p0[1] + 13), FONT, 0.4, color, 1, cv2.LINE_AA)


def _caption(img, title, note):
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, title, (4, 13), FONT, 0.42, TEXT, 1, cv2.LINE_AA)
    if note:
        (tw, _), _ = cv2.getTextSize(note, FONT, 0.42, 1)
        cv2.putText(img, note, (img.shape[1] - tw - 4, 13), FONT, 0.42, TEXT, 1, cv2.LINE_AA)


def _letterbox(img):
    panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    h, w = img.shape[:2]
    oy, ox = (PANEL_H - h) // 2, (PANEL_W - w) // 2
    panel[oy:oy + h, ox:ox + w] = img
    return panel, (ox, oy)


def _distance_colors(d):
    v = np.clip(np.asarray(d, dtype=np.float32) / MAX_RANGE_M * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(v.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


class SessionReview:
    """Render synchronized review frames of a session directory."""

    def __init__(self, session_dir, offsets_ms=None, label_offsets_ms=None, raw_timings=False):
        self.dir = Path(session_dir).expanduser()
        self.name = self.dir.name
        self.timings = json.loads((self.dir / "timings.json").read_text())
        self.raw_timings = raw_timings
        # host time of each event camera's first event: as the dataset pairs it with the RGB labels
        # (map-labels and dataset generation shift by GetDelay_ms), or the plain timings.json start
        self.event_starts = {}
        for s in ("davis", "prophesee"):
            delay_ms = ((self.timings[s] - self.timings["rgb"]) * 1000.0
                        + empiric_delay_ms(s) - empiric_delay_ms("rgb"))
            self.event_starts[s] = self.timings[s] if raw_timings else self.timings["rgb"] - delay_ms / 1000.0
        offsets_ms, label_offsets_ms = dict(offsets_ms or {}), dict(label_offsets_ms or {})
        for given, allowed in ((offsets_ms, STREAMS), (label_offsets_ms, LABELLED)):
            unknown = set(given) - set(allowed)
            if unknown:
                raise ValueError(f"unknown streams {sorted(unknown)}; choose from {allowed}")
        self.offsets = {s: offsets_ms.get(s, 0.0) / 1000.0 for s in STREAMS}
        self.label_offsets = {s: label_offsets_ms.get(s, 0.0) / 1000.0 for s in LABELLED}
        self.events = {"davis": _Events(self.dir / "davis" / "events.hdf5"),
                       "prophesee": _Events(self.dir / "prophesee" / "events.hdf5")}
        self.depth = _Video(self.dir / "L515_depth.mp4")
        self._depth_gain = None
        self.labels = {pov: _Labels(self.dir / pov / "annotations" / "annotations.json")
                       for pov in ("davis", "prophesee", "rgb")}
        self.ti = _Radar(self.dir / "ti_radar", self.timings.get("ti_radar"))
        infineon = self.dir / "infineon_radar"
        self.infineon = _InfineonRaw(infineon) if (infineon / "captured_data" / "set000" / "data.h5").is_file() \
            else None
        self.ti_to_rgb = _mapping("ti_radar_to_rgb.json")
        # from the first camera stream's start to the last stream's end
        self.start = min(self.timings["rgb"], self.timings["depth"], *self.event_starts.values())
        rgb = self.labels["rgb"].times
        self.end = max(self.event_starts["davis"] + self.events["davis"].duration,
                       self.event_starts["prophesee"] + self.events["prophesee"].duration,
                       self.timings["depth"] + self.depth.count / self.depth.fps,
                       self.timings["rgb"] + (rgb[-1] / 1000.0 if len(rgb) else 0.0))

    # -- panels -------------------------------------------------------------

    def _event_panel(self, pov, title, t, window_ms):
        events = self.events[pov]
        tau = t - self.event_starts[pov] - self.offsets[pov]  # seconds after the stream's first event
        scale = min(PANEL_W / events.width, PANEL_H / events.height)
        min_events = 2 if scale < 1 else 1  # downscaled EVK4: hide its single-event background noise
        img = events.image(tau * 1e6, window_ms * 1000.0, scale, min_events)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        boxes, dt = self.labels[pov].at((tau - self.label_offsets[pov]) * 1000.0)
        _draw_boxes(img, boxes, scale)
        panel, _ = _letterbox(img)
        shown = f"events of {window_ms:.0f} ms" + (f", pixels with >= {min_events}" if min_events > 1 else "")
        _caption(panel, f"{title}: {shown} + {title} labels", f"label {_ms(dt)}")
        return panel, dt

    def _depth_panel(self, t):
        tau = t - self.offsets["rgb"]
        frame = self.depth.frame(int(round((tau - self.timings["depth"]) * self.depth.fps)))
        width = frame.shape[1] if frame is not None else 1280
        scale = PANEL_W / width
        if frame is None:
            img = np.zeros((round(720 * scale), PANEL_W, 3), np.uint8)
        else:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
            if self._depth_gain is None:  # 8-bit decoding keeps the high byte of the depth: stretch it
                self._depth_gain = 220.0 / max(float(np.percentile(gray, 99)), 1.0)
            gray = cv2.medianBlur(cv2.convertScaleAbs(gray, alpha=self._depth_gain), 5)  # drop invalid-depth speckle
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        boxes, dt = self.labels["rgb"].at((tau - self.timings["rgb"] - self.label_offsets["rgb"]) * 1000.0)
        _draw_boxes(img, boxes, scale)
        points, age = self._ti_points(t)
        if len(points):
            pixels, dist = mapPoints(points[:, :3].astype(np.float32), self.ti_to_rgb)
            for (u, v), c in zip(pixels * scale, _distance_colors(dist)):
                if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                    cv2.circle(img, (int(u), int(v)), 4, (0, 0, 0), -1)
                    cv2.circle(img, (int(u), int(v)), 3, tuple(int(x) for x in c), -1)
        panel, _ = _letterbox(img)
        _caption(panel, "L515 depth + RGB labels + TI radar", f"label {_ms(dt)}  TI {_ms(age, 1000)}")
        return panel, boxes, dt, points, age

    def _ti_points(self, t):
        i, age = self.ti.at(t - self.offsets["ti_radar"])
        if i is None:
            return np.empty((0, 6), np.float32), None
        return self.ti.recording.get_point_cloud(i), age

    def _radar_panel(self, t, rgb_boxes, points):
        panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
        top_w = PANEL_H  # square top view on the left
        s = (PANEL_H - 30) / MAX_RANGE_M
        ox, oz = top_w // 2, PANEL_H - 8
        for r in range(2, int(MAX_RANGE_M) + 1, 2):
            cv2.circle(panel, (ox, oz), int(r * s), (70, 70, 70), 1)
            cv2.putText(panel, f"{r} m", (ox + 3, oz - int(r * s) + 12), FONT, 0.35, (130, 130, 130), 1)
        k = self.ti_to_rgb.dst.intrinsics.matrix
        for name, track, (x, y, w, h), dist in rgb_boxes:  # annotated people at their distance
            if name == "person" and dist and dist > 0:
                X = (x + w / 2 - k[0, 2]) * dist / k[0, 0]
                p = (int(ox + X * s), int(oz - dist * s))
                cv2.circle(panel, p, 9, PERSON, 2)
                cv2.putText(panel, str(track), (p[0] + 10, p[1] + 4), FONT, 0.4, PERSON, 1, cv2.LINE_AA)
        if len(points):  # radar points in the RGB camera frame
            rot = self.ti_to_rgb.extrinsics.rot_matrix
            cam = points[:, :3] @ rot.T + self.ti_to_rgb.extrinsics.trans_vector
            for (X, _, Z), c in zip(cam, _distance_colors(np.linalg.norm(cam, axis=1))):
                cv2.circle(panel, (int(ox + X * s), int(oz - Z * s)), 3, tuple(int(v) for v in c), -1)
        cv2.line(panel, (top_w, 0), (top_w, PANEL_H), (90, 90, 90), 1)
        note = self._infineon_view(panel[:, top_w + 1:], t)
        _caption(panel, "TI top view (RGB camera frame) | Infineon Range-Doppler", note)
        return panel

    def _infineon_view(self, area, t):
        h, w = area.shape[:2]
        if self.infineon is None:
            cv2.putText(area, "no Infineon frames", (10, h // 2), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.putText(area, "in this session", (10, h // 2 + 18), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            return "TI top view"
        i, age = self.infineon.at(t - self.offsets["infineon_radar"])
        if i is None:
            cv2.putText(area, "no Infineon frame", (10, h // 2), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            return "Infineon -"
        db = 20 * np.log10(self.infineon.range_doppler(i) + 1e-6)
        lo, hi = self.infineon.db_range
        rd = np.clip((db - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)[::-1]  # near range at the bottom
        img = cv2.applyColorMap(cv2.resize(rd, (w - 20, h - 40), interpolation=cv2.INTER_NEAREST),
                                cv2.COLORMAP_INFERNO)
        area[25:25 + img.shape[0], 10:10 + img.shape[1]] = img
        cv2.putText(area, "range up, Doppler across", (10, h - 4), FONT, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
        return f"Infineon {_ms(age, 1000)}"

    # -- frames and video ---------------------------------------------------

    def frame(self, t, window_ms=33.0):
        """BGR review image at Unix time ``t``."""
        davis, davis_dt = self._event_panel("davis", "DAVIS346", t, window_ms)
        evk4, evk4_dt = self._event_panel("prophesee", "EVK4", t, window_ms)
        depth, rgb_boxes, rgb_dt, points, ti_age = self._depth_panel(t)
        radar = self._radar_panel(t, rgb_boxes, points)
        header = np.zeros((HEADER_H, 2 * PANEL_W, 3), np.uint8)
        shifts = ", ".join([f"{s} {v * 1000:+.0f} ms" for s, v in self.offsets.items() if v]
                           + [f"{s} labels {v * 1000:+.0f} ms" for s, v in self.label_offsets.items() if v])
        text = (f"{self.name}   {datetime.fromtimestamp(t).strftime('%H:%M:%S.%f')[:-3]}   "
                f"t = {t - self.start:7.2f} s" + ("   raw timings.json" if self.raw_timings else "")
                + (f"   offsets: {shifts}" if shifts else ""))
        cv2.putText(header, text, (8, 19), FONT, 0.5, TEXT, 1, cv2.LINE_AA)
        return np.vstack([header, np.hstack([davis, evk4]), np.hstack([depth, radar])])

    def write(self, path, start_s=0.0, duration_s=None, fps=30.0, window_ms=None, progress=True):
        """Write review frames from ``start_s`` (s after the first camera stream starts) as a video."""
        t0 = self.start + start_s
        t1 = self.end if duration_s is None else min(self.end, t0 + duration_s)
        times = np.arange(t0, t1, 1.0 / fps)
        path = Path(path)
        fourcc = "VP80" if path.suffix.lower() == ".webm" else "mp4v"
        size = (2 * PANEL_W, 2 * PANEL_H + HEADER_H)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {path} with codec {fourcc}")
        try:
            for t in tqdm(times, desc=self.name, disable=not progress):
                writer.write(self.frame(t, window_ms or 1000.0 / fps))
        finally:
            writer.release()
        return path, len(times)

    def player(self, fps=30.0, interval_ms=100, window_ms=None):
        """Interactive player for Jupyter (ipywidgets): play, pause, step and scrub through the
        session on a ``fps`` frame grid; sliders shift whole streams on the host clock (first row)
        or a camera's labels against its own data (second row).
        Playback shows one frame every ``interval_ms``, slower than real time."""
        import ipywidgets as widgets

        n = max(int((self.end - self.start) * fps), 1)
        play = widgets.Play(min=0, max=n - 1, interval=interval_ms)
        position = widgets.IntSlider(min=0, max=n - 1, description="frame", layout=widgets.Layout(width="75%"))
        widgets.jslink((play, "value"), (position, "value"))

        def slider(value, label):
            return widgets.IntSlider(value=round(value * 1000), min=-1000, max=1000, step=10, description=label,
                                     continuous_update=False, style={"description_width": "initial"})

        streams = {s: slider(self.offsets[s], f"{s} ms") for s in STREAMS}
        labels = {s: slider(self.label_offsets[s], f"{s} labels ms") for s in LABELLED}
        image = widgets.Image(format="jpeg")

        def show(_=None):
            self.offsets.update({s: w.value / 1000.0 for s, w in streams.items()})
            self.label_offsets.update({s: w.value / 1000.0 for s, w in labels.items()})
            frame = self.frame(self.start + position.value / fps, window_ms or 1000.0 / fps)
            image.value = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

        for w in (position, *streams.values(), *labels.values()):
            w.observe(show, names="value")
        show()
        return widgets.VBox([widgets.HBox([play, position]), image,
                             widgets.HBox(list(streams.values())), widgets.HBox(list(labels.values()))])

    def close(self):
        for events in self.events.values():
            events.close()
        self.depth.close()
        self.ti.close()
        if self.infineon is not None:
            self.infineon.close()
