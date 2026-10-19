"""Pretrained weights: the models of the DVS-only vs DVS+Radar comparison, on 4TU.ResearchData.

The bundled registry ``nerve/data/pretrained_registry.json`` lists every model: family, camera, input, seed, the
recipe and dataset it was trained with, its test scores, and its files in the 4TU dataset (an RVT model comes with
the ``hparams.yaml`` of its training run, which ``nerve.training.eval_rvt --hparams`` reads). Files are downloaded
with the same private link as the session archives, resumed after an interruption and checked against their MD5.

    from nerve.pretrained import list_pretrained, download_pretrained
    for m in list_pretrained(camera="evk4"):
        print(m.name, m.test)
    paths = download_pretrained(["yolov8n_evk4_dvs-radar"])   # -> [Path of the checkpoint]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from nerve.config import get_pretrained_dir

MODELS = ("yolov8n", "yolox-tiny", "reyolov8n", "rvt-tiny")
CAMERAS = ("davis346", "evk4")
INPUTS = ("dvs", "dvs-radar")
_ALIASES = {
    "model": {"yolov8": "yolov8n", "yolox": "yolox-tiny", "reyolov8": "reyolov8n", "rvt": "rvt-tiny"},
    "camera": {"davis": "davis346", "prophesee": "evk4"},
    "input": {"radar": "dvs-radar", "dvs+radar": "dvs-radar"},
}


@dataclass(frozen=True)
class PretrainedModel:
    name: str          # e.g. "yolov8n_evk4_dvs-radar"
    model: str         # yolov8n, yolox-tiny, reyolov8n or rvt-tiny
    camera: str        # davis346 or evk4
    input: str         # dvs or dvs-radar
    seed: int          # the seed it was trained with
    recipe: str        # experiment file in nerve/training/experiments/recipes/
    dataset: str       # training dataset (name under $NERVE_DATASETS)
    test: dict         # test-split scores (ReYOLOv8n: "clips" and "sequences")
    files: list = field(default_factory=list)  # [{"name", "uuid", "md5", "sha256", "size_bytes"}], checkpoint first

    @property
    def size_bytes(self) -> int:
        return sum(f.get("size_bytes", 0) for f in self.files)

    @property
    def checkpoint(self) -> str:
        """File name of the checkpoint (the other files, if any, belong to it)."""
        return self.files[0]["name"]


def _registry() -> dict:
    return json.loads(files("nerve.data").joinpath("pretrained_registry.json").read_text())


def _norm(kind: str, value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().lower()
    v = _ALIASES[kind].get(v, v)
    allowed = {"model": MODELS, "camera": CAMERAS, "input": INPUTS}[kind]
    if v not in allowed:
        raise ValueError(f"unknown {kind} {value!r}; choose from {', '.join(allowed)}")
    return v


def list_pretrained(model: str | None = None, camera: str | None = None, input: str | None = None
                    ) -> list[PretrainedModel]:
    """The models of the registry, optionally only those of one model family, camera or input."""
    model, camera, input = _norm("model", model), _norm("camera", camera), _norm("input", input)
    out = []
    for name, m in _registry()["models"].items():
        if (model and m["model"] != model) or (camera and m["camera"] != camera) or (input and m["input"] != input):
            continue
        out.append(PretrainedModel(name=name, **m))
    return out


def get_pretrained(name: str) -> PretrainedModel:
    """One model by name (as `nerve download-pretrained --list` shows it)."""
    for m in list_pretrained():
        if m.name == name:
            return m
    raise KeyError(f"no pretrained model {name!r}; `nerve download-pretrained --list` shows the available ones")


def download_pretrained(names: list[str] | None = None, *, model: str | None = None, camera: str | None = None,
                        input: str | None = None, dest: str | Path | None = None, verify: bool = True) -> list[Path]:
    """Download models (by name, or all that match model / camera / input) into ``dest``
    (default: $NERVE_PRETRAINED or ~/.nerve/pretrained). Files already there with the right MD5 are kept.

    Returns the path of each model's checkpoint.
    """
    from nerve.remote import _download_file, _file_download_url, _verify_md5

    if names:
        models = [get_pretrained(n) for n in names]
        if model or camera or input:
            keep = {m.name for m in list_pretrained(model, camera, input)}
            models = [m for m in models if m.name in keep]
    else:
        models = list_pretrained(model, camera, input)
    if not models:
        raise RuntimeError("no pretrained model matches; `nerve download-pretrained --list` shows the available ones")

    root = get_pretrained_dir(dest)
    root.mkdir(parents=True, exist_ok=True)
    total = sum(m.size_bytes for m in models)
    print(f"Downloading the pretrained weights of {len(models)} model(s), {total / 1e6:.0f} MB, to {root}")
    paths = []
    for m in models:
        for f in m.files:
            path = root / f["name"]
            if path.is_file() and path.stat().st_size == f["size_bytes"] and (not verify or _verify_md5(path, f["md5"])):
                print(f"  already there: {path.name}")
                continue
            if not f.get("uuid"):
                raise RuntimeError(f"No download link for {f['name']}: the registry has no 4TU file UUID for it.")
            if path.is_file() and path.stat().st_size > f["size_bytes"]:
                path.unlink()  # not this file: download it again
            _download_file(_file_download_url(f["uuid"]), path, expected_size=f["size_bytes"])
            if verify and not _verify_md5(path, f["md5"]):
                path.unlink()
                raise RuntimeError(f"MD5 mismatch for {f['name']}. File deleted. Try again.")
        paths.append(root / m.checkpoint)
    return paths
