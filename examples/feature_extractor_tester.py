"""See what frozen pretrained vision encoders (PVRs) make of the robot's camera, live.

    python examples/feature_extractor_tester.py                    # real robot, DINOv2 ViT-S/14
    python examples/feature_extractor_tester.py --fake             # simulated robot, no hardware
    python examples/feature_extractor_tester.py --model mobilenet_v3_small

Needs torch and torchvision (``pip install -e ".[pvr]"``) and tkinter. The DINOv2 models
come through torch.hub: the first run downloads code and weights (internet needed once,
then cached in ~/.cache/torch/hub), so connect to the internet before the robot's WiFi.

The robot isn't driven. The env connects, stops the robot (``reset``) and the window only
reads the camera; if the Arduino doesn't answer but the camera does, it carries on with
the camera only. Close manual_control.py first: only one program can hold the robot's
control link. Push the robot around by hand to see how the features react.

Every encoder is frozen (eval mode, no gradients) and turns a frame into a spatial feature
map (patch tokens for the ViTs, the last conv map for the CNNs) plus one embedding vector
(the CLS token, or the average-pooled map), which is what a policy would get. The window:

* Camera: the frame the encoder got.
* PCA: the first 3 principal components of the feature map, as RGB. The basis is fitted
  once and then kept, so a color means the same feature direction in every frame and
  things keep their color while the view changes. "Refit PCA" (P) fits it on the current
  frame again; "Refit every frame" shows each frame's own main components instead.
* Similarity: click a spot on any image to take that patch's feature as the query, or drag
  a box over an object to take all the patches it covers. Shift+click toggles a patch and
  Shift+drag adds a box, also in later frames, so one query can gather an object's patches
  from several views and distances. The query is the mean of the selected patches' (unit)
  features; the panel shows the cosine similarity of every patch to it, over the camera
  frame. The query stays fixed, so it shows where that thing is in the next frames. Before
  a click, or after a right click, the panel shows the feature norm per patch.
* Embedding: the embedding vector as a grid of cells, z-scored per frame (blue below the
  mean, red above).
* Plot: the cosine similarity of the embedding to the previous frame's (how stable the
  representation is from frame to frame) and to a reference frame (how far the view has
  drifted from it). The first frame is the reference until you press "Set reference" (R).
  With a query, a third line is its best match in each frame: the highest patch
  similarity to the query, i.e. how recognizable the object stays as you move the robot.

Keys: R set reference, P refit PCA, C clear query, Space pause, Esc quits.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import math
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from tkinter import ttk

import numpy as np
from PIL import Image

from robotgym import RoboGym, RobotConnectionError
from robotgym.fake_robot import FakeRobotServer

logger = logging.getLogger("feature_extractor_tester")

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_NEAREST = getattr(Image, "Resampling", Image).NEAREST

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# name -> (source, stride of the feature map in input pixels, description)
MODELS = {
    "dinov2_vits14": ("dinov2", 14, "DINOv2 ViT-S/14: CLS token + patch tokens"),
    "dinov2_vits14_reg": ("dinov2", 14, "DINOv2 ViT-S/14 with registers (cleaner patch maps)"),
    "dinov2_vitb14": ("dinov2", 14, "DINOv2 ViT-B/14: CLS token + patch tokens"),
    "mobilenet_v3_small": ("torchvision", 32, "MobileNetV3-Small (ImageNet): last conv map + avg pool"),
    "mobilenet_v3_large": ("torchvision", 32, "MobileNetV3-Large (ImageNet): last conv map + avg pool"),
    "resnet18": ("torchvision", 32, "ResNet-18 (ImageNet): layer4 + avg pool"),
}

PLOT_SAMPLES = 300  # embedding similarity history shown in the plot
QUERY_COLOR = "#2ca02c"  # the query's best-match line in the plot
TIMING_SAMPLES = 100  # frames the processing-time average and p95 are taken over

# Colormaps as anchor colors, interpolated linearly.
_HEAT = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float32)
_DIVERGING = np.array([[59, 76, 192], [221, 221, 221], [180, 4, 38]], np.float32)


def colorize(x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Values in 0..1 -> uint8 RGB through a colormap given by evenly spaced anchor colors."""
    x = np.nan_to_num(np.clip(x, 0.0, 1.0), nan=0.5)
    pos = np.linspace(0.0, 1.0, len(anchors))
    rgb = np.stack([np.interp(x, pos, anchors[:, c]) for c in range(3)], axis=-1)
    return rgb.astype(np.uint8)


def resize(rgb: np.ndarray, size: tuple[int, int], smooth: bool = True) -> np.ndarray:
    """uint8 RGB -> (width, height) ``size``."""
    if (rgb.shape[1], rgb.shape[0]) == size:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize(size, _BILINEAR if smooth else _NEAREST))


def to_photo(master: tk.Misc, rgb: np.ndarray) -> tk.PhotoImage:
    """uint8 RGB array -> Tk image, through an in-memory PPM (no PIL.ImageTk needed)."""
    height, width = rgb.shape[:2]
    data = b"P6 %d %d 255 " % (width, height) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return tk.PhotoImage(master=master, width=width, height=height, data=data, format="PPM")


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ------------------------------------------------------------------ encoders


@dataclass
class Timing:
    """Milliseconds spent on one frame, per stage."""
    preprocess: float  # resize, to the device, normalize
    model: float  # the encoder's forward pass
    to_cpu: float  # embedding and feature map back to numpy

    @property
    def total(self) -> float:
        return self.preprocess + self.model + self.to_cpu


class Extractor:
    """A frozen encoder: uint8 RGB frame -> (embedding (D,), feature map (h, w, C))."""

    def __init__(self, name: str, device: str, input_height: int):
        import torch

        source, self.stride, self.description = MODELS[name]
        self.name = name
        self.device = device
        # A multiple of the stride, and at least 3 cells high so PCA has 3 components.
        self.input_height = max(3, round(input_height / self.stride)) * self.stride
        self._dino = source == "dinov2"
        if self._dino:
            body = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
        else:
            import torchvision.models as tvm

            net = tvm.get_model(name, weights="DEFAULT")
            # Everything up to (not including) the pooling and the classifier.
            body = net.features if name.startswith("mobilenet") else torch.nn.Sequential(*list(net.children())[:-2])
        self._body = body.eval().requires_grad_(False).to(device)
        self.params = sum(p.numel() for p in self._body.parameters())
        self._torch = torch
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        self.timing = Timing(0.0, 0.0, 0.0)

    def input_size(self, frame_shape: tuple[int, ...]) -> tuple[int, int]:
        """(height, width) the frame is resized to: keeps its aspect, multiples of the stride."""
        h, w = frame_shape[:2]
        width = max(3, round(self.input_height * w / h / self.stride)) * self.stride
        return self.input_height, width

    def _sync(self) -> None:
        """Waits for the device's queued work, so a stage's time is its own (CUDA/MPS run async)."""
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize(self.device)
        elif self.device.startswith("mps"):
            self._torch.mps.synchronize()

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encodes a frame; the time of each stage, in ms, is left in self.timing."""
        torch = self._torch
        t0 = time.perf_counter()
        height, width = self.input_size(rgb.shape)
        img = np.array(resize(rgb, (width, height)))  # writable copy for torch.from_numpy
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = (x - self._mean) / self._std
        self._sync()
        t1 = time.perf_counter()
        emb, fmap = self._forward(x, height, width)
        self._sync()
        t2 = time.perf_counter()
        out = emb.float().cpu().numpy(), fmap.float().contiguous().cpu().numpy()
        t3 = time.perf_counter()
        self.timing = Timing(preprocess=(t1 - t0) * 1e3, model=(t2 - t1) * 1e3, to_cpu=(t3 - t2) * 1e3)
        return out

    def _forward(self, x, height: int, width: int):
        torch = self._torch
        with torch.inference_mode():
            if self._dino:
                out = self._body.forward_features(x)
                emb = out["x_norm_clstoken"][0]
                fmap = out["x_norm_patchtokens"][0].reshape(height // self.stride, width // self.stride, -1)
            else:
                f = self._body(x)[0]  # (C, h, w)
                emb = f.mean(dim=(1, 2))
                fmap = f.permute(1, 2, 0)
            return emb, fmap


# ------------------------------------------------------------------ analysis


@dataclass
class Pca:
    mean: np.ndarray  # (C,)
    components: np.ndarray  # (3, C)
    lo: np.ndarray  # (3,) projections mapped to 0 ...
    hi: np.ndarray  # (3,) ... and 1
    explained: np.ndarray  # (3,) variance ratio of each component

    @classmethod
    def fit(cls, features: np.ndarray) -> Pca:
        mean = features.mean(axis=0)
        x = features - mean
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        components = vt[:3]
        proj = x @ components.T
        lo, hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)
        return cls(mean, components, lo, np.maximum(hi, lo + 1e-6), s[:3] ** 2 / max(float((s**2).sum()), 1e-12))

    def rgb(self, features: np.ndarray) -> np.ndarray:
        proj = (features - self.mean) @ self.components.T
        return (np.clip((proj - self.lo) / (self.hi - self.lo), 0.0, 1.0) * 255).astype(np.uint8)


@dataclass
class Result:
    frame: np.ndarray  # the camera frame the encoder got, uint8 RGB
    pca: np.ndarray  # (h, w, 3) uint8
    heat: np.ndarray  # (h, w) in 0..1
    heat_title: str
    query_cells: tuple[tuple[int, int], ...]  # (row, col) of the selected patches
    query_best: float | None  # highest patch similarity to the query in this frame
    embedding: np.ndarray  # (D,)
    sim_prev: float | None  # cosine similarity of the embedding to the previous frame's
    sim_ref: float  # ... and to the reference frame's
    channels: int  # C of the feature map
    input_size: tuple[int, int]
    timing: Timing
    pca_explained: np.ndarray
    epoch: int  # increments with every model (re)load
    stamp: float


class FeatureWorker:
    """Runs the encoder on every new camera frame in a background thread.

    The UI thread only calls the request methods and reads ``result``, ``status``, ``error``.
    """

    def __init__(self, env: RoboGym, model: str, device: str, input_height: int):
        self.env = env
        self.device = device
        self.input_height = input_height
        self.extractor: Extractor | None = None
        self.result: Result | None = None
        self.status = f"loading {model} ..."
        self.error: str | None = None
        self.epoch = 0
        self.paused = False
        self.refit_every = False
        self._lock = threading.Lock()
        self._want_model: str | None = model
        self._refit = False
        self._set_ref = False
        self._query_reqs: list[tuple[str, float, float, float, float] | str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pvr-worker", daemon=True)
        self._reset_state()

    # Requests from the UI thread.
    def select_model(self, name: str) -> None:
        with self._lock:
            self._want_model = name

    def select_patches(self, mode: str, u0: float, v0: float, u1: float, v1: float) -> None:
        """Selects the patches under the box (u0, v0)-(u1, v1), in 0..1 of the image.

        mode "set" replaces the selection, "add" adds to it, "toggle" adds the patches not
        selected yet and removes the others (for a single click).
        """
        with self._lock:
            self._query_reqs.append((mode, u0, v0, u1, v1))

    def clear_query(self) -> None:
        with self._lock:
            self._query_reqs.append("clear")

    def refit_pca(self) -> None:
        with self._lock:
            self._refit = True

    def set_reference(self) -> None:
        with self._lock:
            self._set_ref = True

    @property
    def loading(self) -> bool:
        with self._lock:
            want = self._want_model
        return want is not None and (self.extractor is None or self.extractor.name != want)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    # Worker thread.
    def _reset_state(self) -> None:
        self._pca: Pca | None = None
        # Selected patch -> its unit feature, from the frame it was selected in.
        self._query: dict[tuple[int, int], np.ndarray] = {}
        self._prev: np.ndarray | None = None
        self._sim_prev: float | None = None
        self._encoded: tuple[np.ndarray, np.ndarray, np.ndarray, Timing] | None = None
        self._ref: np.ndarray | None = None

    def _run(self) -> None:
        last_frame: np.ndarray | None = None
        while not self._stop.is_set():
            with self._lock:
                want = self._want_model
            if want is None:  # the first model failed to load
                self._stop.wait(0.1)
                continue
            if self.extractor is None or self.extractor.name != want:
                self._load(want)
                last_frame = None
                continue
            frame = None if self.paused else self.env.render()
            new = frame is not None and (last_frame is None or not np.array_equal(frame, last_frame))
            if not new and not (self._encoded is not None and self._has_request()):
                self._stop.wait(0.05 if self.paused else 0.005)
                continue
            try:
                if new:
                    last_frame = frame
                    emb, fmap = self.extractor(frame)
                    self._encoded = (frame, emb, fmap, self.extractor.timing)
                # A click, refit or new reference with no new frame (paused, or a still
                # view): redo the analysis on the last frame's features.
                self.result = self._analyse(*self._encoded, new_frame=new)
                self.error = None
            except Exception as exc:  # noqa: BLE001 - show it and keep going
                logger.exception("feature extraction failed")
                self.error = f"{type(exc).__name__}: {exc}"
                self._stop.wait(1.0)

    def _load(self, name: str) -> None:
        self.status = f"loading {name} on {self.device} ..."
        self.result = None
        t0 = time.monotonic()
        try:
            extractor = Extractor(name, self.device, self.input_height)
        except Exception as exc:  # noqa: BLE001 - e.g. no internet for torch.hub
            logger.exception("could not load %s", name)
            self.error = f"could not load {name}: {type(exc).__name__}: {exc}"
            with self._lock:
                if self._want_model == name:  # go back to the model we had
                    self._want_model = self.extractor.name if self.extractor is not None else None
            return
        logger.info("loaded %s: %.1f M params, frozen, on %s (%.1f s)", name, extractor.params / 1e6,
                    self.device, time.monotonic() - t0)
        self.extractor = extractor
        self.error = None
        self.epoch += 1
        self._reset_state()
        self.status = ""

    def _has_request(self) -> bool:
        with self._lock:
            return self._refit or self._set_ref or bool(self._query_reqs)

    def _analyse(self, frame: np.ndarray, emb: np.ndarray, fmap: np.ndarray, timing: Timing,
                 new_frame: bool) -> Result:
        h, w, c = fmap.shape
        feats = fmap.reshape(-1, c).astype(np.float32)

        with self._lock:
            refit, self._refit = self._refit, False
            set_ref, self._set_ref = self._set_ref, False
            query_reqs, self._query_reqs = self._query_reqs, []

        if refit or self.refit_every or self._pca is None:
            self._pca = Pca.fit(feats)
        pca = self._pca.rgb(feats).reshape(h, w, 3)

        norms = np.linalg.norm(feats, axis=1)
        unit = feats / np.maximum(norms, 1e-8)[:, None]
        for req in query_reqs:
            self._apply_query_request(req, unit, h, w)
        query_best = None
        if self._query:
            proto = np.mean(list(self._query.values()), axis=0)
            proto /= max(float(np.linalg.norm(proto)), 1e-8)
            heat = (unit @ proto).reshape(h, w)
            query_best = float(heat.max())
            n = len(self._query)
            heat_title = (f"Similarity to the query, {n} patch{'es' if n > 1 else ''} "
                          f"(best {query_best:+.2f}, min {heat.min():+.2f})")
            heat = np.clip(heat, 0.0, 1.0)
        else:
            n = norms.reshape(h, w)
            heat = (n - n.min()) / max(float(n.max() - n.min()), 1e-8)
            heat_title = f"Feature norm, {n.min():.1f}..{n.max():.1f} (click to query)"

        e = emb / max(float(np.linalg.norm(emb)), 1e-8)
        if new_frame:
            self._sim_prev = float(e @ self._prev) if self._prev is not None else None
            self._prev = e
        sim_prev = self._sim_prev
        if set_ref or self._ref is None:
            self._ref = e
        return Result(frame=frame, pca=pca, heat=heat, heat_title=heat_title,
                      query_cells=tuple(self._query), query_best=query_best,
                      embedding=emb, channels=c, sim_prev=sim_prev, sim_ref=float(e @ self._ref),
                      input_size=self.extractor.input_size(frame.shape), timing=timing,
                      pca_explained=self._pca.explained, epoch=self.epoch, stamp=time.monotonic())


    def _apply_query_request(self, req: tuple[str, float, float, float, float] | str, unit: np.ndarray,
                             h: int, w: int) -> None:
        if req == "clear":
            self._query.clear()
            return
        mode, u0, v0, u1, v1 = req
        def cell(t: float, n: int) -> int:
            return min(max(int(t * n), 0), n - 1)
        rows = range(cell(min(v0, v1), h), cell(max(v0, v1), h) + 1)
        cols = range(cell(min(u0, u1), w), cell(max(u0, u1), w) + 1)
        cells = [(iy, ix) for iy in rows for ix in cols]
        if mode == "set":
            self._query.clear()
        if mode == "toggle" and all(c in self._query for c in cells):
            for c in cells:
                del self._query[c]
            return
        for iy, ix in cells:
            self._query[(iy, ix)] = unit[iy * w + ix].copy()


# ------------------------------------------------------------------------ UI


class TesterApp:
    def __init__(self, root: tk.Tk, env: RoboGym, worker: FeatureWorker, robot_status: str, scale: float):
        self.root = root
        self.env = env
        self.worker = worker
        self.robot_status = robot_status
        h, w = env.render().shape[:2]
        self.pw, self.ph = int(round(w * scale)), int(round(h * scale))  # panel size
        self._shown: Result | None = None
        self._epoch = -1
        self._fps = 0.0
        self._last_frame_stamp = 0.0
        self._history: deque[tuple[float | None, float, float | None]] = deque(maxlen=PLOT_SAMPLES)
        self._timings: deque[Timing] = deque(maxlen=TIMING_SAMPLES)
        self._photos: dict[str, tk.PhotoImage] = {}
        self._drag: tuple[float, float, bool] | None = None  # press x, y and whether Shift was held
        self._closed = False

        root.title("RoboGym - frozen feature extractors")
        root.protocol("WM_DELETE_WINDOW", self.quit)
        outer = ttk.Frame(root, padding=8)
        outer.grid(sticky="nsew")
        bold = ("TkDefaultFont", 10, "bold")

        bar = ttk.Frame(outer)
        bar.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(bar, text="Model").pack(side="left")
        self.model_var = tk.StringVar(value=worker._want_model or "")
        box = ttk.Combobox(bar, textvariable=self.model_var, values=list(MODELS), state="readonly", width=20)
        box.pack(side="left", padx=(4, 12))
        box.bind("<<ComboboxSelected>>", lambda _e: (worker.select_model(self.model_var.get()), root.focus_set()))
        for wheel in ("<MouseWheel>", "<Button-4>", "<Button-5>"):  # don't switch models by scrolling
            box.bind(wheel, lambda _e: "break")
        ttk.Button(bar, text="Refit PCA (P)", command=worker.refit_pca).pack(side="left")
        self.refit_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Refit every frame", variable=self.refit_var,
                        command=lambda: setattr(worker, "refit_every", self.refit_var.get())).pack(side="left", padx=(4, 12))
        ttk.Button(bar, text="Set reference (R)", command=worker.set_reference).pack(side="left")
        ttk.Button(bar, text="Clear query (C)", command=worker.clear_query).pack(side="left", padx=4)
        self.pause_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Pause (Space)", variable=self.pause_var,
                        command=lambda: setattr(worker, "paused", self.pause_var.get())).pack(side="left", padx=8)

        self.canvases: dict[str, tk.Canvas] = {}
        self.titles: dict[str, tk.StringVar] = {}
        for col, (key, title) in enumerate((("camera", "Camera"), ("pca", "PCA of the feature map"),
                                            ("heat", "Similarity"))):
            self.titles[key] = tk.StringVar(value=title)
            ttk.Label(outer, textvariable=self.titles[key], font=bold).grid(row=1, column=col, sticky="w")
            cv = tk.Canvas(outer, width=self.pw, height=self.ph, bg="black", highlightthickness=0, cursor="crosshair")
            cv.grid(row=2, column=col, padx=(0, 6), pady=(2, 8))
            cv.create_image(0, 0, anchor="nw", tags="img")
            cv.create_text(self.pw // 2, self.ph // 2, fill="#bbbbbb", tags="msg", width=self.pw - 20)
            cv.bind("<ButtonPress-1>", lambda e, c=cv: self._drag_start(c, e))
            cv.bind("<B1-Motion>", lambda e, c=cv: self._drag_move(c, e))
            cv.bind("<ButtonRelease-1>", lambda e, c=cv: self._drag_end(c, e))
            cv.bind("<Button-3>", lambda _e: worker.clear_query())
            self.canvases[key] = cv

        self.emb_h = max(self.ph // 3, 40)
        self.titles["emb"] = tk.StringVar(value="Embedding")
        ttk.Label(outer, textvariable=self.titles["emb"], font=bold).grid(row=3, column=0, sticky="w")
        self.emb_canvas = tk.Canvas(outer, width=self.pw, height=self.emb_h, bg="black", highlightthickness=0)
        self.emb_canvas.grid(row=4, column=0, sticky="nw", padx=(0, 6))
        self.emb_canvas.create_image(0, 0, anchor="nw", tags="img")

        ttk.Label(outer, text="Embedding cosine similarity", font=bold).grid(row=3, column=1, columnspan=2, sticky="w")
        self.plot_w, self.plot_h = 2 * self.pw + 6, 150
        self.plot = tk.Canvas(outer, width=self.plot_w, height=self.plot_h, bg="white", highlightthickness=0)
        self.plot.grid(row=4, column=1, columnspan=2, sticky="nw")

        self.timing_var = tk.StringVar(value="Processing time: -")
        ttk.Label(outer, textvariable=self.timing_var, font=bold, justify="left").grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.status_var = tk.StringVar()
        ttk.Label(outer, textvariable=self.status_var, justify="left").grid(row=6, column=0, columnspan=3,
                                                                           sticky="w", pady=(4, 0))
        ttk.Label(outer, text="Click / drag a box: query those patches.  Shift: add more.  Right click / C: clear.  "
                              "R: set reference.  P: refit PCA.  Space: pause.  Esc: quit.", foreground="#666666").grid(
            row=7, column=0, columnspan=3, sticky="w")

        root.bind("<Key-r>", lambda _e: worker.set_reference())
        root.bind("<Key-p>", lambda _e: worker.refit_pca())
        root.bind("<Key-c>", lambda _e: worker.clear_query())
        root.bind("<space>", lambda _e: self._toggle_pause())
        root.bind("<Escape>", lambda _e: self.quit())

    def run(self) -> None:
        self._tick()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.quit()

    def quit(self) -> None:
        if not self._closed:
            self._closed = True
            self.root.destroy()

    def _toggle_pause(self) -> None:
        self.pause_var.set(not self.pause_var.get())
        self.worker.paused = self.pause_var.get()

    def _show(self, key: str, rgb: np.ndarray, message: str = "") -> None:
        canvas = self.emb_canvas if key == "emb" else self.canvases[key]
        self._photos[key] = to_photo(self.root, rgb)
        canvas.itemconfigure("img", image=self._photos[key])
        if key != "emb":
            canvas.itemconfigure("msg", text=message)
            canvas.tag_raise("msg")

    def _tick(self) -> None:
        if self._closed:
            return
        worker, r = self.worker, self.worker.result
        if r is None or worker.loading:
            frame = self.env.render()
            if frame is not None:
                self._show("camera", resize(frame, (self.pw, self.ph)))
            blank = np.zeros((self.ph, self.pw, 3), np.uint8)
            msg = worker.error or worker.status or "waiting for a frame ..."
            self._show("pca", blank, msg)
            self._show("heat", blank, msg)
        elif r is not self._shown:
            self._draw_result(r)
        if worker.error and not worker.loading and worker.extractor is not None:
            self.model_var.set(worker.extractor.name)  # a model switch failed: show the one in use
        self._update_status()
        self.root.after(30, self._tick)

    def _draw_result(self, r: Result) -> None:
        # A re-analysis (click, refit, ...) of the same frame shares its embedding array.
        new_frame = self._shown is None or r.embedding is not self._shown.embedding
        if r.epoch != self._epoch:
            self._epoch = r.epoch
            self._history.clear()
            self._timings.clear()
            self._fps = 0.0
            self._last_frame_stamp = r.stamp
        elif new_frame:
            fps = 1.0 / max(r.stamp - self._last_frame_stamp, 1e-6)
            self._fps = fps if self._fps == 0.0 else 0.9 * self._fps + 0.1 * fps
            self._last_frame_stamp = r.stamp
        self._shown = r
        size = (self.pw, self.ph)
        frame = resize(r.frame, size)
        self._show("camera", frame)
        self._show("pca", resize(r.pca, size))
        heat = resize(colorize(r.heat, _HEAT), size)
        self._show("heat", (0.45 * frame + 0.55 * heat).astype(np.uint8))
        self.titles["heat"].set(r.heat_title)
        ev = r.pca_explained * 100
        self.titles["pca"].set(f"PCA of the feature map ({ev[0]:.0f} / {ev[1]:.0f} / {ev[2]:.0f} % var)")
        self._draw_query(r)

        d = r.embedding.size
        cols = int(math.ceil(math.sqrt(d * self.pw / self.emb_h)))
        rows = int(math.ceil(d / cols))
        z = (r.embedding - r.embedding.mean()) / max(float(r.embedding.std()), 1e-8)
        grid = np.full(rows * cols, np.nan, np.float32)
        grid[:d] = z
        cells = colorize(grid.reshape(rows, cols) / 6.0 + 0.5, _DIVERGING)  # +-3 sigma
        self._show("emb", resize(cells, (self.pw, self.emb_h), smooth=False))
        self.titles["emb"].set(f"Embedding: {d} values, |e| = {np.linalg.norm(r.embedding):.1f}")

        if new_frame:
            self._timings.append(r.timing)
            self._history.append((r.sim_prev, r.sim_ref, r.query_best))
        elif self._history:
            self._history[-1] = (r.sim_prev, r.sim_ref, r.query_best)  # e.g. a new reference or query
        self._draw_plot()

    DRAG_MIN_PX = 4  # a shorter drag is a click

    def _drag_start(self, cv: tk.Canvas, e: tk.Event) -> None:
        self._drag = (e.x, e.y, bool(e.state & 0x1))

    def _drag_move(self, cv: tk.Canvas, e: tk.Event) -> None:
        if self._drag is None:
            return
        x0, y0, _ = self._drag
        cv.delete("band")
        cv.create_rectangle(x0, y0, e.x, e.y, outline="#ffffff", dash=(4, 3), width=1, tags="band")

    def _drag_end(self, cv: tk.Canvas, e: tk.Event) -> None:
        if self._drag is None:
            return
        x0, y0, shift = self._drag
        self._drag = None
        cv.delete("band")
        clamp = lambda t: min(max(t, 0.0), 1.0)  # noqa: E731
        u0, v0, u1, v1 = clamp(x0 / self.pw), clamp(y0 / self.ph), clamp(e.x / self.pw), clamp(e.y / self.ph)
        if max(abs(e.x - x0), abs(e.y - y0)) < self.DRAG_MIN_PX:  # a click: one patch
            self.worker.select_patches("toggle" if shift else "set", u0, v0, u0, v0)
        else:
            self.worker.select_patches("add" if shift else "set", u0, v0, u1, v1)

    def _draw_query(self, r: Result) -> None:
        h, w = r.heat.shape
        for cv in self.canvases.values():
            cv.delete("query")
            for iy, ix in r.query_cells:
                if iy >= h or ix >= w:
                    continue
                x0, y0 = ix * self.pw / w, iy * self.ph / h
                cv.create_rectangle(x0, y0, x0 + self.pw / w, y0 + self.ph / h, outline="#00ff66", width=1,
                                    tags="query")

    def _draw_plot(self) -> None:
        p, W, H = self.plot, self.plot_w, self.plot_h
        p.delete("all")
        values = [v for pair in self._history for v in pair if v is not None]
        if not values:
            return
        lo = min(min(values), 0.9)
        lo = math.floor(lo * 20) / 20  # down to a multiple of 0.05
        left, right, top, bottom = 40, W - 8, 8, H - 18

        def y(v: float) -> float:
            return bottom - (v - lo) / (1.0 - lo) * (bottom - top)

        def x(i: int) -> float:
            return left + i * (right - left) / (PLOT_SAMPLES - 1)

        for v in (lo, (lo + 1.0) / 2, 1.0):
            p.create_line(left, y(v), right, y(v), fill="#dddddd")
            p.create_text(left - 4, y(v), text=f"{v:.2f}", anchor="e", fill="#666666", font=("TkDefaultFont", 8))
        for idx, color in ((0, "#2f7ed8"), (1, "#e8743b"), (2, QUERY_COLOR)):
            pts = [(x(i), y(pair[idx])) for i, pair in enumerate(self._history) if pair[idx] is not None]
            if len(pts) >= 2:
                p.create_line(*[c for pt in pts for c in pt], fill=color, width=2)
        last_prev, last_ref, last_query = self._history[-1]
        prev_txt = f"{last_prev:.3f}" if last_prev is not None else "-"
        p.create_text(left + 6, H - 9, anchor="w", fill="#2f7ed8", font=("TkDefaultFont", 9),
                      text=f"previous frame {prev_txt}")
        p.create_text(left + 180, H - 9, anchor="w", fill="#e8743b", font=("TkDefaultFont", 9),
                      text=f"reference {last_ref:.3f}")
        if last_query is not None:
            p.create_text(left + 320, H - 9, anchor="w", fill=QUERY_COLOR, font=("TkDefaultFont", 9),
                          text=f"query best match {last_query:.3f}")

    def _update_status(self) -> None:
        worker, ext, r = self.worker, self.worker.extractor, self._shown
        lines = [self.robot_status]
        if ext is not None and r is not None and not worker.loading:
            ih, iw = r.input_size
            h, w = r.heat.shape
            lines.append(f"{ext.name} on {worker.device}: {ext.params / 1e6:.1f} M params, frozen | "
                         f"input {iw}x{ih} -> feature map {w}x{h}x{r.channels}, "
                         f"embedding {r.embedding.size} | {self._fps:.1f} fps shown"
                         + ("  (paused)" if worker.paused else ""))
            lines.append(ext.description)
        else:
            lines.append(worker.status or "")
        if worker.error:
            lines.append(f"error: {worker.error}")
        self.status_var.set("\n".join(lines))
        self.timing_var.set(self._timing_text() if r is not None and not worker.loading else "Processing time: -")

    def _timing_text(self) -> str:
        """Last frame's time per stage, with the mean and 95th percentile over recent frames."""
        if not self._timings:
            return "Processing time: -"
        last = self._timings[-1]

        def stat(name: str) -> str:
            v = np.array([getattr(t, name) for t in self._timings])
            return f"{getattr(last, name):.1f} ms (avg {v.mean():.1f}, p95 {np.percentile(v, 95):.1f})"

        mean_total = float(np.mean([t.total for t in self._timings]))
        return (f"Processing time - model: {stat('model')}  |  preprocess: {stat('preprocess')}  |  "
                f"to CPU: {stat('to_cpu')}  |  total: {stat('total')} = max {1000.0 / max(mean_total, 1e-6):.0f} fps "
                f"(last {len(self._timings)} frames)")


# ---------------------------------------------------------------------- main


RETRY_S = 2.0  # wait between connection attempts


def connect(env: RoboGym) -> str:
    """Connects and stops the robot; falls back to the camera alone if only that answers.

    Waits, retrying every RETRY_S seconds, until the robot or its camera answers (Ctrl+C quits).
    """
    while True:
        try:
            _, info = env.reset(options={"calibrate_gyro": False})
            return f"Robot connected and stopped, battery {info['battery_v']:.2f} V."
        except RobotConnectionError as exc:
            first_line = str(exc).splitlines()[0]
            if env.render() is not None:
                logger.warning("robot control link down, camera only: %s", first_line)
                return "Robot control link down: camera only."
            logger.warning("%s - retrying in %.0f s (Ctrl+C to quit)", first_line, RETRY_S)
            time.sleep(RETRY_S)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="use the simulated robot")
    parser.add_argument("--host", default="192.168.4.1")
    parser.add_argument("--model", default="dinov2_vits14", choices=list(MODELS), help="encoder to start with")
    parser.add_argument("--device", default="auto", help="torch device: auto (cuda > mps > cpu), cpu, cuda, ...")
    parser.add_argument("--input-height", type=int, default=224,
                        help="frames are resized to this height (rounded to the model's stride) keeping "
                             "their aspect; larger = finer feature maps, slower (default 224)")
    parser.add_argument("--scale", type=float, default=1.0, help="display size of the image panels (default 1)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:
        parser.exit(1, f"{exc}: this example needs torch and torchvision, e.g. pip install -e '.[pvr]'\n")
    device = pick_device(args.device)

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        parser.exit(1, f"cannot open a window: {exc}\n")
    env_kwargs = {"render_mode": "rgb_array", "camera": "stream"}
    with contextlib.ExitStack() as stack:
        if args.fake:
            fake = stack.enter_context(FakeRobotServer())
            env = RoboGym(**fake.env_kwargs(), **env_kwargs)
        else:
            env = RoboGym(host=args.host, **env_kwargs)
        stack.callback(env.close)
        try:
            robot_status = connect(env)
        except KeyboardInterrupt:
            root.destroy()
            parser.exit(1, "gave up waiting for the robot\n")
        worker = FeatureWorker(env, args.model, device, args.input_height)
        worker.start()
        stack.callback(worker.stop)  # runs before env.close
        app = TesterApp(root, env, worker, robot_status, max(args.scale, 0.25))
        app.run()
        # Free Tk now, on the main thread (see manual_control.py): Tcl aborts the process if
        # the garbage collector frees its interpreter on another thread.
        gc.disable()
        del app, root
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    main()
