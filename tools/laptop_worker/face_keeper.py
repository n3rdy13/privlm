"""Keep the same face across pictures.

Save a person once from a few photos; every new picture then gets that face
put back onto it (face swap), whatever model or device made the picture.
Uses InsightFace's models through onnxruntime: SCRFD (det_10g) finds faces
and their five landmarks, ArcFace (w600k_r50) describes a face as 512
numbers, and inswapper_128 redraws a face with someone else's identity.
Alignment and pasting back are done with numpy and Pillow (no OpenCV).

The models are free for non-commercial use only (InsightFace's terms).
"""

import base64
import io
import json
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from PIL import Image, ImageFilter

import privatelm_worker as core

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
INSWAPPER_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
DOWNLOAD_SIZE = "0.8 GB"

# Where ArcFace expects the eyes, nose and mouth corners in a 112 px crop.
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def models_dir() -> Path:
    path = core.config_dir() / "face_models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_ready() -> bool:
    d = models_dir()
    return all((d / n).exists() for n in ("det_10g.onnx", "w600k_r50.onnx", "inswapper_128.onnx"))


def download_models(progress: Callable[[float, str], None]) -> None:
    d = models_dir()

    def fetch(url: str, dest: Path, share: float, base: float):
        if dest.exists():
            return
        part = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "PrivateLM-Laptop"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got, last = 0, 0.0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if time.time() - last > 0.5 and total:
                    last = time.time()
                    progress(base + share * got / total, f"{got / 1e6:.0f} of {total / 1e6:.0f} MB")
        if total and part.stat().st_size != total:
            raise RuntimeError("The download was cut off. Try again.")
        part.replace(dest)

    if not ((d / "det_10g.onnx").exists() and (d / "w600k_r50.onnx").exists()):
        zip_path = d / "buffalo_l.zip"
        fetch(BUFFALO_URL, zip_path, 0.35, 0.0)
        with zipfile.ZipFile(zip_path) as z:
            for name in ("det_10g.onnx", "w600k_r50.onnx"):
                member = next(m for m in z.namelist() if m.endswith(name))
                (d / name).write_bytes(z.read(member))
        zip_path.unlink(missing_ok=True)
    fetch(INSWAPPER_URL, d / "inswapper_128.onnx", 0.65, 0.35)
    progress(1.0, "Done")


# ── Geometry ────────────────────────────────────────────────────────────────

def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 matrix of the rotation + uniform scale + shift that best maps src
    points onto dst points (Umeyama)."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    n = src.shape[0]
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    a = dst_d.T @ src_d / n
    d = np.ones(2)
    if np.linalg.det(a) < 0:
        d[1] = -1
    u, s, vt = np.linalg.svd(a)
    r = u @ np.diag(d) @ vt
    scale = (s @ d) / src_d.var(0).sum()
    t = dst_mean - scale * (r @ src_mean)
    return np.hstack([scale * r, t[:, None]])


def _inverse(m: np.ndarray) -> np.ndarray:
    full = np.vstack([m, [0, 0, 1]])
    return np.linalg.inv(full)[:2]


def warp(img: Image.Image, m: np.ndarray, size) -> Image.Image:
    """The part of img that matrix m (img -> output) maps onto an output of size."""
    inv = _inverse(m)
    return img.transform(size, Image.AFFINE, data=tuple(inv.flatten()), resample=Image.BILINEAR)


# ── Models ──────────────────────────────────────────────────────────────────

class FaceModels:
    """Loaded once, shared by every device thread (one at a time)."""

    _instance = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "FaceModels":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        import onnxruntime as ort  # type: ignore
        import onnx  # type: ignore
        from onnx import numpy_helper  # type: ignore

        d = models_dir()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(str(d / "det_10g.onnx"), opts, providers=providers)
        self.rec = ort.InferenceSession(str(d / "w600k_r50.onnx"), opts, providers=providers)
        self.swapper = ort.InferenceSession(str(d / "inswapper_128.onnx"), opts, providers=providers)
        # The swapper takes an identity as ArcFace numbers mapped through this matrix.
        self.emap = numpy_helper.to_array(onnx.load(str(d / "inswapper_128.onnx")).graph.initializer[-1])
        self.lock = threading.Lock()

    # SCRFD ---------------------------------------------------------------------

    def detect(self, img: Image.Image, threshold: float = 0.5) -> List[dict]:
        """Faces as {"box": [x1, y1, x2, y2], "kps": 5x2, "score"}, biggest first."""
        img = img.convert("RGB")
        w, h = img.size
        size = 640
        scale = min(size / w, size / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        canvas[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR), dtype=np.float32)
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        with self.lock:
            outs = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        batched = outs[0].ndim == 3
        boxes, kpss, scores = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            sc = (outs[i][0] if batched else outs[i]).reshape(-1)
            bb = (outs[i + 3][0] if batched else outs[i + 3]) * stride
            kp = (outs[i + 6][0] if batched else outs[i + 6]) * stride
            n = size // stride
            centers = np.stack(np.mgrid[:n, :n][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0)  # two anchors per position
            pos = np.where(sc >= threshold)[0]
            if not len(pos):
                continue
            c = centers[pos]
            b = bb[pos]
            boxes.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], -1))
            k = kp[pos].reshape(-1, 5, 2) + c[:, None, :]
            kpss.append(k)
            scores.append(sc[pos])
        if not boxes:
            return []
        boxes = np.concatenate(boxes) / scale
        kpss = np.concatenate(kpss) / scale
        scores = np.concatenate(scores)
        keep = self._nms(boxes, scores, 0.4)
        faces = [{"box": boxes[i].tolist(), "kps": kpss[i], "score": float(scores[i])} for i in keep]
        faces.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
        return faces

    @staticmethod
    def _nms(boxes, scores, thresh):
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou <= thresh]
        return keep

    # ArcFace ---------------------------------------------------------------------

    def embed(self, img: Image.Image, kps: np.ndarray) -> np.ndarray:
        """The face's identity as 512 numbers (unit length)."""
        crop = warp(img.convert("RGB"), similarity_transform(kps, ARCFACE_DST), (112, 112))
        blob = ((np.asarray(crop, dtype=np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        with self.lock:
            out = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0][0]
        return out / np.linalg.norm(out)

    # inswapper ---------------------------------------------------------------------

    def swap(self, img: Image.Image, face: dict, identity: np.ndarray) -> Image.Image:
        """img with `face` redrawn as the person `identity` describes."""
        img = img.convert("RGB")
        # The swapper's 128 px crop: ArcFace's points shifted right by 8 px.
        m = similarity_transform(face["kps"], ARCFACE_DST + np.array([8.0, 0.0], dtype=np.float32))
        crop = warp(img, m, (128, 128))
        blob = (np.asarray(crop, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        latent = identity.reshape(1, -1).astype(np.float32) @ self.emap
        latent /= np.linalg.norm(latent)
        names = [i.name for i in self.swapper.get_inputs()]
        with self.lock:
            pred = self.swapper.run(None, {names[0]: blob, names[1]: latent.astype(np.float32)})[0][0]
        fake = Image.fromarray(np.clip(pred.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))

        # Paste back: the swapped crop over the original, faded at its edges.
        inv = tuple(m.flatten())  # output (img) -> crop
        pasted = fake.transform(img.size, Image.AFFINE, data=inv, resample=Image.BILINEAR)
        mask = Image.new("L", (128, 128), 255).transform(img.size, Image.AFFINE, data=inv,
                                                          resample=Image.BILINEAR)
        box = mask.getbbox()
        if not box:
            return img
        side = int(np.sqrt((box[2] - box[0]) * (box[3] - box[1])))
        erode = max(3, (max(side // 10, 10)) | 1)
        mask = mask.filter(ImageFilter.MinFilter(min(erode, 31)))
        mask = mask.filter(ImageFilter.GaussianBlur(max(side // 20, 5)))
        return Image.composite(pasted, img, mask)


# ── People ─────────────────────────────────────────────────────────────────

def _people_path() -> Path:
    return core.config_dir() / "faces.json"


def load_people() -> List[dict]:
    try:
        return json.loads(_people_path().read_text())
    except (OSError, ValueError):
        return []


def save_people(people: List[dict]) -> None:
    _people_path().write_text(json.dumps(people))


def face_from_photo(models: FaceModels, path: str):
    """(identity, thumbnail PNG base64) of the biggest face in a photo."""
    with Image.open(path) as im:
        img = im.convert("RGB")
    img.thumbnail((1280, 1280))
    faces = models.detect(img)
    if not faces:
        raise ValueError(f"No face found in {Path(path).name}")
    face = faces[0]
    emb = models.embed(img, face["kps"])
    x1, y1, x2, y2 = face["box"]
    pad = (x2 - x1) * 0.25
    thumb = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad)))
    thumb.thumbnail((48, 48))
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    return emb, base64.b64encode(buf.getvalue()).decode()


def identity(person: dict) -> np.ndarray:
    v = np.array(person["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v)


def apply_people(img: Image.Image, people: List[dict], keep_mask: Optional[Image.Image] = None) -> tuple:
    """Puts the ticked people's faces onto img: one person goes on the
    biggest face; several go on the biggest faces, left to right in list
    order. Faces outside a Paint… area (kept exactly as the original) are
    left alone. Returns (image, how many faces were changed)."""
    if not people:
        return img, 0
    models = FaceModels.get()
    faces = models.detect(img)
    if keep_mask is not None:
        def painted(f):
            x1, y1, x2, y2 = f["box"]
            return keep_mask.getpixel((int((x1 + x2) / 2), int((y1 + y2) / 2))) >= 128
        faces = [f for f in faces if painted(f)]
    faces = sorted(faces[:len(people)], key=lambda f: f["box"][0])
    for face, person in zip(faces, people):
        img = models.swap(img, face, identity(person))
    return img, len(faces)


# ── Window ──────────────────────────────────────────────────────────────────

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, simpledialog, ttk  # noqa: E402


class FacesWindow:
    """Save people's faces and pick whose faces new pictures get."""

    def __init__(self, root: tk.Tk, on_change: Callable[[], None], logs=None):
        self.root = root
        self.on_change = on_change
        self.logs = logs
        self.people = load_people()
        self.busy = False
        win = tk.Toplevel(root)
        win.title("Keep faces")
        win.transient(root)
        win.resizable(False, False)
        self.win = win
        f = ttk.Frame(win, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, wraplength=480, justify="left", style="Muted.TLabel",
                  text="Save a person's face from 3–5 clear photos (whole face visible, looking roughly at the "
                       "camera, no sunglasses; different days and lighting help). Every new picture then gets the ticked "
                       "people's faces: one person goes on the main face; two go on the two main faces, "
                       "left to right in this list's order. Only add people who have agreed.")\
            .grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        self.tree = ttk.Treeview(f, columns=("use", "name", "photos"), show="tree headings", height=5,
                                 selectmode="browse")
        self.tree.heading("#0", text="")
        self.tree.column("#0", width=56, stretch=False)
        for col, text, width in (("use", "Use", 44), ("name", "Person", 230), ("photos", "Photos", 70)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="center" if col != "name" else "w", stretch=col == "name")
        style = ttk.Style()
        style.configure("Faces.Treeview", rowheight=52)
        self.tree.configure(style="Faces.Treeview")
        self.tree.grid(row=1, column=0, columnspan=4, sticky="ew")
        self.tree.bind("<ButtonRelease-1>", self.on_click)
        self.thumbs = {}

        b = ttk.Frame(f)
        b.grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.add_btn = ttk.Button(b, text="Add person…", command=self.add_person)
        self.add_btn.pack(side="left")
        self.more_btn = ttk.Button(b, text="Add photos…", command=self.add_photos)
        self.more_btn.pack(side="left", padx=(6, 0))
        ttk.Button(b, text="Move up", command=lambda: self.move(-1)).pack(side="left", padx=(6, 0))
        ttk.Button(b, text="Remove", command=self.remove).pack(side="left", padx=(6, 0))

        self.model_note = tk.StringVar()
        ttk.Label(f, textvariable=self.model_note, style="Muted.TLabel", wraplength=480, justify="left")\
            .grid(row=3, column=0, columnspan=4, sticky="w", pady=(10, 2))
        self.download_btn = ttk.Button(f, text=f"Download face models ({DOWNLOAD_SIZE})", command=self.download)
        self.progress = ttk.Progressbar(f, mode="determinate", maximum=1.0)
        self.status = tk.StringVar()
        ttk.Label(f, textvariable=self.status, style="Muted.TLabel", wraplength=480, justify="left")\
            .grid(row=6, column=0, columnspan=4, sticky="w")
        ttk.Button(f, text="Close", command=win.destroy).grid(row=7, column=3, sticky="e", pady=(10, 0))
        self.refresh()

    def log(self, msg):
        if self.logs:
            self.logs.put(msg)

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for i, p in enumerate(self.people):
            try:
                photo = tk.PhotoImage(data=p.get("thumb", ""))
            except tk.TclError:
                photo = ""
            self.thumbs[i] = photo
            self.tree.insert("", "end", iid=str(i), image=photo,
                             values=("☑" if p.get("use", True) else "☐", p["name"], p.get("photos", 1)))
        ready = models_ready()
        if ready:
            self.model_note.set("Face models are ready. They run on this computer and are free for "
                                "non-commercial use only.")
            self.download_btn.grid_remove()
        else:
            self.model_note.set("Keeping faces needs three face models (InsightFace, free for "
                                "non-commercial use), downloaded once.")
            self.download_btn.grid(row=4, column=0, columnspan=4, sticky="w")
        for w in (self.add_btn, self.more_btn):
            w.state(["!disabled"] if ready and not self.busy else ["disabled"])

    def changed(self):
        save_people(self.people)
        self.refresh()
        self.on_change()

    def selected(self) -> Optional[int]:
        sel = self.tree.selection()
        return int(sel[0]) if sel else None

    def on_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid and self.tree.identify_column(event.x) == "#1":
            p = self.people[int(iid)]
            p["use"] = not p.get("use", True)
            self.changed()

    def move(self, step):
        i = self.selected()
        if i is None or not 0 <= i + step < len(self.people):
            return
        self.people[i], self.people[i + step] = self.people[i + step], self.people[i]
        self.changed()
        self.tree.selection_set(str(i + step))

    def remove(self):
        i = self.selected()
        if i is not None and messagebox.askyesno("Keep faces", f"Remove {self.people[i]['name']}?",
                                                 parent=self.win):
            del self.people[i]
            self.changed()

    def _pick_photos(self):
        return filedialog.askopenfilenames(parent=self.win, title="Photos with this person's face",
                                           filetypes=[("Photos", "*.jpg *.jpeg *.png *.webp *.bmp"),
                                                      ("All files", "*.*")])

    def add_person(self):
        name = simpledialog.askstring("Add person", "Name (e.g. Me):", parent=self.win)
        if not name:
            return
        paths = self._pick_photos()
        if paths:
            self._learn(None, name.strip(), paths)

    def add_photos(self):
        i = self.selected()
        if i is None:
            messagebox.showinfo("Keep faces", "Select a person first.", parent=self.win)
            return
        paths = self._pick_photos()
        if paths:
            self._learn(i, self.people[i]["name"], paths)

    def _learn(self, index: Optional[int], name: str, paths):
        """Averages the face in each photo into one identity (more photos =
        steadier likeness)."""
        self.busy = True
        self.refresh()
        self.status.set("Reading faces…")

        def work():
            models = FaceModels.get()
            embs, thumb, errors = [], None, []
            for path in paths:
                try:
                    emb, th = face_from_photo(models, path)
                    embs.append(emb)
                    thumb = thumb or th
                except Exception as e:  # noqa: BLE001
                    errors.append(str(e))
            self.root.after(0, lambda: done(embs, thumb, errors))

        def done(embs, thumb, errors):
            self.busy = False
            if embs:
                if index is None:
                    total = np.sum(embs, axis=0)
                    self.people.append({"name": name, "embedding": (total / np.linalg.norm(total)).tolist(),
                                        "sum": total.tolist(), "photos": len(embs), "thumb": thumb, "use": True})
                else:
                    p = self.people[index]
                    total = np.array(p.get("sum", p["embedding"]), dtype=np.float32) + np.sum(embs, axis=0)
                    p.update(embedding=(total / np.linalg.norm(total)).tolist(), sum=total.tolist(),
                             photos=p.get("photos", 1) + len(embs))
                self.changed()
            msg = f"Saved {name} from {len(embs)} photo{'s' * (len(embs) != 1)}."
            if errors:
                msg += " Skipped: " + "; ".join(errors[:3])
            self.status.set(msg if embs else "No faces found: " + "; ".join(errors[:3]))
            self.refresh()

        threading.Thread(target=work, daemon=True).start()

    def download(self):
        self.busy = True
        self.download_btn.state(["disabled"])
        self.progress.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(6, 2))

        def progress(frac, text):
            self.root.after(0, lambda: (self.progress.configure(value=frac),
                                        self.status.set(f"Downloading… {text}")))

        def work():
            try:
                download_models(progress)
                error = None
            except Exception as e:  # noqa: BLE001
                error = str(e)
            self.root.after(0, lambda: done(error))

        def done(error):
            self.busy = False
            self.progress.grid_remove()
            self.download_btn.state(["!disabled"])
            self.status.set(f"Download failed: {error}" if error else "Face models ready. Add a person.")
            self.refresh()

        threading.Thread(target=work, daemon=True).start()


def active_people() -> List[dict]:
    return [p for p in load_people() if p.get("use", True)] if models_ready() else []
