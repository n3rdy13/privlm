"""Paint what to change: a mask over the starting image. White areas are
redrawn (inpainting), the rest is kept exactly as it was.
"""

import base64
import io
import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFilter, ImageOps  # type: ignore

BOX = 560  # px, the editor's longest side
_last = None  # the open editor (tests)


def mask_coverage(mask: Optional[Image.Image]) -> float:
    """Share of the picture painted, 0..1."""
    if mask is None:
        return 0.0
    hist = mask.histogram()
    return sum(hist[128:]) / max(1, mask.width * mask.height)


def fitted(image: Image.Image, size, mask: bool = False) -> Image.Image:
    """The same crop-and-resize the Images tab applies to the starting image."""
    method = Image.NEAREST if mask else Image.LANCZOS
    return ImageOps.fit(image, size, method=method)


def png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def keep_unpainted(result: Image.Image, original: Image.Image, mask: Image.Image,
                   feather: int = 6) -> Image.Image:
    """Puts the original's pixels back wherever nothing was painted, with a
    soft edge, so a face left unpainted stays exactly the same."""
    soft = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(result.convert("RGB"), original.convert("RGB"), soft)


class MaskEditor:
    def __init__(self, root: tk.Tk, image: Image.Image, mask: Optional[Image.Image],
                 on_done: Callable[[Optional[Image.Image]], None]):
        self.image = image.convert("RGB")
        self.mask = mask.copy() if mask is not None else Image.new("L", self.image.size, 0)
        self.on_done = on_done
        global _last
        _last = self
        self.scale = min(BOX / self.image.width, BOX / self.image.height)
        self.view = (max(1, int(self.image.width * self.scale)), max(1, int(self.image.height * self.scale)))
        self.base = self.image.resize(self.view, Image.LANCZOS)
        self.last = None
        self.pending = False
        self.history = []

        win = tk.Toplevel(root)
        win.title("Paint what to change")
        win.transient(root)
        win.resizable(False, False)
        self.win = win
        f = ttk.Frame(win, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Paint over what should change, like your clothes. Anything you don't paint, "
                          "like your face, stays exactly as it is.", style="Muted.TLabel", wraplength=BOX,
                  justify="left").pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(f, width=self.view[0], height=self.view[1], highlightthickness=0,
                                cursor="crosshair")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _: setattr(self, "last", None))
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.canvas.delete("cursor"))

        tools = ttk.Frame(f)
        tools.pack(fill="x", pady=(10, 0))
        self.mode = tk.StringVar(value="paint")
        ttk.Radiobutton(tools, text="Paint", value="paint", variable=self.mode).pack(side="left")
        ttk.Radiobutton(tools, text="Erase", value="erase", variable=self.mode).pack(side="left", padx=(8, 14))
        ttk.Label(tools, text="Brush").pack(side="left")
        self.size = tk.DoubleVar(value=40)
        ttk.Scale(tools, from_=8, to=160, variable=self.size, length=140).pack(side="left", padx=6)
        self.cover = tk.StringVar(value="")
        ttk.Label(tools, textvariable=self.cover, style="Muted.TLabel").pack(side="right")

        row = ttk.Frame(f)
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Undo", command=self.undo).pack(side="left")
        ttk.Button(row, text="Clear", command=lambda: self.fill(0)).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Invert", command=self.invert).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(row, text="Done", command=self.done).pack(side="right", padx=(0, 6))
        self.photo = None
        self.render()

    # Painting -----------------------------------------------------------------

    def to_image(self, x, y):
        return x / self.scale, y / self.scale

    def start(self, event):
        self.history.append(self.mask.copy())
        self.history = self.history[-20:]
        self.last = self.to_image(event.x, event.y)
        self.stroke(self.last, self.last)

    def drag(self, event):
        point = self.to_image(event.x, event.y)
        if self.last is None:
            self.last = point
        self.stroke(self.last, point)
        self.last = point
        self.hover(event)

    def stroke(self, a, b):
        radius = self.size.get() / self.scale / 2
        value = 255 if self.mode.get() == "paint" else 0
        draw = ImageDraw.Draw(self.mask)
        draw.line([a, b], fill=value, width=int(radius * 2))
        for (x, y) in (a, b):
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=value)
        if not self.pending:  # redraw at most every 30 ms while dragging
            self.pending = True
            self.win.after(30, self.render)

    def hover(self, event):
        r = self.size.get() / 2
        self.canvas.delete("cursor")
        self.canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, outline="#ffffff",
                                width=1, tags="cursor")

    def render(self):
        self.pending = False
        small = self.mask.resize(self.view, Image.NEAREST)
        red = Image.new("RGB", self.view, (230, 40, 60))
        shown = Image.composite(Image.blend(self.base, red, 0.55), self.base, small)
        try:
            from PIL import ImageTk  # type: ignore
            self.photo = ImageTk.PhotoImage(shown)
        except Exception:  # noqa: BLE001 - without ImageTk, go through PNG
            self.photo = tk.PhotoImage(data=png_b64(shown))
        self.canvas.delete("img")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo, tags="img")
        self.canvas.tag_raise("cursor")
        self.cover.set(f"{mask_coverage(self.mask) * 100:.0f}% painted")

    # Buttons --------------------------------------------------------------------

    def undo(self):
        if self.history:
            self.mask = self.history.pop()
            self.render()

    def fill(self, value):
        self.history.append(self.mask.copy())
        self.mask = Image.new("L", self.image.size, value)
        self.render()

    def invert(self):
        self.history.append(self.mask.copy())
        self.mask = ImageOps.invert(self.mask)
        self.render()

    def done(self):
        self.on_done(self.mask if mask_coverage(self.mask) > 0.001 else None)
        self.win.destroy()
