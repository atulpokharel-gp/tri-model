"""
Procedurally generate a tiny image dataset with PIL (no download) — the image
analog of the SAPI speech clips. Each image is a colored shape on a dark
background; its label is "a {color} {shape}". Small position/size jitter makes
the VQ-VAE and LM learn the concept, not one exact bitmap.
"""
import os, random
from PIL import Image, ImageDraw

OUT = r"A:\aimodel\img_corpus"
SIZE = 32
PER_CLASS = 8
SEED = 7

COLORS = {
    "red": (220, 40, 40), "green": (40, 200, 80), "blue": (60, 90, 230),
    "yellow": (235, 210, 50), "white": (235, 235, 235),
}
SHAPES = ["circle", "square", "triangle", "cross", "diamond"]
BG = (18, 18, 24)


def draw(shape, color, rng):
    img = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(img)
    m = rng.randint(3, 6)                       # margin jitter
    x0, y0, x1, y1 = m, m, SIZE - 1 - m, SIZE - 1 - m
    if shape == "circle":
        d.ellipse([x0, y0, x1, y1], fill=color)
    elif shape == "square":
        d.rectangle([x0, y0, x1, y1], fill=color)
    elif shape == "triangle":
        d.polygon([(SIZE // 2, y0), (x0, y1), (x1, y1)], fill=color)
    elif shape == "diamond":
        cx, cy = SIZE // 2, SIZE // 2
        d.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=color)
    elif shape == "cross":
        t = rng.randint(4, 6)
        cx, cy = SIZE // 2, SIZE // 2
        d.rectangle([x0, cy - t, x1, cy + t], fill=color)
        d.rectangle([cx - t, y0, cx + t, y1], fill=color)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    i = 0
    for shape in SHAPES:
        for cname, crgb in COLORS.items():
            for _ in range(PER_CLASS):
                img = draw(shape, crgb, rng)
                stem = os.path.join(OUT, f"img_{i:04d}")
                img.save(stem + ".png")
                with open(stem + ".txt", "w") as f:
                    f.write(f"a {cname} {shape}")
                i += 1
    print(f"[img] wrote {i} images ({len(SHAPES)} shapes x {len(COLORS)} colors "
          f"x {PER_CLASS}) -> {OUT}")


if __name__ == "__main__":
    main()
