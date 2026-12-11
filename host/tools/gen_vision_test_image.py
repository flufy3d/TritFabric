#!/usr/bin/env python3
"""The tracked pictures of the image-input tests: host/tests/data/vision_test.png and vision_test.jpg.

A small screenshot-like picture (640 x 384 = 20 x 12 image tokens, no resize needed) with text the model has to
read ("exit code 42", a file name and line) and three coloured shapes. The oracle dumps the vision tests compare
against (runs/oracle/vision_*) are made from these files by tools/oracle_dumper --mmproj --image, so regenerating
the pictures means regenerating the dumps:

    python host/tools/gen_vision_test_image.py        (needs Pillow and the Consolas fonts of Windows)

Dev-time only: the tests read the committed files.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 640, 384
img = Image.new("RGB", (W, H), (24, 26, 32))
d = ImageDraw.Draw(img)
mono = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 22)
bold = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 28)
d.rectangle([0, 0, W, 44], fill=(44, 48, 60))
d.text((16, 8), "TritFabric vision test", font=bold, fill=(235, 235, 240))
lines = [
    ("$ cmake --build build/release", (150, 200, 255)),
    ("[41/57] Linking tritfabric_server.exe", (200, 200, 205)),
    ("error: build failed (exit code 42)", (255, 96, 96)),
    ("  engine.cpp:1337: undefined 'rope_at'", (230, 190, 120)),
]
y = 64
for text, col in lines:
    d.text((16, y), text, font=mono, fill=col)
    y += 34
d.rectangle([40, 232, 160, 352], fill=(220, 40, 40))
d.ellipse([260, 232, 380, 352], fill=(40, 190, 70))
d.polygon([(540, 232), (480, 352), (600, 352)], fill=(50, 90, 230))
d.text((62, 356), "red", font=mono, fill=(200, 200, 205))

dst = Path(__file__).resolve().parent.parent / "tests" / "data"
img.save(dst / "vision_test.png", optimize=True)
img.save(dst / "vision_test.jpg", quality=85)
print("wrote", dst / "vision_test.png", "and", dst / "vision_test.jpg", img.size)
