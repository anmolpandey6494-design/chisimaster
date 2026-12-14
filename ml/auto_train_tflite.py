"""
Automatically downloads official open-source 2D chess piece SVGs (Lichess cburnett,
merida, and alpha sets), renders them onto popular Chess.com & Lichess board themes
with realistic phone-camera monitor augmentations (glare, blur, shift, rotation),
trains a 13-class CNN, and exports app/src/main/assets/piece_classifier.tflite.
"""

import io
import os
import random
import urllib.request

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import tensorflow as tf

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Exact class order expected by BoardVisionPipeline.kt:
# '1', 'P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'
CLASSES = [
    ("1", None),
    ("P", "wP"), ("N", "wN"), ("B", "wB"), ("R", "wR"), ("Q", "wQ"), ("K", "wK"),
    ("p", "bP"), ("n", "bN"), ("b", "bB"), ("r", "bR"), ("q", "bQ"), ("k", "bK"),
]

PIECE_SETS = ["cburnett", "merida", "alpha"]
BASE_URL = "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece"

SQUARE_COLORS = [
    (238, 238, 210), (118, 150, 86),   # Chess.com default green
    (240, 217, 181), (181, 136, 99),   # Lichess default brown
    (222, 227, 230), (140, 162, 173),  # Lichess blue
    (235, 236, 208), (119, 149, 86),   # Chess.com neo
    (245, 245, 220), (160, 110, 70),   # Wood
    (247, 247, 105), (187, 203, 43),   # Chess.com yellow last-move highlight
    (205, 210, 106), (170, 162, 58),   # Lichess last-move highlight
    (220, 220, 220), (125, 135, 150),  # Slate/gray
]


def load_svg_sprites():
    sprites = {}
    for _, code in CLASSES:
        if code is None:
            continue
        sprites[code] = []
        for pset in PIECE_SETS:
            url = f"{BASE_URL}/{pset}/{code}.svg"
            print(f"Downloading {url}...")
            with urllib.request.urlopen(url, timeout=20) as resp:
                svg_bytes = resp.read()
            png_bytes = cairosvg.svg2png(bytestring=svg_bytes, output_width=96, output_height=96)
            img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            sprites[code].append(img)
    return sprites


def generate_tile(code, sprites):
    bg = random.choice(SQUARE_COLORS)
    bg_jit = tuple(int(np.clip(c + random.randint(-18, 18), 0, 255)) for c in bg)
    tile = Image.new("RGBA", (96, 96), bg_jit + (255,))

    # Occasional square coordinate mark in corner
    if random.random() < 0.18:
        d = ImageDraw.Draw(tile)
        d.rectangle([3, 3, 12, 14], fill=(90, 90, 90, 130))

    if code is not None:
        sp = random.choice(sprites[code])
        scale = random.uniform(0.82, 1.04)
        new_sz = int(96 * scale)
        sp_resized = sp.resize((new_sz, new_sz), Image.Resampling.BILINEAR)
        angle = random.uniform(-6.0, 6.0)
        sp_rot = sp_resized.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
        ox = (96 - new_sz) // 2 + random.randint(-6, 6)
        oy = (96 - new_sz) // 2 + random.randint(-6, 6)
        tile.alpha_composite(sp_rot, dest=(ox, oy))

    rgb = tile.convert("RGB")
    if random.random() < 0.45:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.1)))

    arr = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # Simulate monitor glare gradient
    if random.random() < 0.40:
        gx = np.linspace(random.uniform(-0.12, 0.12), random.uniform(-0.12, 0.18), 64)
        gy = np.linspace(random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.15), 64)
        arr = arr + (gx[None, :] + gy[:, None])[:, :, None]

    # Brightness, contrast, and camera sensor noise
    arr = (arr - 0.5) * random.uniform(0.80, 1.20) + 0.5 + random.uniform(-0.10, 0.10)
    arr = arr + np.random.normal(0.0, random.uniform(0.0, 0.03), arr.shape).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def main():
    sprites = load_svg_sprites()
    samples_per_class = 320
    total = samples_per_class * len(CLASSES)
    X = np.zeros((total, 64, 64, 3), dtype=np.float32)
    y = np.zeros((total,), dtype=np.int32)

    idx = 0
    for cls_idx, (_, code) in enumerate(CLASSES):
        for _ in range(samples_per_class):
            X[idx] = generate_tile(code, sprites)
            y[idx] = cls_idx
            idx += 1

    perm = np.random.permutation(total)
    X, y = X[perm], y[perm]

    split = int(0.85 * total)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64, 64, 3)),
        tf.keras.layers.Conv2D(24, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(48, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(96, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(13, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=14,
        batch_size=64,
    )

    out_path = "app/src/main/assets/piece_classifier.tflite"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    print(f"Successfully exported {out_path} ({len(tflite_model)} bytes)")


if __name__ == "__main__":
    main()
