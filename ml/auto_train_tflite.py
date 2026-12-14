"""
Trains piece_classifier.tflite specifically tuned for handheld, slightly blurry
phone cameras pointed at 2D computer-screen chessboards (Chess.com & Lichess).
Includes defocus blur, directional motion blur, monitor glare, and slight crop drift.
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

CLASSES = [
    ("1", None),
    ("P", "wP"), ("N", "wN"), ("B", "wB"), ("R", "wR"), ("Q", "wQ"), ("K", "wK"),
    ("p", "bP"), ("n", "bN"), ("b", "bB"), ("r", "bR"), ("q", "bQ"), ("k", "bK"),
]

PIECE_SETS = ["cburnett", "merida", "alpha"]
BASE_URL = "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece"

SQUARE_COLORS = [
    (238, 238, 210), (118, 150, 86),
    (240, 217, 181), (181, 136, 99),
    (222, 227, 230), (140, 162, 173),
    (235, 236, 208), (119, 149, 86),
    (245, 245, 220), (160, 110, 70),
    (247, 247, 105), (187, 203, 43),
    (205, 210, 106), (170, 162, 58),
    (220, 220, 220), (125, 135, 150),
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
    bg_jit = tuple(int(np.clip(c + random.randint(-20, 20), 0, 255)) for c in bg)
    tile = Image.new("RGBA", (96, 96), bg_jit + (255,))

    if random.random() < 0.20:
        d = ImageDraw.Draw(tile)
        d.rectangle([3, 3, 13, 15], fill=(90, 90, 90, 135))

    if code is not None:
        sp = random.choice(sprites[code])
        scale = random.uniform(0.78, 1.06)
        new_sz = int(96 * scale)
        sp_resized = sp.resize((new_sz, new_sz), Image.Resampling.BILINEAR)
        angle = random.uniform(-8.0, 8.0)
        sp_rot = sp_resized.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)
        ox = (96 - new_sz) // 2 + random.randint(-8, 8)
        oy = (96 - new_sz) // 2 + random.randint(-8, 8)
        tile.alpha_composite(sp_rot, dest=(ox, oy))

    rgb = tile.convert("RGB")

    if random.random() < 0.65:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.2)))

    arr = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    if random.random() < 0.35:
        shift = random.choice([-2, -1, 1, 2])
        axis = random.choice([0, 1])
        arr = 0.65 * arr + 0.35 * np.roll(arr, shift, axis=axis)

    if random.random() < 0.45:
        gx = np.linspace(random.uniform(-0.14, 0.14), random.uniform(-0.14, 0.20), 64)
        gy = np.linspace(random.uniform(-0.12, 0.12), random.uniform(-0.12, 0.18), 64)
        arr = arr + (gx[None, :] + gy[:, None])[:, :, None]

    arr = (arr - 0.5) * random.uniform(0.75, 1.25) + 0.5 + random.uniform(-0.12, 0.12)
    arr = arr + np.random.normal(0.0, random.uniform(0.0, 0.035), arr.shape).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def main():
    sprites = load_svg_sprites()
    samples_per_class = 380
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
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(160, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(13, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=16,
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
