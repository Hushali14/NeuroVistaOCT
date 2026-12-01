from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------------------------------------------------------
# 1. Configuration (edit batch_size or epochs if needed)
# ---------------------------------------------------------
DATA_ROOT = Path(r"E:\Neurovista_OCT\prepared_data_clean_512")
OUT_DIR = Path(r"E:\Neurovista_OCT\outputs\effb0_unet_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 512
NUM_CLASSES = 6
BATCH_SIZE = 2     # Lower to 2 if you hit out-of-memory errors
EPOCHS = 5
LEARNING_RATE = 1e-4
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ---------------------------------------------------------
# 2. Data Loading & tf.data Pipeline
# ---------------------------------------------------------
def list_pairs(split_name: str):
    img_paths = sorted((DATA_ROOT / split_name / "images").glob("*.png"))
    msk_paths = sorted((DATA_ROOT / split_name / "masks").glob("*.png"))
    assert len(img_paths) == len(msk_paths) and len(img_paths) > 0, f"Mismatch in {split_name}"
    for ip, mp in zip(img_paths, msk_paths):
        assert ip.name == mp.name, f"Filename mismatch: {ip.name} vs {mp.name}"
    return [str(p) for p in img_paths], [str(p) for p in msk_paths]


def load_sample(img_path, msk_path, augment: bool):
    img_bytes = tf.io.read_file(img_path)
    # Grayscale (H, W, 1) -> replicate to 3 channels (H, W, 3) for EfficientNetB0
    img = tf.io.decode_png(img_bytes, channels=1)
    img = tf.cast(img, tf.float32)
    img = tf.repeat(img, repeats=3, axis=-1)

    msk_bytes = tf.io.read_file(msk_path)
    msk = tf.io.decode_png(msk_bytes, channels=1)
    msk = tf.cast(msk, tf.int32)
    msk = tf.squeeze(msk, axis=-1)  # (H, W) with integer labels 0..5

    if augment:
        # Horizontal flip applied to both image and mask so anatomy stays matched
        if tf.random.uniform(()) > 0.5:
            img = tf.image.flip_left_right(img)
            msk = tf.image.flip_left_right(msk[..., tf.newaxis])[..., 0]
        # Mild brightness/contrast variation on OCT image only (never on mask)
        img = tf.image.random_brightness(img, max_delta=15.0)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
        img = tf.clip_by_value(img, 0.0, 255.0)

    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img, msk


def make_dataset(split_name: str, augment: bool, shuffle: bool):
    imgs, msks = list_pairs(split_name)
    ds = tf.data.Dataset.from_tensor_slices((imgs, msks))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(imgs), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda i, m: load_sample(i, m, augment=augment), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------
# 3. U-Net with Pretrained EfficientNetB0 Encoder
# ---------------------------------------------------------
def build_effb0_unet(input_shape=(512, 512, 3), num_classes=6):
    inputs = layers.Input(shape=input_shape, name="oct_input")
    encoder = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )

    skip_specs = [
        ("block2a_expand_activation", 256, 256),
        ("block3a_expand_activation", 128, 128),
        ("block4a_expand_activation", 64, 64),
        ("block6a_expand_activation", 32, 32),
    ]
    skips = [(encoder.get_layer(name).output, h, w) for name, h, w in skip_specs]
    x = encoder.output  # (None, 16, 16, 1280)

    def upsample_block(inp, skip, target_h, target_w, filters):
        up = layers.Resizing(target_h, target_w, interpolation="bilinear")(inp)
        merged = layers.Concatenate()([up, skip])
        conv = layers.Conv2D(filters, 3, padding="same", use_bias=False)(merged)
        conv = layers.BatchNormalization()(conv)
        conv = layers.Activation("relu")(conv)
        conv = layers.Conv2D(filters, 3, padding="same", use_bias=False)(conv)
        conv = layers.BatchNormalization()(conv)
        conv = layers.Activation("relu")(conv)
        return conv

    for (skip, h, w), f in zip(reversed(skips), [256, 128, 64, 32]):
        x = upsample_block(x, skip, h, w, f)

    x = layers.Resizing(input_shape[0], input_shape[1], interpolation="bilinear")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    outputs = layers.Conv2D(num_classes, 1, padding="same", activation="softmax", name="seg_probs")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="EffB0_UNet_OCT")

# ---------------------------------------------------------
# 4. Loss & Metrics (Sparse CE + Soft Multi-Class Dice)
# ---------------------------------------------------------
ce_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_oh = tf.one_hot(tf.cast(y_true, tf.int32), depth=NUM_CLASSES)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    axes = (1, 2)
    inter = tf.reduce_sum(y_true_oh * y_pred, axis=axes)
    denom = tf.reduce_sum(y_true_oh + y_pred, axis=axes)
    per_class_dice = (2.0 * inter + smooth) / (denom + smooth)
    return 1.0 - tf.reduce_mean(per_class_dice)


def combined_seg_loss(y_true, y_pred):
    return 0.5 * ce_loss_fn(y_true, y_pred) + 0.5 * dice_loss(y_true, y_pred)


class MeanIoUArgmax(tf.keras.metrics.Metric):
    def __init__(self, num_classes=6, name="mean_iou", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.iou = tf.keras.metrics.MeanIoU(num_classes=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):
        pred_cls = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        self.iou.update_state(tf.cast(y_true, tf.int32), pred_cls, sample_weight=sample_weight)

    def result(self):
        return self.iou.result()

    def reset_state(self):
        self.iou.reset_state()


# ---------------------------------------------------------
# 5. Train & Save Best Model
# ---------------------------------------------------------
train_ds = make_dataset("train", augment=True, shuffle=True)
val_ds = make_dataset("val", augment=False, shuffle=False)

model = build_effb0_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=combined_seg_loss,
    metrics=[
        tf.keras.metrics.SparseCategoricalAccuracy(name="pixel_acc"),
        MeanIoUArgmax(num_classes=NUM_CLASSES, name="mean_iou"),
    ],
)

ckpt_path = OUT_DIR / "best_effb0_unet.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_mean_iou",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    ),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save(str(OUT_DIR / "final_effb0_unet.keras"))
hist_serializable = {k: [float(x) for x in v] for k, v in history.history.items()}
(OUT_DIR / "history.json").write_text(json.dumps(hist_serializable, indent=2), encoding="utf-8")
print(f"\nTraining complete. Best checkpoint: {ckpt_path}")
