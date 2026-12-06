from __future__ import annotations

from typing import Dict, List, Tuple

import keras
import numpy as np
import tensorflow as tf
from keras import layers, regularizers
from PIL import Image

from ghost.config import IMG_HEIGHT, IMG_SHAPE, IMG_WIDTH, ModelConfig


@keras.saving.register_keras_serializable(package="ghost")
class L2NormalizeLayer(layers.Layer):
    """Project embedding vectors onto the unit hypersphere."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.math.l2_normalize(inputs, axis=-1, epsilon=1e-7)

    def get_config(self) -> dict:
        return super().get_config()


@keras.saving.register_keras_serializable(package="ghost")
class EuclideanDistanceLayer(layers.Layer):
    """Numerically stable pairwise L2 distance between two embedding branches."""

    def call(self, inputs: List[tf.Tensor]) -> tf.Tensor:
        e1, e2 = inputs
        sq_diff = tf.reduce_sum(tf.square(e1 - e2), axis=-1, keepdims=True)
        return tf.sqrt(tf.maximum(sq_diff, 1e-7))

    def get_config(self) -> dict:
        return super().get_config()


@keras.saving.register_keras_serializable(package="ghost")
class ContrastiveLoss(keras.losses.Loss):
    """Hadsell et al. margin-based contrastive loss on Euclidean distance."""

    def __init__(self, margin: float = 1.15, name: str = "contrastive_loss"):
        super().__init__(name=name)
        self.margin = float(margin)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        if y_pred.shape.rank == 2 and y_true.shape.rank == 1:
            y_true = tf.expand_dims(y_true, axis=-1)
        pos_term = y_true * tf.square(y_pred)
        neg_term = (1.0 - y_true) * tf.square(tf.maximum(self.margin - y_pred, 0.0))
        return 0.5 * (pos_term + neg_term)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg["margin"] = self.margin
        return cfg


@keras.saving.register_keras_serializable(package="ghost")
class CosineMarginLoss(keras.losses.Loss):
    """Smooth angular margin loss derived from unit-sphere Euclidean distance."""

    def __init__(self, margin: float = 1.15, name: str = "cosine_margin_loss"):
        super().__init__(name=name)
        self.margin = float(margin)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        if y_pred.shape.rank == 2 and y_true.shape.rank == 1:
            y_true = tf.expand_dims(y_true, axis=-1)
        # On unit sphere: cos(theta) = 1 - 0.5 * d^2
        cos_sim = 1.0 - 0.5 * tf.square(y_pred)
        cos_margin = 1.0 - 0.5 * (self.margin ** 2)
        pos_loss = y_true * tf.square(1.0 - cos_sim)
        neg_loss = (1.0 - y_true) * tf.square(tf.maximum(cos_sim - cos_margin, 0.0))
        return pos_loss + neg_loss

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg["margin"] = self.margin
        return cfg


def _se_residual_block(
    x: tf.Tensor,
    filters: int,
    reduction: int = 8,
    block_name: str = "se_block",
) -> tf.Tensor:
    reg = regularizers.l2(2e-4)
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_proj"
        )(shortcut)
        shortcut = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_proj_bn")(shortcut)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_conv1"
    )(x)
    h = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_bn1")(h)
    h = layers.ReLU(name=f"{block_name}_relu1")(h)

    h = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_regularizer=reg, name=f"{block_name}_conv2"
    )(h)
    h = layers.BatchNormalization(momentum=0.85, name=f"{block_name}_bn2")(h)

    # Channel Squeeze-and-Excitation gate
    se = layers.GlobalAveragePooling2D(name=f"{block_name}_se_gap")(h)
    se = layers.Dense(max(4, filters // reduction), activation="relu", name=f"{block_name}_se_fc1")(se)
    se = layers.Dense(filters, activation="sigmoid", name=f"{block_name}_se_fc2")(se)
    se = layers.Reshape((1, 1, filters), name=f"{block_name}_se_scale")(se)
    h = layers.Multiply(name=f"{block_name}_se_mul")([h, se])

    out = layers.Add(name=f"{block_name}_add")([shortcut, h])
    return layers.ReLU(name=f"{block_name}_out")(out)


def build_encoder(config: ModelConfig) -> keras.Model:
    """Build the shared convolutional signature encoder producing L2-normalized embeddings."""
    reg = regularizers.l2(2e-4)
    inp = layers.Input(shape=IMG_SHAPE, name="sig_input")

    if config.backbone == "signet_cnn":
        x = layers.Conv2D(20, 7, strides=2, padding="same", use_bias=False, kernel_regularizer=reg, name="stem_conv")(inp)
        x = layers.BatchNormalization(momentum=0.85, name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)
        x = layers.MaxPooling2D(pool_size=2, name="pool_1")(x)

        x = layers.Conv2D(40, 5, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_2")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_2")(x)
        x = layers.ReLU(name="relu_2")(x)
        x = layers.MaxPooling2D(pool_size=2, name="pool_2")(x)

        x = layers.Conv2D(64, 3, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_3")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_3")(x)
        x = layers.ReLU(name="relu_3")(x)

        x = layers.Conv2D(80, 3, padding="same", use_bias=False, kernel_regularizer=reg, name="conv_4")(x)
        x = layers.BatchNormalization(momentum=0.85, name="bn_4")(x)
        x = layers.ReLU(name="last_conv")(x)
    else:
        x = layers.Conv2D(20, 5, strides=2, padding="same", use_bias=False, kernel_regularizer=reg, name="stem_conv")(inp)
        x = layers.BatchNormalization(momentum=0.85, name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)

        x = _se_residual_block(x, 28, block_name="res_se_1")
        x = layers.MaxPooling2D(pool_size=2, name="pool_2")(x)

        x = _se_residual_block(x, 48, block_name="res_se_2")
        x = layers.MaxPooling2D(pool_size=2, name="pool_3")(x)

        x = _se_residual_block(x, 72, block_name="res_se_3")
        x = layers.Activation("linear", name="last_conv")(x)

    gap = layers.GlobalAveragePooling2D(name="dual_gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="dual_gmp")(x)
    feat = layers.Concatenate(name="dual_pool")([gap, gmp])

    feat = layers.Dense(160, activation="relu", kernel_regularizer=reg, name="fc_proj")(feat)
    feat = layers.Dropout(max(0.30, config.dropout_rate), name="fc_drop")(feat)
    raw_emb = layers.Dense(config.embedding_dim, name="raw_embedding")(feat)
    norm_emb = L2NormalizeLayer(name="l2_embedding")(raw_emb)

    return keras.Model(inputs=inp, outputs=norm_emb, name=f"ghost_encoder_{config.backbone}")


def build_siamese_model(config: ModelConfig, compile_model: bool = True) -> Tuple[keras.Model, keras.Model]:
    """Construct and optionally compile the weight-tied Siamese verification network."""
    encoder = build_encoder(config)

    ref_in = layers.Input(shape=IMG_SHAPE, name="reference_sig")
    probe_in = layers.Input(shape=IMG_SHAPE, name="probe_sig")

    emb_ref = encoder(ref_in)
    emb_probe = encoder(probe_in)

    dist = EuclideanDistanceLayer(name="embedding_distance")([emb_ref, emb_probe])
    siamese = keras.Model(inputs=[ref_in, probe_in], outputs=dist, name="ghost_siamese_verifier")

    if compile_model:
        if config.loss_type == "cosine_margin":
            loss_fn = CosineMarginLoss(margin=config.margin)
        else:
            loss_fn = ContrastiveLoss(margin=config.margin)

        siamese.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
            loss=loss_fn,
        )
    return siamese, encoder


def compute_siamese_gradcam(
    encoder: keras.Model,
    ref_norm: np.ndarray,
    probe_norm: np.ndarray,
    mode: str = "divergence",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Siamese Grad-CAM spatial attribution maps (H, W) in [0, 1] for both
    reference and probe signatures.
      - mode="divergence": gradients of pairwise L2 distance (highlights forged/divergent strokes)
      - mode="similarity": gradients of cosine similarity (highlights matching stroke anchors)
    """
    grad_model = keras.Model(
        inputs=encoder.input,
        outputs=[encoder.get_layer("last_conv").output, encoder.output],
    )

    ref_batch = tf.convert_to_tensor(ref_norm[np.newaxis, ..., np.newaxis], dtype=tf.float32)
    probe_batch = tf.convert_to_tensor(probe_norm[np.newaxis, ..., np.newaxis], dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        conv_ref, emb_ref = grad_model(ref_batch, training=False)
        conv_probe, emb_probe = grad_model(probe_batch, training=False)
        tape.watch([conv_ref, conv_probe])

        if mode == "similarity":
            target = tf.reduce_sum(emb_ref * emb_probe, axis=-1)
        else:
            sq = tf.reduce_sum(tf.square(emb_ref - emb_probe), axis=-1)
            target = tf.sqrt(tf.maximum(sq, 1e-7))

    g_ref = tape.gradient(target, conv_ref)
    g_probe = tape.gradient(target, conv_probe)
    del tape

    def _to_heatmap(conv_out: tf.Tensor, grads: tf.Tensor) -> np.ndarray:
        if grads is None:
            return np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.reduce_sum(weights * conv_out, axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        peak = float(np.max(cam))
        if peak > 1e-7:
            cam = cam / peak
        else:
            # Fallback to absolute gradient energy if ReLU suppresses weak signals
            alt = tf.reduce_sum(tf.abs(grads) * tf.abs(conv_out), axis=-1)[0].numpy()
            alt_peak = float(np.max(alt))
            cam = alt / alt_peak if alt_peak > 1e-7 else np.zeros_like(cam)
        pil_cam = Image.fromarray((np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        upsampled = np.asarray(
            pil_cam.resize((IMG_WIDTH, IMG_HEIGHT), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        return np.clip(upsampled, 0.0, 1.0)

    return _to_heatmap(conv_ref, g_ref), _to_heatmap(conv_probe, g_probe)


def extract_feature_maps(
    encoder: keras.Model,
    ink_norm: np.ndarray,
    max_channels: int = 12,
) -> Dict[str, np.ndarray]:
    """Extract intermediate activation maps from early stem and deep attention layers."""
    target_names = [
        name
        for name in ("stem_relu", "res_se_1_out", "relu_2", "res_se_2_out", "relu_3", "last_conv")
        if any(l.name == name for l in encoder.layers)
    ]
    if not target_names:
        return {}

    probe_model = keras.Model(
        inputs=encoder.input,
        outputs=[encoder.get_layer(n).output for n in target_names],
    )
    batch = ink_norm[np.newaxis, ..., np.newaxis].astype(np.float32)
    outputs = probe_model(batch, training=False)
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]

    result: Dict[str, np.ndarray] = {}
    for name, act in zip(target_names, outputs):
        arr = act[0].numpy()  # (H, W, C)
        # Rank channels by activation variance/energy so informative filters appear first
        energy = np.mean(arr ** 2, axis=(0, 1))
        top_idx = np.argsort(energy)[::-1][:max_channels]
        result[name] = arr[..., top_idx]
    return result
