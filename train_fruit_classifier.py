"""Train and evaluate a MobileNetV2 fruit-image classifier."""

import argparse
import json
import random
from pathlib import Path

IMAGE_SIZE = (100, 100)
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def class_images(folder):
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_images(dataset_root, selected_classes, validation_fraction, seed, limit=None):
    """Use Fruits-360's test directory only for the final evaluation."""
    training = dataset_root / "Training"
    testing = dataset_root / "Test"
    if not training.is_dir() or not testing.is_dir():
        raise ValueError("The dataset must contain Training and Test directories.")

    train_classes = {p.name for p in training.iterdir() if p.is_dir()}
    test_classes = {p.name for p in testing.iterdir() if p.is_dir()}
    classes = sorted(selected_classes or train_classes)
    if len(set(classes)) != len(classes) or len(classes) < 2:
        raise ValueError("Select at least two distinct classes.")
    if not set(classes) <= train_classes & test_classes:
        raise ValueError("Every selected class must exist in both Training and Test.")
    if not selected_classes and train_classes != test_classes:
        raise ValueError("Training and Test contain different classes.")

    rng = random.Random(seed)
    train_files = []
    validation_files = []
    test_files = []

    for label, name in enumerate(classes):
        candidates = class_images(training / name)
        held_out = class_images(testing / name)
        rng.shuffle(candidates)
        if limit is not None:
            rng.shuffle(held_out)
            candidates, held_out = candidates[:limit], held_out[:limit]
        if len(candidates) < 2 or not held_out:
            raise ValueError(
                f"{name} needs at least two training images and one test image."
            )

        validation_count = min(
            len(candidates) - 1, max(1, round(len(candidates) * validation_fraction))
        )
        validation_files.extend((path, label) for path in candidates[:validation_count])
        train_files.extend((path, label) for path in candidates[validation_count:])
        test_files.extend((path, label) for path in held_out)

    return classes, train_files, validation_files, test_files


def make_dataset(tf, files, batch_size, seed=None):
    paths, labels = zip(*files)
    dataset = tf.data.Dataset.from_tensor_slices(
        ([str(path) for path in paths], list(labels))
    )
    if seed is not None:
        dataset = dataset.shuffle(len(files), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        return tf.image.resize(image, IMAGE_SIZE), label

    return (
        dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def train(args, classes, training_files, validation_files, test_files):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best.keras"
    metrics_path = args.output_dir / "metrics.json"
    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(
            "Choose an output directory without best.keras or metrics.json."
        )

    training = make_dataset(tf, training_files, args.batch_size, args.seed)
    validation = make_dataset(tf, validation_files, args.batch_size)
    test = make_dataset(tf, test_files, args.batch_size)

    keras = tf.keras
    backbone = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights=None if args.random_init else "imagenet",
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    augmented = keras.Sequential(
        [keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.06)],
        name="training_augmentation",
    )(inputs)
    scaled = keras.layers.Rescaling(1 / 127.5, offset=-1)(augmented)
    features = backbone(scaled, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.3)(features)
    outputs = keras.layers.Dense(len(classes), activation="softmax")(features)
    model = keras.Model(inputs, outputs)

    checkpoint = keras.callbacks.ModelCheckpoint(
        str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
    )

    def fit(epochs, learning_rate):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            training,
            epochs=epochs,
            validation_data=validation,
            callbacks=[
                checkpoint,
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3),
            ],
            verbose=2,
        )

    fit(args.head_epochs, 1e-3)
    if args.fine_tune_epochs:
        model.load_weights(str(checkpoint_path))
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers[-30:]:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        fit(args.fine_tune_epochs, 1e-5)

    best = keras.models.load_model(str(checkpoint_path), compile=False)
    best.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    results = best.evaluate(test, verbose=0, return_dict=True)
    payload = {
        "classes": classes,
        "seed": args.seed,
        "training_images": len(training_files),
        "validation_images": len(validation_files),
        "test_images": len(test_files),
        "head_epochs": args.head_epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "limit_per_class": args.limit_per_class,
        "imagenet_initialization": not args.random_init,
        "tensorflow_version": tf.__version__,
        "test": {key: float(value) for key, value in results.items()},
    }

    if args.predict_image:
        image = keras.utils.load_img(args.predict_image, target_size=IMAGE_SIZE)
        pixels = keras.utils.img_to_array(image)
        probabilities = best.predict(pixels[None, ...], verbose=0)[0]
        index = int(probabilities.argmax())
        payload["prediction"] = {
            "class": classes[index],
            "probability": float(probabilities[index]),
        }

    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Test loss: {results['loss']:.4f}, accuracy: {results['accuracy']:.4f}")
    print(f"Metrics: {metrics_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Fruits-360 root")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/fruit-classifier")
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--classes", nargs="+", help="Limit to these class directory names"
    )
    parser.add_argument(
        "--limit-per-class", type=int, help="Cap images per class in each split"
    )
    parser.add_argument(
        "--random-init",
        action="store_true",
        help="Skip ImageNet weights for a smoke run",
    )
    parser.add_argument(
        "--predict-image", type=Path, help="Classify one image after training"
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.head_epochs < 1 or args.fine_tune_epochs < 0:
        parser.error(
            "Batch size and head epochs must be positive, and fine-tune epochs nonnegative."
        )
    if not 0 < args.validation_fraction < 1:
        parser.error("Validation fraction must be in (0, 1).")
    if args.limit_per_class is not None and args.limit_per_class < 2:
        parser.error("Limit per class must be at least two.")
    if args.predict_image and not args.predict_image.is_file():
        parser.error("The prediction image does not exist.")

    try:
        split = split_images(
            args.dataset,
            args.classes,
            args.validation_fraction,
            args.seed,
            args.limit_per_class,
        )
        train(args, *split)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
