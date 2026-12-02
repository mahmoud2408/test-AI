from pathlib import Path

import pytest

from train_fruit_classifier import main, split_images


def create_fixture(root: Path):
    for split in ("Training", "Test"):
        for label in ("Apple", "Banana"):
            path = root / split / label
            path.mkdir(parents=True)
            for index in range(5):
                (path / f"{index}.jpg").touch()


def test_training_validation_and_test_are_disjoint(tmp_path):
    create_fixture(tmp_path)
    classes, train, validation, test = split_images(tmp_path, None, 0.2, 42)
    assert classes == ["Apple", "Banana"]
    assert (len(train), len(validation), len(test)) == (8, 2, 10)
    assert not set(train) & set(validation)
    assert {path.parts[-3] for path, _ in train + validation} == {"Training"}
    assert {path.parts[-3] for path, _ in test} == {"Test"}
    assert (classes, train, validation, test) == split_images(tmp_path, None, 0.2, 42)


def test_class_and_image_limit(tmp_path):
    create_fixture(tmp_path)
    _, train, validation, test = split_images(
        tmp_path, ["Banana", "Apple"], 0.2, 42, limit=2
    )
    assert (len(train), len(validation), len(test)) == (2, 2, 4)
    with pytest.raises(ValueError, match="both Training and Test"):
        split_images(tmp_path, ["Banana", "Unknown"], 0.2, 42)


def test_missing_dataset_is_reported_before_tensorflow_initialization(tmp_path, capsys):
    with pytest.raises(SystemExit) as exception:
        main(["--dataset", str(tmp_path)])
    assert exception.value.code == 2
    assert "Training and Test" in capsys.readouterr().err
