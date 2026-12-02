# Fruit Image Classifier

A TensorFlow/Keras fruit classifier using a MobileNetV2 backbone. It trains a classification head, can fine-tune the last backbone layers, and saves the best model according to validation loss.

## Run locally

Use Python 3.12 and an authorized Fruits-360 copy with `Training/<class>` and `Test/<class>` directories.

```sh
python -m pip install -r requirements.txt
python train_fruit_classifier.py --dataset /path/to/fruits-360
```

The `Training` directory supplies both the training and validation rows through a seeded per-class split. `Test` is read only for final evaluation. The model file and `metrics.json` are written under `runs/fruit-classifier/` by default. Choose a new output directory to keep previous results. Use `--predict-image PATH` to classify one named image after training.

The default backbone downloads ImageNet weights if needed. Use `--random-init` for an offline smoke run. Use `--classes` and `--limit-per-class` to check a smaller run, and `--help` for the other options. Subset scores only describe the selected classes and files.

Install pytest and run `python -m pytest -q` for split and argument checks. Data and generated model files stay outside Git.
