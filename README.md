# Fruit image classifier

A TensorFlow/Keras image-classification experiment with a MobileNetV2 base. It reads class directories for supervised training and includes a single-image prediction helper.

## Use

The source is [train_fruit_classifier.py](train_fruit_classifier.py). Review and set the input paths before running it in an environment with TensorFlow, NumPy and NLTK. Supply training and validation image directories organized by class.

## Scope

The repository does not supply the dataset or trained weights. Training and reported accuracy depend on the input data and its split.
