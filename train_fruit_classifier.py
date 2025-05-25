# 1. Imports et configuration
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import nltk
nltk.download('brown')


# 2. Chemins vers les répertoires (à adapter)
base_dir = '/path/to/fruits-360'  # dossier racine du repo fruits-360-100x100
train_dir = os.path.join(base_dir, 'Training')
valid_dir = os.path.join(base_dir, 'Test')    # Fruits-360 sépare Training/Test

# 3. Générateurs avec augmentation pour l'entraînement
IMG_SIZE = (100, 100)
BATCH_SIZE = 32

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
).flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

valid_gen = ImageDataGenerator(
    rescale=1./255
).flow_from_directory(
    valid_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# 4. Construction du modèle (transfer learning MobileNetV2)
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
predictions = Dense(train_gen.num_classes, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

# Geler le backbone pour commencer
for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# 5. Callbacks
checkpoint = ModelCheckpoint(
    'best_fruit_model.h5',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)
earlystop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1
)

# 6. Entraînement phase 1 : tête seule
history1 = model.fit(
    train_gen,
    epochs=10,
    validation_data=valid_gen,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

# 7. Fine-tuning : débloquer les dernières couches du backbone
for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    epochs=10,
    validation_data=valid_gen,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

# 8. Évaluation finale sur le set de validation
loss, acc = model.evaluate(valid_gen)
print(f"Validation loss: {loss:.4f}, accuracy: {acc:.4f}")

# 9. Quelques prédictions exemples
import numpy as np
from tensorflow.keras.preprocessing import image

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]
    idx = np.argmax(preds)
    label = list(train_gen.class_indices.keys())[idx]
    return label, preds[idx]

# Exemple
sample_path = os.path.join(valid_dir, 'Apple Braeburn', '0_100.jpg')
label, prob = predict_image(sample_path)
print(f"Prédit : {label} ({prob*100:.1f} %)")
