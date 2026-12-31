import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, applications

# -------------------------------------------------------------
# 1. PREPROCESSING & DATA LOADING PIPELINE
# -------------------------------------------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("📦 Loading and Preprocessing Cropped Dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    'ds1_cropped/train',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    'ds1_cropped/val',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

NUM_CLASSES = len(train_ds.class_names)
print(f"Detected {NUM_CLASSES} classes: {train_ds.class_names}")

# Data Augmentation Pipeline
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15)
], name="data_augmentation")

# Optimize input pipeline caching and prefetching
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# -------------------------------------------------------------
# 2. MODEL BUILDERS
# -------------------------------------------------------------
def build_custom_cnn():
    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./255)(x)
    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name="Custom_CNN")
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_vgg(architecture='vgg16'):
    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    
    if architecture == 'vgg16':
        x = applications.vgg16.preprocess_input(x)
        base = applications.VGG16(weights='imagenet', include_top=False, input_tensor=x)
    else:
        x = applications.vgg19.preprocess_input(x)
        base = applications.VGG19(weights='imagenet', include_top=False, input_tensor=x)
        
    base.trainable = False  # Freeze pre-trained ImageNet weights
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name=f"{architecture.upper()}_Transfer")
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# -------------------------------------------------------------
# 3. TRAINING & BENCHMARKING
# -------------------------------------------------------------
models_to_train = [
    ("Custom CNN", build_custom_cnn()),
    ("VGG16 (Frozen)", build_vgg('vgg16')),
    ("VGG19 (Frozen)", build_vgg('vgg19'))
]

results = []

for name, model in models_to_train:
    print(f"\n🚀 Training Model: {name}...")
    
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=[early_stop],
        verbose=1
    )
    
    best_acc = max(history.history['val_accuracy']) * 100
    results.append({"Model Architecture": name, "Validation Accuracy": f"{best_acc:.2f}%"})

# -------------------------------------------------------------
# 4. FINE-TUNING IMAGENET (VGG16 TOP LAYERS)
# -------------------------------------------------------------
print("\n🔥 Training Fine-Tuned ImageNet Model...")
vgg_ft = build_vgg('vgg16')

for layer in vgg_ft.layers:
    if isinstance(layer, applications.VGG16):
        layer.trainable = True
        for sub_layer in layer.layers[:-4]:  # Freeze lower layers, unfreeze top block
            sub_layer.trainable = False

vgg_ft.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_ft = vgg_ft.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=[early_stop],
    verbose=1
)

best_ft_acc = max(history_ft.history['val_accuracy']) * 100
results.append({"Model Architecture": "ImageNet Fine-Tuned", "Validation Accuracy": f"{best_ft_acc:.2f}%"})

# Output summary table
df = pd.DataFrame(results)
print("\n" + "="*50)
print("📊 MODEL PERFORMANCE EVALUATION SUMMARY")
print("="*50)
print(df.to_string(index=False))
print("="*50)