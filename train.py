import os
import pathlib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. البحث التلقائي عن مسار المجلد الرئيسي الذي يحوي train و val
search_roots = [
    pathlib.Path.home() / "Desktop",
    pathlib.Path.home() / "OneDrive" / "Desktop",
    pathlib.Path.cwd(),
    pathlib.Path.cwd().parent,
]

base_dir = None
for root in search_roots:
    if not root.exists():
        continue
    candidates = [
        root / "مجلد جديد (3)",
        root,
    ]
    for cand in candidates:
        if (cand / "train").exists() and (cand / "val").exists():
            base_dir = cand
            break
    if base_dir is not None:
        break
    # بحث احتياطي داخل مجلدات المستوى الأول
    for sub in root.iterdir():
        if sub.is_dir() and (sub / "train").exists() and (sub / "val").exists():
            base_dir = sub
            break
    if base_dir is not None:
        break

if base_dir is None:
    raise FileNotFoundError(
        "لم يتم العثور على مجلد يحتوي على train و val. تأكد من مكان المجلد."
    )

train_dir = base_dir / "train"
val_dir = base_dir / "val"
print("المجلد الرئيسي المعتمد:", base_dir)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("الفئات:", class_names, "| عددها:", num_classes)
print("دفعات train:", tf.data.experimental.cardinality(train_ds).numpy())
print("دفعات val:", tf.data.experimental.cardinality(val_ds).numpy())

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# حفظ الأوزان وأسماء الفئات مباشرة في نفس المجلد الرئيسي جنب البيانات
weights_path = os.path.join(str(base_dir), "best_skin_model_effnet.h5")
classes_path = os.path.join(str(base_dir), "class_names.txt")

with open(classes_path, "w", encoding="utf-8") as f:
    for name in class_names:
        f.write(name + "\n")

# 2. بناء النموذج وتجهيزه
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ],
    name="data_augmentation",
)

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess_input(x)

base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_tensor=x,
)
base_model.trainable = False

x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dropout(0.3)(x)

if num_classes == 2:
    outputs = layers.Dense(1, activation="sigmoid")(x)
    loss_fn = keras.losses.BinaryCrossentropy()
else:
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()

model = keras.Model(inputs=inputs, outputs=outputs)

# حفظ أقوى دقة (val_accuracy) فقط
checkpoint = keras.callbacks.ModelCheckpoint(
    filepath=weights_path,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    save_weights_only=True,
    verbose=1,
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# 3. المرحلة الأولى: 20 دورة على train والتحقق على val
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=loss_fn,
    metrics=["accuracy"],
)

print("\n--- المرحلة الأولى (20 دورة): بدء التدريب ---")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[checkpoint, early_stop],
)

# 4. المرحلة الثانية: 10 دورات (Fine-Tuning)
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss=loss_fn,
    metrics=["accuracy"],
)

print("\n--- المرحلة الثانية (10 دورات): الضبط الدقيق (Fine-Tuning) ---")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[checkpoint, early_stop],
)

# 5. تحميل أقوى أوزان وطباعة الدقة النهائية
model.load_weights(weights_path)
val_loss, val_acc = model.evaluate(val_ds, verbose=0)

print("\n" + "=" * 45)
print(f"أقوى دقة وصل لها النموذج على بيانات التحقق: {val_acc * 100:.2f}%")
print(f"قيمة الخسارة (Val Loss): {val_loss:.4f}")
print(f"تم حفظ أقوى أوزان في: {weights_path}")
print(f"تم حفظ أسماء الفئات في: {classes_path}")
print("=" * 45)