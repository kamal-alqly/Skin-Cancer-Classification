# تصنيف صور سرطان الجلد بالذكاء الاصطناعي — EfficientNetB0

هذا المشروع بنيته لتصنيف صور الآفات الجلدية إلى فئتين (**Malignant** و **Benign**) باستخدام الذكاء الاصطناعي والرؤية الحاسوبية، بالاعتماد على معمارية **EfficientNetB0** مع الضبط الدقيق (`Fine-Tuning`) وضبط عتبة القرار (`Threshold = 0.30`) لرفع حساسية اكتشاف الحالات المصابة.

## فكرة المشروع والهدف منه

في المشاكل الطبية بالذات، تفويت حالة مصابة (`False Negative`) أخطر بكثير من أن يعطي النموذج تنبيهاً احترازياً لحالة سليمة.
عشان كذا ما اكتفيت بالعتبة الافتراضية (`0.50`)، بل اختبرت عدة عتبات قرار واخترت العتبة **`0.30`** لأنها رفعت نسبة اكتشاف الحالات الخبيثة (`Malignant Recall`) من **68.60%** إلى **81.82%**، مع تحقيق أعلى دقة كلية (**82.40%**) على مجموعة التقييم.

## كيف بنيت النموذج وشغلته؟

1. **تجهيز الصور والمعالجة:**

   * توحيد مقاس الصور إلى **`224 × 224`** بثلاث قنوات لونية (`RGB`).

   * تطبيق معالجة الإدخال الخاصة بـ `EfficientNetB0` عبر `preprocess_input`، واستخدام تعزيز البيانات (`Data Augmentation`) أثناء التدريب لتحسين التعميم.

2. **بناء النموذج والضبط الدقيق:**

   * استخدام `EfficientNetB0` (`include_top=False`) مع طبقة `GlobalAveragePooling2D` وطبقة `Dropout(0.3)` وطبقة إخراج `Sigmoid`.

   * حفظ أفضل أوزان تلقائياً في ملف **`best_skin_model_effnet.h5`** عبر `ModelCheckpoint` و`EarlyStopping`.

   * الوصول إلى دقة تحقق (`Validation Accuracy`) بلغت **87.37%** بعد 10 دورات من الضبط الدقيق (`Fine-Tuning`).

3. **التقييم واختيار العتبة المناسبة:**

   * تقييم النموذج على **233 صورة** (121 صورة في مجلد `الامراض` المقابل لـ `Malignant` و112 صورة في مجلد `السليمات` المقابل لـ `Benign`).

   * مقارنة النتائج عند عدة عتبات واعتماد **`0.30`** كعتبة تشغيل أساسية.

## النتائج والأرقام

### الأداء العام

| المؤشر | النتيجة | 
| ----- | ----- | 
| **أعلى دقة تحقق أثناء التدريب (`Validation Accuracy`)** | **87.37%** | 
| **الدقة على 233 صورة عند العتبة `0.30`** | **82.40%** | 
| **استدعاء الحالات المصابة (`Malignant Recall`)** | **81.82%** | 
| **دقة الحالات المصابة (`Malignant Precision`)** | **83.90%** | 

### مقارنة العتبات المختلفة

| العتبة (`Threshold`) | الدقة الكلية (`Accuracy`) | `Mal Recall` | `Mal Precision` | `Ben Recall` | `Ben Precision` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `0.50` | 80.69% | 68.60% | 92.22% | 93.75% | 73.43% | 
| `0.45` | 80.26% | 70.25% | 89.47% | 91.07% | 73.91% | 
| `0.40` | 81.12% | 72.73% | 88.89% | 90.18% | 75.37% | 
| `0.35` | 82.40% | 76.86% | 87.74% | 88.39% | 77.95% | 
| **`0.30` (المعتمدة)** | **82.40%** | **81.82%** | **83.90%** | **83.04%** | **80.87%** | 

## الأدوات والتقنيات المستخدمة

* **Python**

* **TensorFlow / Keras** (`EfficientNetB0`)

* **NumPy** و **Pillow**

* **Scikit-Learn** و **Matplotlib**

* **Jupyter Notebook** (مع تسريع كرت الشاشة GPU)

## ملفات المشروع

```
skin-cancer-efficientnetb0/
├── README.md                  # شرح المشروع ونتائجه
├── .gitignore                 # استبعاد الملفات المؤقتة والبيانات الضخمة
├── class_names.txt            # أسماء الفئات (Benign, Malignant)
├── best_skin_model_effnet.h5  # أوزان النموذج المدرب (أو في Releases)
└── skin_cancer_model.ipynb    # دفتر Jupyter للتدريب والتقييم والتنبؤ

```

## طريقة التشغيل والتنبؤ بصورة

```
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = (224, 224)
THRESHOLD = 0.30

with open("class_names.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f if line.strip()]

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = preprocess_input(inputs)
base_model = EfficientNetB0(include_top=False, weights=None, input_tensor=x)
x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs=inputs, outputs=outputs)
model.load_weights("best_skin_model_effnet.h5")

def predict_skin(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0).astype(np.float32)
    prob_mal = float(model.predict(arr, verbose=0)[0][0])
    pred = "Malignant" if prob_mal >= THRESHOLD else "Benign"
    return pred, round(prob_mal * 100, 2)

```

## تنويه

هذا العمل مشروع تعليمي وبحثي في تعلم الآلة والرؤية الحاسوبية، ولا يُعد بديلاً عن التشخيص الطبي أو مراجعة الطبيب المختص.

**إعداد وتطوير:** كمال العقيلي