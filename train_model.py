import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import os
# 1. Dataset ka path aur settings
dataset_dir = 'dataset'
img_size = (224, 224)
batch_size = 32

# 2. Images load aur split karna (80% training, 20% testing)
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Classes ke naam print karna (check karne ke liye)
print("Classes mili:", train_data.class_indices)

# 3. MobileNetV2 Model taiyar karna (Fast aur accurate)
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # Purani knowledge lock rakhein

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Model Training shuru karna
print("Training shuru ho rahi hai...")
model.fit(train_data, validation_data=val_data, epochs=5)

# 5. Trained model save karna
os.makedirs('model', exist_ok=True)
model.save('model/crop_disease_model.h5')
print("Badhai ho! Model 'model/crop_disease_model.h5' mein save ho gaya hai.")