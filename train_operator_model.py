import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import cv2
from PIL import Image, ImageDraw, ImageFont
import os

# Create synthetic training data for mathematical operators
def create_operator_dataset(samples_per_class=2000):
    """Create synthetic dataset for mathematical operators"""
    operators = ['+', '-', 'x', '÷']
    operator_labels = {'+': 0, '-': 1, 'x': 2, '÷': 3}
    
    X_train = []
    y_train = []
    
    for operator in operators:
        for _ in range(samples_per_class):
            img = create_operator_image(operator)
            X_train.append(img)
            y_train.append(operator_labels[operator])
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Shuffle the dataset
    indices = np.random.permutation(len(X_train))
    X_train = X_train[indices]
    y_train = y_train[indices]
    
    return X_train, y_train

def create_operator_image(operator, img_size=28):
    """Create a synthetic image of an operator with variations"""
    # Create white background
    img = np.ones((img_size, img_size), dtype=np.uint8) * 255
    
    # Random position and size variations
    center_x = img_size // 2 + np.random.randint(-2, 3)
    center_y = img_size // 2 + np.random.randint(-2, 3)
    size_factor = np.random.uniform(0.5, 0.85)
    thickness = np.random.randint(2, 5)  # More variety in thickness
    
    if operator == '+':
        # Horizontal line
        h_len = int(img_size * size_factor * 0.5)
        cv2.line(img, 
                (center_x - h_len, center_y), 
                (center_x + h_len, center_y), 
                0, thickness)
        # Vertical line
        v_len = int(img_size * size_factor * 0.5)
        cv2.line(img, 
                (center_x, center_y - v_len), 
                (center_x, center_y + v_len), 
                0, thickness)
        
        # Add some variations - make it look more handwritten
        if np.random.random() > 0.5:
            # Slightly curved lines
            pts_h = np.array([[center_x - h_len, center_y], 
                             [center_x, center_y + np.random.randint(-1, 2)],
                             [center_x + h_len, center_y]], np.int32)
            pts_v = np.array([[center_x, center_y - v_len], 
                             [center_x + np.random.randint(-1, 2), center_y],
                             [center_x, center_y + v_len]], np.int32)
            cv2.polylines(img, [pts_h], False, 0, thickness)
            cv2.polylines(img, [pts_v], False, 0, thickness)
    
    elif operator == '-':
        # Horizontal line
        h_len = int(img_size * size_factor * 0.5)
        y_offset = np.random.randint(-2, 3)  # Slight vertical variation
        cv2.line(img, 
                (center_x - h_len, center_y + y_offset), 
                (center_x + h_len, center_y + y_offset), 
                0, thickness)
        
        # Sometimes add slight curve
        if np.random.random() > 0.6:
            pts = np.array([[center_x - h_len, center_y + y_offset], 
                           [center_x, center_y + y_offset + np.random.randint(-2, 3)],
                           [center_x + h_len, center_y + y_offset]], np.int32)
            cv2.polylines(img, [pts], False, 0, thickness)
    
    elif operator == 'x':
        # Diagonal lines forming X
        diag_len = int(img_size * size_factor * 0.45)
        # Main diagonal
        cv2.line(img, 
                (center_x - diag_len, center_y - diag_len), 
                (center_x + diag_len, center_y + diag_len), 
                0, thickness)
        # Anti-diagonal
        cv2.line(img, 
                (center_x + diag_len, center_y - diag_len), 
                (center_x - diag_len, center_y + diag_len), 
                0, thickness)
        
        # Sometimes make it look more like multiplication symbol
        if np.random.random() > 0.5:
            # Add slight curves
            pts1 = np.array([[center_x - diag_len, center_y - diag_len],
                            [center_x, center_y],
                            [center_x + diag_len, center_y + diag_len]], np.int32)
            pts2 = np.array([[center_x + diag_len, center_y - diag_len],
                            [center_x, center_y],
                            [center_x - diag_len, center_y + diag_len]], np.int32)
            cv2.polylines(img, [pts1], False, 0, thickness)
            cv2.polylines(img, [pts2], False, 0, thickness)
    
    elif operator == '÷':
        # Horizontal line in middle
        h_len = int(img_size * size_factor * 0.5)
        cv2.line(img, 
                (center_x - h_len, center_y), 
                (center_x + h_len, center_y), 
                0, thickness)
        # Top dot
        dot_radius = max(2, thickness)
        cv2.circle(img, 
                  (center_x + np.random.randint(-1, 2), center_y - int(img_size * 0.28)), 
                  dot_radius, 0, -1)
        # Bottom dot
        cv2.circle(img, 
                  (center_x + np.random.randint(-1, 2), center_y + int(img_size * 0.28)), 
                  dot_radius, 0, -1)
    
    # Add random noise and variations to make it more realistic
    # Random rotation
    angle = np.random.uniform(-20, 20)  # Increased rotation range
    M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    img = cv2.warpAffine(img, M, (img_size, img_size), 
                         borderMode=cv2.BORDER_CONSTANT, 
                         borderValue=255)
    
    # Add gaussian noise
    noise = np.random.normal(0, 15, img.shape)  # More noise
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Random blur
    if np.random.random() > 0.4:
        kernel_size = np.random.choice([3, 5])
        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    
    # Random erosion or dilation to simulate pen thickness variations
    if np.random.random() > 0.5:
        kernel = np.ones((2, 2), np.uint8)
        if np.random.random() > 0.5:
            img = cv2.erode(img, kernel, iterations=1)
        else:
            img = cv2.dilate(img, kernel, iterations=1)
    
    # Add some random speckles (pen artifacts)
    if np.random.random() > 0.7:
        num_speckles = np.random.randint(1, 4)
        for _ in range(num_speckles):
            x = np.random.randint(0, img_size)
            y = np.random.randint(0, img_size)
            cv2.circle(img, (x, y), 1, 0, -1)
    
    return img

# --- Configuration tweaks: increase samples and test set for stronger training ---
print("Creating synthetic operator dataset...")

# Allow a quick retrain mode via environment variable QUICK_OPERATOR_TRAIN=1
quick_mode = os.environ.get('QUICK_OPERATOR_TRAIN', '0') == '1'
if quick_mode:
    print("Quick-train mode enabled: using smaller dataset and fewer epochs for validation.")
    train_samples_per_class = 600
    test_samples_per_class = 200
else:
    # More samples per class to improve operator model generalization
    train_samples_per_class = 10000
    # Create larger test set to better estimate generalization
    test_samples_per_class = 2000

X_train, y_train = create_operator_dataset(samples_per_class=train_samples_per_class)

# Create test set
print("Creating test dataset...")
X_test, y_test = create_operator_dataset(samples_per_class=test_samples_per_class)

# Normalize the data
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Reshape for CNN (add channel dimension)
X_train = np.expand_dims(X_train, -1)
X_test = np.expand_dims(X_test, -1)

print(f"Training data shape: {X_train.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Test data shape: {X_test.shape}")
print(f"Test labels shape: {y_test.shape}")

# Build the CNN model for operator classification
data_augmentation = keras.Sequential([
    layers.RandomRotation(0.15),
    layers.RandomTranslation(0.12, 0.12),
    layers.RandomZoom(0.08),
])

# Build the CNN model for operator classification (include augmentation as first layer)
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    data_augmentation,
    # First convolutional block
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),
    
    # Second convolutional block
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),
    
    # Dense layers
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(4, activation="softmax")  # 4 classes: +, -, x, ÷
])

model.summary()

# Compile the model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining the operator recognition model...")
# Use a slightly larger batch and more epochs to strengthen the operator detector
if quick_mode:
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=6,
        validation_split=0.15,
        verbose=1
    )
else:
    history = model.fit(
        X_train, y_train,
        batch_size=128,
        epochs=75,
        validation_split=0.15,
        verbose=1
    )

# Evaluate the model
print("\nEvaluating on test data...")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_accuracy * 100:.2f}%")
print(f"Test loss: {test_loss:.4f}")

# Save the model
model.save("operator_model.h5")
print("\nModel saved as 'operator_model.h5'")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Operator Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Operator Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('operator_training_history.png')
print("Training history plot saved as 'operator_training_history.png'")

# Test predictions on sample images
print("\n" + "="*50)
print("Testing predictions on sample operators:")
print("="*50)

operator_names = ['+', '-', 'x', '÷']
n_samples = 5

for op_idx, op_name in enumerate(operator_names):
    # Find samples of this operator in test set
    op_samples = X_test[y_test == op_idx][:n_samples]
    
    if len(op_samples) > 0:
        predictions = model.predict(op_samples, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        
        correct = np.sum(predicted_classes == op_idx)
        print(f"\n{op_name}: {correct}/{len(op_samples)} correct predictions")
        
        for i, pred in enumerate(predictions):
            predicted_op = operator_names[np.argmax(pred)]
            confidence = np.max(pred) * 100
            print(f"  Sample {i+1}: Predicted '{predicted_op}' with {confidence:.1f}% confidence")

# Visualize some test samples
fig, axes = plt.subplots(4, 5, figsize=(12, 10))
fig.suptitle('Sample Operator Images from Test Set', fontsize=16)

for op_idx, op_name in enumerate(operator_names):
    op_samples = X_test[y_test == op_idx][:5]
    
    for i in range(min(5, len(op_samples))):
        ax = axes[op_idx, i]
        ax.imshow(op_samples[i].squeeze(), cmap='gray')
        ax.axis('off')
        
        # Make prediction
        pred = model.predict(np.expand_dims(op_samples[i], 0), verbose=0)
        predicted_op = operator_names[np.argmax(pred)]
        confidence = np.max(pred) * 100
        
        title = f'{predicted_op}\n{confidence:.1f}%'
        color = 'green' if predicted_op == op_name else 'red'
        ax.set_title(title, fontsize=10, color=color)
    
    axes[op_idx, 0].set_ylabel(f'True: {op_name}', fontsize=12, rotation=0, 
                                ha='right', va='center')

plt.tight_layout()
plt.savefig('operator_predictions_sample.png', dpi=150, bbox_inches='tight')
print("\nSample predictions saved as 'operator_predictions_sample.png'")

print("\n" + "="*50)
print("Training completed successfully!")
print("="*50)
