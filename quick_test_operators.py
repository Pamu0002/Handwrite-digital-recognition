"""
Quick test to verify operator recognition after retraining
"""
import numpy as np
from tensorflow import keras
import cv2

# Load the operator model
print("Loading operator model...")
operator_model = keras.models.load_model('operator_model.h5')
print("Model loaded!")

# Test function
def test_operator_image(img_array, true_operator):
    """Test a single operator image"""
    # Normalize
    img_normalized = img_array.astype('float32') / 255.0
    img_normalized = np.expand_dims(img_normalized, axis=0)
    img_normalized = np.expand_dims(img_normalized, axis=-1)
    
    # Predict
    pred = operator_model.predict(img_normalized, verbose=0)
    operator_map = {0: '+', 1: '-', 2: 'x', 3: '÷'}
    predicted = operator_map[int(np.argmax(pred))]
    confidence = float(np.max(pred)) * 100
    
    status = "✓" if predicted == true_operator else "✗"
    print(f"{status} True: {true_operator} | Predicted: {predicted} | Confidence: {confidence:.1f}%")
    
    return predicted == true_operator

# Create simple test images
def create_simple_plus():
    img = np.ones((28, 28), dtype=np.uint8) * 255
    cv2.line(img, (8, 14), (20, 14), 0, 3)  # horizontal
    cv2.line(img, (14, 8), (14, 20), 0, 3)  # vertical
    return img

def create_simple_minus():
    img = np.ones((28, 28), dtype=np.uint8) * 255
    cv2.line(img, (8, 14), (20, 14), 0, 3)  # horizontal
    return img

def create_simple_multiply():
    img = np.ones((28, 28), dtype=np.uint8) * 255
    cv2.line(img, (9, 9), (19, 19), 0, 3)  # diagonal 1
    cv2.line(img, (19, 9), (9, 19), 0, 3)  # diagonal 2
    return img

def create_simple_divide():
    img = np.ones((28, 28), dtype=np.uint8) * 255
    cv2.line(img, (8, 14), (20, 14), 0, 3)  # horizontal
    cv2.circle(img, (14, 8), 2, 0, -1)  # top dot
    cv2.circle(img, (14, 20), 2, 0, -1)  # bottom dot
    return img

# Run tests
print("\n" + "="*50)
print("Testing Operator Recognition")
print("="*50 + "\n")

tests_passed = 0
total_tests = 0

# Test each operator 3 times
for i in range(3):
    print(f"\nTest Round {i+1}:")
    
    total_tests += 1
    if test_operator_image(create_simple_plus(), '+'):
        tests_passed += 1
    
    total_tests += 1
    if test_operator_image(create_simple_minus(), '-'):
        tests_passed += 1
    
    total_tests += 1
    if test_operator_image(create_simple_multiply(), 'x'):
        tests_passed += 1
    
    total_tests += 1
    if test_operator_image(create_simple_divide(), '÷'):
        tests_passed += 1

print("\n" + "="*50)
print(f"Results: {tests_passed}/{total_tests} tests passed")
print(f"Accuracy: {(tests_passed/total_tests)*100:.1f}%")
print("="*50)

if tests_passed == total_tests:
    print("\n✓ All tests passed! Model is working correctly.")
else:
    print(f"\n⚠ {total_tests - tests_passed} tests failed. Model may need more training.")
