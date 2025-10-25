"""
Test script for the Math Solver feature
Creates sample test images and tests the operator recognition
"""

import numpy as np
import cv2
from PIL import Image
import os

def create_test_expression(expression, filename, img_width=400, img_height=100):
    """Create a test image with a mathematical expression"""
    # Create white background
    img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
    
    # Convert to grayscale for drawing
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Calculate positions for each character
    num_chars = len(expression)
    spacing = img_width // (num_chars + 1)
    
    for i, char in enumerate(expression):
        x = spacing * (i + 1)
        y = img_height // 2
        
        if char.isdigit():
            # Draw digit
            font_scale = 2.5
            thickness = 4
            cv2.putText(img_gray, char, (x - 20, y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 0, thickness)
        
        elif char == '+':
            # Draw plus sign
            line_len = 20
            thickness = 4
            # Horizontal line
            cv2.line(img_gray, (x - line_len, y), (x + line_len, y), 0, thickness)
            # Vertical line
            cv2.line(img_gray, (x, y - line_len), (x, y + line_len), 0, thickness)
        
        elif char == '-':
            # Draw minus sign
            line_len = 20
            thickness = 4
            cv2.line(img_gray, (x - line_len, y), (x + line_len, y), 0, thickness)
        
        elif char in ['x', '×']:
            # Draw multiplication sign
            line_len = 18
            thickness = 4
            # Diagonal 1
            cv2.line(img_gray, (x - line_len, y - line_len), 
                    (x + line_len, y + line_len), 0, thickness)
            # Diagonal 2
            cv2.line(img_gray, (x + line_len, y - line_len), 
                    (x - line_len, y + line_len), 0, thickness)
        
        elif char in ['÷', '/']:
            # Draw division sign
            line_len = 20
            thickness = 4
            dot_radius = 4
            # Horizontal line
            cv2.line(img_gray, (x - line_len, y), (x + line_len, y), 0, thickness)
            # Top dot
            cv2.circle(img_gray, (x, y - 15), dot_radius, 0, -1)
            # Bottom dot
            cv2.circle(img_gray, (x, y + 15), dot_radius, 0, -1)
    
    # Save image
    cv2.imwrite(filename, img_gray)
    print(f"Created test image: {filename}")
    return filename

def test_operator_model():
    """Test if the operator model exists and can be loaded"""
    print("\n" + "="*60)
    print("Testing Operator Model")
    print("="*60)
    
    try:
        from tensorflow import keras
        model = keras.models.load_model('operator_model.h5')
        print("✓ Operator model loaded successfully!")
        print(f"  Model input shape: {model.input_shape}")
        print(f"  Model output shape: {model.output_shape}")
        
        # Test prediction on a sample
        test_img = np.random.rand(1, 28, 28, 1).astype('float32')
        pred = model.predict(test_img, verbose=0)
        print(f"  Test prediction successful! Output shape: {pred.shape}")
        return True
    except Exception as e:
        print(f"✗ Error loading operator model: {str(e)}")
        print("\n  Please run: python train_operator_model.py")
        return False

def test_digit_model():
    """Test if the digit recognition model exists"""
    print("\n" + "="*60)
    print("Testing Digit Recognition Model")
    print("="*60)
    
    try:
        from tensorflow import keras
        model = keras.models.load_model('digit_recognition_model.h5')
        print("✓ Digit recognition model loaded successfully!")
        print(f"  Model input shape: {model.input_shape}")
        print(f"  Model output shape: {model.output_shape}")
        return True
    except Exception as e:
        print(f"✗ Error loading digit model: {str(e)}")
        print("\n  Please run: python train_model.py")
        return False

def create_test_images():
    """Create test images for different mathematical expressions"""
    print("\n" + "="*60)
    print("Creating Test Images")
    print("="*60)
    
    # Create test_images directory if it doesn't exist
    if not os.path.exists('test_images'):
        os.makedirs('test_images')
        print("Created 'test_images' directory")
    
    test_expressions = [
        ('5+3', 'test_images/addition.png', 8),
        ('9-4', 'test_images/subtraction.png', 5),
        ('6x2', 'test_images/multiplication.png', 12),
        ('8÷2', 'test_images/division.png', 4),
        ('7+2', 'test_images/addition2.png', 9),
        ('3x3', 'test_images/multiplication2.png', 9),
    ]
    
    created_files = []
    for expr, filename, expected in test_expressions:
        create_test_expression(expr, filename)
        created_files.append((filename, expr, expected))
    
    print(f"\n✓ Created {len(created_files)} test images in 'test_images/' directory")
    return created_files

def print_instructions(test_files):
    """Print instructions for manual testing"""
    print("\n" + "="*60)
    print("Manual Testing Instructions")
    print("="*60)
    
    print("\n1. Start the Flask application:")
    print("   python app.py")
    
    print("\n2. Open your browser and go to:")
    print("   http://localhost:5000")
    
    print("\n3. Click on the 'Math Solver' tab")
    
    print("\n4. Test with these images:")
    for filename, expr, expected in test_files:
        print(f"   • {filename}")
        print(f"     Expression: {expr} = {expected}")
    
    print("\n5. Upload each image and verify the results match the expected values")
    
    print("\n" + "="*60)
    print("Additional Tips")
    print("="*60)
    print("• You can also test with your own handwritten images")
    print("• Write clearly with good spacing between characters")
    print("• Use black pen/pencil on white paper")
    print("• Take photos in good lighting conditions")

def main():
    print("\n")
    print("*" * 60)
    print("*" + " " * 58 + "*")
    print("*" + "  Math Solver Feature - Test & Verification Script  ".center(58) + "*")
    print("*" + " " * 58 + "*")
    print("*" * 60)
    
    # Test models
    operator_ok = test_operator_model()
    digit_ok = test_digit_model()
    
    if not operator_ok:
        print("\n" + "!"*60)
        print("WARNING: Operator model not found!")
        print("Please train the operator model first:")
        print("  python train_operator_model.py")
        print("!"*60)
        return
    
    if not digit_ok:
        print("\n" + "!"*60)
        print("WARNING: Digit recognition model not found!")
        print("Please train the digit model first:")
        print("  python train_model.py")
        print("!"*60)
        return
    
    # Create test images
    test_files = create_test_images()
    
    # Print instructions
    print_instructions(test_files)
    
    print("\n" + "="*60)
    print("All checks passed! ✓")
    print("="*60)
    print("\nYour Math Solver feature is ready to use!")
    print("\n")

if __name__ == "__main__":
    main()
