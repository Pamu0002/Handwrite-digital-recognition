"""
Interactive tool to collect real handwritten training data for operators
This will help create a dataset from YOUR handwriting style
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def create_training_folders():
    """Create folders for training data"""
    base_dir = "training_data"
    operators = ['plus', 'minus', 'multiply', 'divide']
    
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    
    for op in operators:
        op_dir = os.path.join(base_dir, op)
        if not os.path.exists(op_dir):
            os.makedirs(op_dir)
    
    print(f"✓ Created training folders in '{base_dir}/'")
    return base_dir

def create_sample_template():
    """Create a template image for users to fill in"""
    # Create a white canvas
    width, height = 800, 600
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    
    # Draw grid and labels
    operators = [
        ('Write 20 plus signs (+) here:', 100),
        ('Write 20 minus signs (-) here:', 200),
        ('Write 20 multiply signs (× or x) here:', 300),
        ('Write 20 divide signs (÷) here:', 400)
    ]
    
    for text, y_pos in operators:
        draw.text((50, y_pos), text, fill='black')
        # Draw boxes for writing
        for i in range(10):
            x = 50 + i * 70
            y = y_pos + 40
            draw.rectangle([x, y, x+60, y+60], outline='lightgray', width=2)
        for i in range(10):
            x = 50 + i * 70
            y = y_pos + 110
            draw.rectangle([x, y, x+60, y+60], outline='lightgray', width=2)
    
    template_path = 'operator_training_template.png'
    img.save(template_path)
    print(f"\n✓ Created template: {template_path}")
    print("\nINSTRUCTIONS:")
    print("1. Open 'operator_training_template.png'")
    print("2. Write operators in each box using a drawing program or print and scan")
    print("3. Save as 'my_operators.png'")
    print("4. Run this script again to process your samples")
    return template_path

def process_handwritten_samples(image_path, base_dir):
    """Process the handwritten samples from user's image"""
    if not os.path.exists(image_path):
        print(f"\n✗ File '{image_path}' not found!")
        print("Please create it using the template first.")
        return False
    
    # Load the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    operators = ['plus', 'minus', 'multiply', 'divide']
    y_positions = [140, 240, 340, 440]  # Approximate y positions of each operator row
    
    count = 0
    for op_idx, (operator, y_base) in enumerate(zip(operators, y_positions)):
        op_dir = os.path.join(base_dir, operator)
        
        # Extract samples from two rows
        for row in range(2):
            y = y_base + row * 70
            for col in range(10):
                x = 50 + col * 70
                
                # Extract the box region
                box = img[y:y+60, x:x+60]
                
                if box.shape[0] > 0 and box.shape[1] > 0:
                    # Preprocess
                    # Threshold
                    _, box = cv2.threshold(box, 127, 255, cv2.THRESH_BINARY_INV)
                    
                    # Find bounding box of content
                    coords = cv2.findNonZero(box)
                    if coords is not None:
                        x_min, y_min, w, h = cv2.boundingRect(coords)
                        
                        # Crop to content
                        cropped = box[y_min:y_min+h, x_min:x_min+w]
                        
                        # Add padding
                        pad = 5
                        padded = cv2.copyMakeBorder(cropped, pad, pad, pad, pad, 
                                                    cv2.BORDER_CONSTANT, value=0)
                        
                        # Resize to 28x28
                        resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
                        
                        # Save
                        filename = os.path.join(op_dir, f'{operator}_{count}.png')
                        cv2.imwrite(filename, resized)
                        count += 1
    
    print(f"\n✓ Processed {count} operator samples!")
    print(f"✓ Samples saved in '{base_dir}/' folders")
    return True

def quick_collect_from_expression_images():
    """Collect operators from expression images like '7+2', '3-1', etc."""
    print("\n" + "="*60)
    print("QUICK COLLECTION: Extract operators from expression images")
    print("="*60)
    print("\nPlace your expression images in this folder with names:")
    print("  - addition.png  (e.g., '7+2' or '2+4')")
    print("  - subtraction.png  (e.g., '3-1' or '5-2')")
    print("  - multiplication.png  (e.g., '4x2' or '3x5')")
    print("  - division.png  (e.g., '6÷2' or '8÷4')")
    print("\nThen this script will automatically extract the operators!")
    
    base_dir = create_training_folders()
    
    expressions = [
        ('addition.png', 'plus', '+'),
        ('subtraction.png', 'minus', '-'),
        ('multiplication.png', 'multiply', 'x'),
        ('division.png', 'divide', '÷')
    ]
    
    collected = 0
    for img_file, operator, symbol in expressions:
        if os.path.exists(img_file):
            print(f"\nProcessing {img_file}...")
            try:
                # Load and process
                img = Image.open(img_file).convert('L')
                img_array = np.array(img)
                
                # Threshold
                _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY_INV)
                
                # Find contours
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # Sort by x position (left to right)
                bounding_boxes = [cv2.boundingRect(c) for c in contours]
                bounding_boxes = sorted(bounding_boxes, key=lambda b: b[0])
                
                # The middle segment should be the operator
                if len(bounding_boxes) >= 3:
                    # Get the middle segment (the operator)
                    mid_idx = len(bounding_boxes) // 2
                    x, y, w, h = bounding_boxes[mid_idx]
                    
                    # Extract operator region
                    operator_img = binary[y:y+h, x:x+w]
                    
                    # Add padding
                    pad = 5
                    padded = cv2.copyMakeBorder(operator_img, pad, pad, pad, pad,
                                                cv2.BORDER_CONSTANT, value=0)
                    
                    # Resize to 28x28
                    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
                    
                    # Save
                    op_dir = os.path.join(base_dir, operator)
                    filename = os.path.join(op_dir, f'{operator}_sample.png')
                    cv2.imwrite(filename, resized)
                    
                    print(f"  ✓ Extracted '{symbol}' operator")
                    collected += 1
                else:
                    print(f"  ✗ Could not find 3 segments in {img_file}")
                    
            except Exception as e:
                print(f"  ✗ Error processing {img_file}: {e}")
        else:
            print(f"  - {img_file} not found (skipping)")
    
    if collected > 0:
        print(f"\n✓ Collected {collected} operator samples!")
        print(f"✓ Next step: Augment these samples and retrain the model")
        return True
    else:
        print("\n✗ No expression images found!")
        print("Please save images named: addition.png, subtraction.png, multiplication.png, division.png")
        return False

if __name__ == "__main__":
    print("="*60)
    print("OPERATOR TRAINING DATA COLLECTOR")
    print("="*60)
    
    print("\nChoose an option:")
    print("1. Quick collect from expression images (RECOMMENDED)")
    print("2. Create template for manual collection")
    print("3. Process filled template")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == '1':
        success = quick_collect_from_expression_images()
        if success:
            print("\n" + "="*60)
            print("Next: Run the training script to use these samples!")
            print("="*60)
    
    elif choice == '2':
        base_dir = create_training_folders()
        create_sample_template()
        print("\nNext steps:")
        print("1. Open and fill 'operator_training_template.png'")
        print("2. Save as 'my_operators.png'")
        print("3. Run this script again and choose option 3")
    
    elif choice == '3':
        base_dir = create_training_folders()
        success = process_handwritten_samples('my_operators.png', base_dir)
        if success:
            print("\n" + "="*60)
            print("Ready to train! Run 'python train_with_real_data.py'")
            print("="*60)
    
    else:
        print("Invalid choice!")
