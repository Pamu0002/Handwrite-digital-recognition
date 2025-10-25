"""
Debug utility to visualize how the system processes a math expression image
"""
import numpy as np
import cv2
from PIL import Image
import sys

def debug_math_expression(image_path):
    """Debug and visualize math expression processing"""
    
    print("="*70)
    print(f"Debugging: {image_path}")
    print("="*70)
    
    # Load image
    image = Image.open(image_path)
    img_array = np.array(image.convert('L'))
    
    print(f"\n1. Original image shape: {img_array.shape}")
    print(f"   Mean pixel value: {np.mean(img_array):.1f} (should be >127 for white background)")
    
    # Invert if needed
    if np.mean(img_array) < 127:
        print("   → Inverting image (black background detected)")
        img_array = 255 - img_array
    else:
        print("   → No inversion needed (white background)")
    
    # Apply thresholding
    _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY_INV)
    print(f"\n2. After thresholding:")
    print(f"   Non-zero pixels: {np.count_nonzero(binary)}")
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\n3. Contours found: {len(contours)}")
    
    # Get bounding boxes
    bounding_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 10 and h > 10:
            bounding_boxes.append((x, y, w, h))
    
    # Sort by x-coordinate
    bounding_boxes = sorted(bounding_boxes, key=lambda b: b[0])
    
    print(f"\n4. Valid segments after filtering: {len(bounding_boxes)}")
    
    if len(bounding_boxes) == 0:
        print("\n❌ ERROR: No characters detected!")
        print("   Suggestions:")
        print("   - Ensure characters are visible and clear")
        print("   - Check image has good contrast")
        print("   - Make sure characters are not too small")
        return
    
    print("\n5. Segment analysis (left to right):")
    print("-" * 70)
    
    for i, (x, y, w, h) in enumerate(bounding_boxes):
        aspect_ratio = w / h if h > 0 else 1
        area = w * h
        
        # Determine likely type
        likely_type = "DIGIT"
        if aspect_ratio > 1.3:
            likely_type = "MINUS?"
        elif 0.8 < aspect_ratio < 1.2:
            likely_type = "PLUS/X/DIV?"
        elif aspect_ratio < 0.8:
            likely_type = "DIGIT"
        
        print(f"   Segment {i+1}:")
        print(f"      Position: x={x}, y={y}")
        print(f"      Size: {w}x{h} (area={area})")
        print(f"      Aspect ratio: {aspect_ratio:.2f}")
        print(f"      Likely type: {likely_type}")
        
        # Extract and analyze the character
        padding = 5
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(img_array.shape[1], x + w + padding)
        y_end = min(img_array.shape[0], y + h + padding)
        
        char_img = img_array[y_start:y_end, x_start:x_end]
        ink_pixels = np.sum(char_img < 127)
        total_pixels = char_img.shape[0] * char_img.shape[1]
        ink_ratio = ink_pixels / total_pixels if total_pixels > 0 else 0
        
        print(f"      Ink ratio: {ink_ratio:.2%}")
        
        # Save segment for inspection
        segment_filename = f"debug_segment_{i+1}.png"
        cv2.imwrite(segment_filename, char_img)
        print(f"      Saved as: {segment_filename}")
        print()
    
    print("="*70)
    print("Debug complete!")
    print("="*70)
    
    print("\n📋 Summary:")
    print(f"   • Total segments: {len(bounding_boxes)}")
    print(f"   • Expected format: [digit] [operator] [digit]")
    print(f"   • Segments saved as: debug_segment_*.png")
    print("\n💡 Next steps:")
    print("   1. Check the saved segment images")
    print("   2. Verify each segment looks correct")
    print("   3. If operator looks like a digit, retrain the model")
    print("   4. If segmentation is wrong, adjust image spacing/quality")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_math_image.py <image_path>")
        print("\nExample:")
        print("  python debug_math_image.py test_images/addition.png")
        print("  python debug_math_image.py my_handwritten_math.jpg")
    else:
        image_path = sys.argv[1]
        try:
            debug_math_expression(image_path)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
