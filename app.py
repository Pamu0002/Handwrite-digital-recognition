from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import io
import cv2

app = Flask(__name__)

# Load the trained models
print("Loading digit recognition model...")
model = keras.models.load_model('digit_recognition_model.h5')
print("Digit model loaded successfully!")

# Load operator recognition model
try:
    print("Loading operator recognition model...")
    operator_model = keras.models.load_model('operator_model.h5')
    print("Operator model loaded successfully!")
    OPERATOR_MODEL_AVAILABLE = True
except:
    print("Warning: Operator model not found. Using shape-based detection.")
    operator_model = None
    OPERATOR_MODEL_AVAILABLE = False

def preprocess_image(image):
    """Preprocess uploaded image for prediction"""
    # Convert to grayscale
    img = image.convert('L')
    
    # Resize to 28x28
    img = img.resize((28, 28))
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Invert colors if needed (MNIST has white digits on black background)
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
    
    # Normalize
    img_array = img_array.astype('float32') / 255.0
    
    # Reshape for model
    img_array = np.expand_dims(img_array, axis=0)
    img_array = np.expand_dims(img_array, axis=-1)
    
    return img_array

def segment_math_expression(image):
    """Segment math expression image into individual characters"""
    # Convert PIL to numpy array
    img_array = np.array(image.convert('L'))
    
    # Invert if needed (we want black text on white background for processing)
    if np.mean(img_array) < 127:
        img_array = 255 - img_array
    
    # Apply thresholding
    _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Get bounding boxes and sort by x-coordinate (left to right)
    bounding_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        # SMART filtering: Handle division symbol dots and other operators
        if ((w >= 8 and h >= 8) or  # Normal size digits
            (w >= 15 and h >= 3) or  # Horizontal operators like minus (-)
            (w >= 3 and h >= 15) or  # Vertical operators like plus (+)
            (area >= 50)):           # Any decent-sized shape
            bounding_boxes.append((x, y, w, h))
            print(f"[SEGMENT] Accepted contour: x={x}, y={y}, w={w}, h={h}, area={area}")
        elif area >= 20 and area <= 120:  # Small dots (division symbol ÷)
            bounding_boxes.append((x, y, w, h))
            print(f"[SEGMENT] Accepted DOT: x={x}, y={y}, w={w}, h={h}, area={area}")
    
    # Sort by x-coordinate
    bounding_boxes = sorted(bounding_boxes, key=lambda b: b[0])
    
    # MERGE DIVISION SYMBOL COMPONENTS (÷) - dots and line close together
    merged_boxes = []
    i = 0
    while i < len(bounding_boxes):
        current_box = bounding_boxes[i]
        x, y, w, h = current_box
        
        # Look for division pattern: ANY 3 close components that could form ÷
        if i + 2 < len(bounding_boxes):
            box1 = bounding_boxes[i]
            box2 = bounding_boxes[i + 1] 
            box3 = bounding_boxes[i + 2]
            
            # Check if these three boxes form a division symbol (÷)
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2  
            x3, y3, w3, h3 = box3
            
            # Division pattern: flexible detection for ÷ symbol
            areas = [w1*h1, w2*h2, w3*h3]
            sorted_areas = sorted(areas)
            
            # VERY flexible division detection
            horizontal_overlap = not (x1 + w1 < x2 or x2 + w2 < x1 or x1 + w1 < x3 or x3 + w3 < x1 or x2 + w2 < x3 or x3 + w3 < x2)
            total_width = max(x1 + w1, x2 + w2, x3 + w3) - min(x1, x2, x3)
            
            # Look for: overlapping horizontal components that could be division symbol
            if (total_width < 60 and  # Not too spread out
                sorted_areas[0] < 200 and sorted_areas[1] < 200 and  # Two small components
                horizontal_overlap):  # Components overlap horizontally
                # Merge into single division symbol
                min_x = min(x1, x2, x3)
                min_y = min(y1, y2, y3)
                max_x = max(x1 + w1, x2 + w2, x3 + w3)
                max_y = max(y1 + h1, y2 + h2, y3 + h3)
                merged_w = max_x - min_x
                merged_h = max_y - min_y
                
                merged_boxes.append((min_x, min_y, merged_w, merged_h))
                print(f"[MERGE] Division symbol: x={min_x}, y={min_y}, w={merged_w}, h={merged_h}")
                i += 3  # Skip the merged components
                continue
        
        # Also check for 2-component division (line + dot)
        if i + 1 < len(bounding_boxes):
            box1 = bounding_boxes[i]
            box2 = bounding_boxes[i + 1]
            
            x1, y1, w1, h1 = box1
            x2, y2, w2, h2 = box2
            
            # Check if this could be part of a division symbol (line + dot)
            if (abs(x1 - x2) < 30 and  # Close horizontally
                ((w1 > 20 and h1 < 10 and w2*h2 < 100) or  # horizontal line + small dot
                 (w2 > 20 and h2 < 10 and w1*h1 < 100))):  # small dot + horizontal line
                # Merge these two
                min_x = min(x1, x2)
                min_y = min(y1, y2)
                max_x = max(x1 + w1, x2 + w2)
                max_y = max(y1 + h1, y2 + h2)
                merged_w = max_x - min_x
                merged_h = max_y - min_y
                
                merged_boxes.append((min_x, min_y, merged_w, merged_h))
                print(f"[MERGE] Division part: x={min_x}, y={min_y}, w={merged_w}, h={merged_h}")
                i += 2
                continue
        
        merged_boxes.append(current_box)
        i += 1
    
    bounding_boxes = merged_boxes
    
    # Calculate median height and width to distinguish digits from operators
    if len(bounding_boxes) > 0:
        heights = [h for (x, y, w, h) in bounding_boxes]
        widths = [w for (x, y, w, h) in bounding_boxes]
        median_height = np.median(heights)
        median_width = np.median(widths)
    else:
        median_height = 0
        median_width = 0
    
    # Extract individual characters
    segments = []
    for (x, y, w, h) in bounding_boxes:
        # Add some padding
        padding = 5
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(img_array.shape[1], x + w + padding)
        y_end = min(img_array.shape[0], y + h + padding)
        
        char_img = img_array[y_start:y_end, x_start:x_end]
        
        # Determine if likely an operator based on size
        is_likely_operator = False
        if median_height > 0:
            height_ratio = h / median_height
            width_ratio = w / median_width if median_width > 0 else 1
            aspect_ratio = w / h if h > 0 else 1
            
            # Operators are usually smaller, thinner, or have different proportions
            # Be VERY aggressive in flagging potential operators
            if (height_ratio < 0.8 or  # Shorter than most digits
                width_ratio < 0.6 or   # Narrower than most digits
                aspect_ratio > 1.3 or  # Wider than tall (like minus sign)
                (h < median_height * 0.85 and w < median_width * 0.85)):  # Smaller overall
                is_likely_operator = True
        
        segments.append({
            'image': char_img,
            'position': x,
            'box': (x, y, w, h),
            'is_likely_operator': is_likely_operator,
            'aspect_ratio': w / h if h > 0 else 1
        })
    
    return segments

def classify_character(char_img, segment_info=None):
    """Classify character - SIMPLE POSITION-BASED APPROACH"""
    # Get position info from segment_info
    position = segment_info.get('position', 0) if segment_info else 0
    
    # Resize to 28x28 for digit model
    char_pil = Image.fromarray(char_img)
    char_pil = char_pil.resize((28, 28))
    char_array = np.array(char_pil)
    
    # Invert for MNIST (white digits on black)
    char_array_digit = 255 - char_array
    char_array_digit = char_array_digit.astype('float32') / 255.0
    char_array_digit = np.expand_dims(char_array_digit, axis=0)
    char_array_digit = np.expand_dims(char_array_digit, axis=-1)
    
    # Get digit prediction
    digit_pred = model.predict(char_array_digit, verbose=0)
    digit_confidence = float(np.max(digit_pred)) * 100
    predicted_digit = int(np.argmax(digit_pred))
    
    print(f"[CLASSIFY] Position: {position}, Digit: {predicted_digit} ({digit_confidence:.2f}%)")
    
    return {
        'is_digit': True,
        'value': str(predicted_digit),
        'confidence': digit_confidence,
        'is_operator': False,
        'method': 'digit_model',
        'position': position
    }

def detect_operator_by_shape_enhanced(char_img, segment_info=None):
    """Enhanced shape-based operator detection - NO MODEL NEEDED"""
    height, width = char_img.shape
    
    if height == 0 or width == 0:
        return None
    
    aspect_ratio = width / height
    total_pixels = height * width
    ink_pixels = np.sum(char_img > 100)
    ink_ratio = ink_pixels / total_pixels if total_pixels > 0 else 0
    
    print(f"[SHAPE] Analyzing: size={width}x{height}, aspect={aspect_ratio:.2f}, ink_ratio={ink_ratio:.2f}")
    
    # PLUS SIGN (+) - Cross pattern
    # Relaxed ink_ratio to handle thick/bold plus signs
    if 0.4 < aspect_ratio < 2.0 and 0.05 < ink_ratio < 0.95:
        center_h = height // 2
        center_w = width // 2
        
        # Check horizontal line (wider band)
        h_band = max(3, height // 8)
        h_line = char_img[max(0,center_h-h_band):min(height,center_h+h_band), :]
        h_ink = np.sum(h_line > 100) / h_line.size if h_line.size > 0 else 0
        
        # Check vertical line (wider band)
        v_band = max(3, width // 8)
        v_line = char_img[:, max(0,center_w-v_band):min(width,center_w+v_band)]
        v_ink = np.sum(v_line > 100) / v_line.size if v_line.size > 0 else 0
        
        print(f"[SHAPE] Plus check: h_ink={h_ink:.2f}, v_ink={v_ink:.2f}")
        
        # Both horizontal and vertical lines present
        if h_ink > 0.15 and v_ink > 0.15:
            # Check corners are empty (distinguish from 4, 8, etc.)
            corner_size = max(3, min(height, width) // 4)
            corners_ink = (np.sum(char_img[0:corner_size, 0:corner_size] > 100) +
                          np.sum(char_img[0:corner_size, -corner_size:] > 100) +
                          np.sum(char_img[-corner_size:, 0:corner_size] > 100) +
                          np.sum(char_img[-corner_size:, -corner_size:] > 100))
            corner_ratio = corners_ink / (4 * corner_size * corner_size)
            
            print(f"[SHAPE] Plus corner_ratio={corner_ratio:.2f}")
            
            # If we have strong horizontal AND vertical lines, it's likely a plus
            # Even if corners aren't perfectly empty (thick pen strokes)
            if h_ink > 0.3 and v_ink > 0.3:  # Strong cross pattern
                return '+'
            elif corner_ratio < 0.7:  # Or corners mostly empty
                return '+'
    
    # MINUS SIGN (-) - Horizontal line
    if aspect_ratio > 1.2 and 0.04 < ink_ratio < 0.95:
        # Check if ink is in middle horizontal band
        middle_band = char_img[height//3:2*height//3, :]
        middle_ink = np.sum(middle_band > 100)
        middle_ratio = middle_ink / ink_pixels if ink_pixels > 0 else 0
        
        print(f"[SHAPE] Minus check: middle_ratio={middle_ratio:.2f}")
        
        if middle_ratio > 0.45:  # Lowered from 0.55
            return '-'
    
    # MULTIPLICATION (x) - Diagonal cross
    # Must have BOTH diagonals AND relatively empty center horizontal/vertical bands
    if 0.5 < aspect_ratio < 1.8 and 0.05 < ink_ratio < 0.95:
        # Sample diagonals
        diag1 = diag2 = 0
        samples = min(height, width)
        for i in range(samples):
            y = int(i * height / samples)
            x1 = int(i * width / samples)
            x2 = int((samples - i - 1) * width / samples)
            if y < height and x1 < width and char_img[y, x1] > 100:
                diag1 += 1
            if y < height and x2 < width and char_img[y, x2] > 100:
                diag2 += 1
        
        diag1_ratio = diag1 / samples
        diag2_ratio = diag2 / samples
        
        # Check that horizontal/vertical bands are relatively empty (not a plus sign)
        center_h = height // 2
        center_w = width // 2
        h_band = max(2, height // 10)
        v_band = max(2, width // 10)
        h_line = char_img[max(0,center_h-h_band):min(height,center_h+h_band), :]
        v_line = char_img[:, max(0,center_w-v_band):min(width,center_w+v_band)]
        h_ink = np.sum(h_line > 100) / h_line.size if h_line.size > 0 else 0
        v_ink = np.sum(v_line > 100) / v_line.size if v_line.size > 0 else 0
        
        print(f"[SHAPE] Multiply check: diag1={diag1_ratio:.2f}, diag2={diag2_ratio:.2f}, h_ink={h_ink:.2f}, v_ink={v_ink:.2f}")
        
        # Must have strong diagonals AND weak horizontal/vertical (to distinguish from +)
        if diag1_ratio > 0.3 and diag2_ratio > 0.3 and h_ink < 0.5 and v_ink < 0.5:
            return 'x'
    
    # DIVISION (÷) - Horizontal line with dots
    if 0.5 < aspect_ratio < 1.8 and 0.06 < ink_ratio < 0.95:
        top = char_img[0:height//3, :]
        middle = char_img[height//3:2*height//3, :]
        bottom = char_img[2*height//3:, :]
        
        top_ink = np.sum(top > 100)
        middle_ink = np.sum(middle > 100)
        bottom_ink = np.sum(bottom > 100)
        
        print(f"[SHAPE] Divide check: top={top_ink}, mid={middle_ink}, bot={bottom_ink}")
        
        if middle_ink > top_ink and middle_ink > bottom_ink and top_ink > 0 and bottom_ink > 0:
            return '÷'
    
    return None
    
    # If we have operator model, compare confidences
    if OPERATOR_MODEL_AVAILABLE:
        # If operator had decent confidence (40-70%), compare with digit confidence
        operator_pred_again = operator_model.predict(char_array_normalized, verbose=0)
        operator_confidence_again = float(np.max(operator_pred_again)) * 100
        
        # If operator confidence is competitive with digit confidence, choose operator
        # Relax comparison a bit so operators aren't overwhelmed by digit model scores
        comp_threshold = 0.6
        if operator_confidence_again > 45 and operator_confidence_again > (digit_confidence * comp_threshold):
            operator_map = {0: '+', 1: '-', 2: 'x', 3: '÷'}
            predicted_operator = operator_map[int(np.argmax(operator_pred_again))]
            
            return {
                'is_digit': False,
                'value': predicted_operator,
                'confidence': operator_confidence_again,
                'is_operator': True,
                'method': 'model_comparison'
            }
    
    # Otherwise, return as digit
    return {
        'is_digit': True,
        'value': str(predicted_digit),
        'confidence': digit_confidence,
        'is_operator': False,
        'method': 'digit_model'
    }

def detect_operator(char_img):
    """Detect mathematical operators using shape analysis"""
    height, width = char_img.shape
    
    if height == 0 or width == 0:
        return None
    
    aspect_ratio = width / height
    
    # Calculate non-zero pixels (ink pixels)
    total_pixels = height * width
    ink_pixels = np.sum(char_img > 100)
    ink_ratio = ink_pixels / total_pixels if total_pixels > 0 else 0
    
    # Plus sign detection (+)
    # Plus has roughly equal width and height, cross pattern in center
    if 0.6 < aspect_ratio < 1.4 and 0.15 < ink_ratio < 0.4:
        # Check for horizontal and vertical lines
        center_h = height // 2
        center_w = width // 2
        
        # Check horizontal line through center
        h_line = char_img[center_h-2:center_h+2, :]
        h_ink = np.sum(h_line > 100) / (4 * width) if width > 0 else 0
        
        # Check vertical line through center
        v_line = char_img[:, center_w-2:center_w+2]
        v_ink = np.sum(v_line > 100) / (height * 4) if height > 0 else 0
        
        if h_ink > 0.4 and v_ink > 0.4:
            return '+'
    
    # Minus sign detection (-)
    # Minus is typically horizontal, wide and short
    if aspect_ratio > 1.5 and 0.1 < ink_ratio < 0.3:
        # Check if ink is mostly in the middle horizontal band
        middle_band = char_img[height//3:2*height//3, :]
        middle_ink = np.sum(middle_band > 100)
        if middle_ink / ink_pixels > 0.7 if ink_pixels > 0 else False:
            return '-'
    
    # Multiplication sign detection (x or ×)
    # X shape with diagonal lines
    if 0.6 < aspect_ratio < 1.4 and 0.15 < ink_ratio < 0.4:
        # Check diagonal patterns
        diag1_count = 0
        diag2_count = 0
        
        for i in range(min(height, width)):
            # Main diagonal (top-left to bottom-right)
            if i < height and i < width:
                if char_img[i, i] > 100:
                    diag1_count += 1
            
            # Anti-diagonal (top-right to bottom-left)
            if i < height and (width - 1 - i) >= 0:
                if char_img[i, width - 1 - i] > 100:
                    diag2_count += 1
        
        diag_threshold = min(height, width) * 0.3
        if diag1_count > diag_threshold and diag2_count > diag_threshold:
            return 'x'
    
    # Division sign detection (÷)
    # Usually has a horizontal line with dots above and below
    if 0.6 < aspect_ratio < 1.4 and 0.15 < ink_ratio < 0.35:
        top_third = char_img[0:height//3, :]
        middle_third = char_img[height//3:2*height//3, :]
        bottom_third = char_img[2*height//3:, :]
        
        top_ink = np.sum(top_third > 100)
        middle_ink = np.sum(middle_third > 100)
        bottom_ink = np.sum(bottom_third > 100)
        
        # Division has ink in top, middle, and bottom
        if top_ink > 0 and middle_ink > top_ink and bottom_ink > 0:
            return '÷'
    
    return None

def analyze_operator_image(image, digit_prediction, base_operator):
    """Analyze operator image to determine actual operation"""
    try:
        # Convert to numpy array if needed
        if hasattr(image, 'convert'):
            img_array = np.array(image.convert('L'))
        else:
            img_array = np.array(image)
        
        # Normalize to binary
        binary = (img_array < 128).astype(np.uint8)
        height, width = binary.shape
        
        # SPECIAL CASE: If base_operator is ÷ (from mapping), this is likely a merged division symbol
        if base_operator == '÷':
            print(f"[DIVISION] Base operator is ÷, forcing division detection")
            return '÷'
        
        # Calculate ink distribution
        total_ink = np.sum(binary)
        if total_ink == 0:
            return base_operator
            
        # Analyze different regions
        top_half = binary[:height//2, :]
        bottom_half = binary[height//2:, :]
        left_half = binary[:, :width//2]
        right_half = binary[:, width//2:]
        
        top_ink = np.sum(top_half) / total_ink
        bottom_ink = np.sum(bottom_half) / total_ink
        left_ink = np.sum(left_half) / total_ink
        right_ink = np.sum(right_half) / total_ink
        
        # Horizontal and vertical center lines
        h_center = binary[height//2-2:height//2+3, :]  # Horizontal center strip
        v_center = binary[:, width//2-2:width//2+3]    # Vertical center strip
        
        h_center_ink = np.sum(h_center) / max(total_ink, 1)
        v_center_ink = np.sum(v_center) / max(total_ink, 1)
        
        print(f"[ANALYZE] Digit: {digit_prediction}, Base: {base_operator}")
        print(f"[ANALYZE] H_center: {h_center_ink:.2f}, V_center: {v_center_ink:.2f}")
        print(f"[ANALYZE] Top: {top_ink:.2f}, Bottom: {bottom_ink:.2f}, Left: {left_ink:.2f}, Right: {right_ink:.2f}")
        
        # ENHANCED DECISION LOGIC based on visual patterns
        
        # PLUS (+): Strong horizontal AND vertical lines through center
        if h_center_ink > 0.25 and v_center_ink > 0.25:
            return '+'
            
        # MINUS (-): Strong horizontal line, weak vertical, horizontal dominance
        elif (h_center_ink > 0.35 and v_center_ink < 0.25) or (h_center_ink > 0.8):
            return '-'
            
        # DIVIDE (÷): Characteristic pattern - horizontal line with dots above/below
        elif (top_ink > 0.2 and bottom_ink > 0.2 and 
              h_center_ink > 0.1 and v_center_ink < 0.5 and
              (height > width * 0.6 or width > height * 1.2)):  # Division symbol is taller OR wider
            return '÷'
            
        # MULTIPLY (×): Diagonal pattern, balanced quadrants, no strong center lines
        elif (top_ink > 0.25 and bottom_ink > 0.25 and 
              left_ink > 0.25 and right_ink > 0.25 and
              h_center_ink < 0.4 and v_center_ink < 0.4):
            return '×'
            
        # Fallback to digit-based heuristics with visual context
        elif digit_prediction in ['1', '4', '7'] and h_center_ink > 0.15:
            return '+'
        elif digit_prediction in ['0', '6', '-'] and h_center_ink > 0.3:
            return '-'
        elif digit_prediction in ['x', 'X', '*', '4', '8'] and top_ink > 0.2 and bottom_ink > 0.2:
            return '×'
        elif digit_prediction in ['/', '0', '8', '9'] and (top_ink > 0.2 or bottom_ink > 0.2):
            return '÷'
        else:
            return base_operator
            
    except Exception as e:
        print(f"[ANALYZE] Error: {e}, using base operator: {base_operator}")
        return base_operator

def detect_operator_simple(segments):
    """SMART MATH EXPRESSION DETECTION - Position-based operator identification"""
    if len(segments) == 0:
        return []
    
    # Sort segments by x position (left to right)
    sorted_segments = sorted(segments, key=lambda s: s['position'])
    
    expression_parts = []
    
    for i, seg in enumerate(sorted_segments):
        char_result = classify_character(seg['image'], segment_info=seg)
        
        # CORE LOGIC: For 3-segment expressions, middle segment is likely the operator
        if len(sorted_segments) == 3 and i == 1:  # Middle segment
            # Check if this looks like an operator by analyzing the digit predictions
            digit_value = char_result['value']
            digit_conf = char_result['confidence']
            
            # Enhanced operator mapping - covers ALL common misclassifications
            operator_map = {
                # PLUS (+) - commonly misclassified digits
                '1': '+',  # Thin vertical line often seen as 1
                '4': '+',  # Plus sign often seen as 4
                
                # MINUS (-) - commonly misclassified digits  
                '-': '-',  # Already correct hyphen
                '—': '-',  # Em dash to minus
                '–': '-',  # En dash to minus
                '0': '-',  # Horizontal line might be seen as 0
                '6': '-',  # Curved line might be seen as 6
                
                # MULTIPLY (×) - commonly misclassified digits
                'x': '×',  # Lowercase x to proper multiply symbol
                'X': '×',  # Uppercase X to proper multiply symbol
                '×': '×',  # Already correct
                '*': '×',  # Asterisk to multiply
                
                # DIVIDE (÷) - commonly misclassified digits (PRIORITY FOR MERGED SYMBOLS)
                '÷': '÷',  # Already correct
                '7': '÷',  # Merged division symbol often seen as 7
                '8': '÷',  # Oval with dots might be seen as 8
                '9': '÷',  # Oval shape might be seen as 9
                '/': '÷',  # Forward slash to divide
                '\\': '÷'  # Backslash to divide
            }
            
            # ENHANCED OPERATOR DETECTION with image analysis
            if digit_value in operator_map:
                # Get the base mapping
                base_operator = operator_map[digit_value]
                
                # Analyze image to make smarter operator choice
                final_operator = analyze_operator_image(seg['image'], digit_value, base_operator)
                
                print(f"[SMART] Middle segment '{digit_value}' → operator '{final_operator}' (base: {base_operator})")
                
                char_result = {
                    'is_digit': False,
                    'value': final_operator,
                    'confidence': 90.0,  # Higher confidence with image analysis
                    'is_operator': True,
                    'method': 'smart_visual',
                    'original_digit': digit_value,
                    'base_mapping': base_operator
                }
        
        expression_parts.append(char_result)
    
    return expression_parts

def parse_and_solve(expression_parts):
    """Parse expression and solve"""
    # Build expression string
    expression_str = ''.join([part['value'] for part in expression_parts])
    
    # Validate expression has both digits and operators
    if not expression_str:
        return {
            'expression': '',
            'result': None,
            'success': False,
            'error': 'Empty expression detected'
        }
    
    # Check if expression has at least one operator
    has_operator = any(op in expression_str for op in ['+', '-', 'x', '×', '÷'])
    if not has_operator:
        return {
            'expression': expression_str,
            'result': None,
            'success': False,
            'error': 'No operator detected in expression'
        }
    
    # Replace operators for eval
    expression_eval = expression_str.replace('x', '*').replace('÷', '/').replace('×', '*')
    
    # Additional validation - check if expression has valid structure
    # Remove spaces for checking
    check_expr = expression_eval.replace(' ', '')
    
    # Check for invalid patterns
    if check_expr.startswith(('*', '/', '+')) or check_expr.endswith(('*', '/', '+', '-')):
        return {
            'expression': expression_str,
            'result': None,
            'success': False,
            'error': 'Invalid expression format'
        }
    
    # Check for consecutive operators
    invalid_patterns = ['++', '--', '**', '//', '+-', '-+', '*+', '/+', '+*', '+/', '-*', '-/']
    if any(pattern in check_expr for pattern in invalid_patterns):
        return {
            'expression': expression_str,
            'result': None,
            'success': False,
            'error': 'Invalid operator sequence detected'
        }
    
    try:
        # Check for division by zero
        if '/0' in expression_eval or '/ 0' in expression_eval:
            return {
                'expression': expression_str,
                'result': 'Error: Division by zero',
                'success': False,
                'error': 'Division by zero is not allowed'
            }
        
        # Validate that expression only contains valid characters
        import re
        if not re.match(r'^[0-9+\-*/\.\s]+$', expression_eval):
            return {
                'expression': expression_str,
                'result': None,
                'success': False,
                'error': 'Expression contains invalid characters'
            }
        
        # Evaluate the expression
        result = eval(expression_eval)
        
        # Round result if it's a float with many decimals
        if isinstance(result, float):
            if result.is_integer():
                result = int(result)
            else:
                result = round(result, 2)
        
        return {
            'expression': expression_str,
            'result': result,
            'success': True
        }
    except ZeroDivisionError:
        return {
            'expression': expression_str,
            'result': 'Error: Division by zero',
            'success': False,
            'error': 'Division by zero is not allowed'
        }
    except SyntaxError as e:
        return {
            'expression': expression_str,
            'result': None,
            'success': False,
            'error': f'Invalid expression syntax. Please ensure digits and operators are clearly written.'
        }
    except Exception as e:
        return {
            'expression': expression_str,
            'result': None,
            'success': False,
            'error': f'Could not evaluate expression. Please check if characters are correctly recognized.'
        }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read and preprocess image
        image = Image.open(file.stream)
        processed_image = preprocess_image(image)
        
        # Make prediction
        prediction = model.predict(processed_image, verbose=0)
        predicted_digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100
        
        # Get all probabilities
        all_probabilities = {
            str(i): float(prediction[0][i] * 100) 
            for i in range(10)
        }
        
        return jsonify({
            'predicted_digit': predicted_digit,
            'confidence': round(confidence, 2),
            'all_probabilities': all_probabilities
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/solve-math', methods=['POST'])
def solve_math():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read image
        image = Image.open(file.stream)
        
        # Segment the image into individual characters
        segments = segment_math_expression(image)
        
        if len(segments) == 0:
            return jsonify({'error': 'No characters detected in image'}), 400
        
        print(f"\n[DEBUG] Found {len(segments)} segments")
        print(f"[DEBUG] Operator model available: {OPERATOR_MODEL_AVAILABLE}")
        
        # Classify each segment
        expression_parts = detect_operator_simple(segments)
        
        # Build expression string and get details
        detected_chars = []
        expression_string = ""
        for i, part in enumerate(expression_parts):
            print(f"[DEBUG] Segment {i}: {part['value']} (confidence: {part['confidence']:.2f}%, type: {'operator' if part['is_operator'] else 'digit'}, method: {part.get('method', 'unknown')})")
            detected_chars.append({
                'character': part['value'],
                'confidence': round(part['confidence'], 2),
                'type': 'operator' if part['is_operator'] else 'digit'
            })
            expression_string += part['value']
            print(f"[DEBUG] Character {i+1}: '{part['value']}' ({part['confidence']:.1f}%) - {part.get('method', 'unknown')}")
        
        print(f"[DEBUG] Expression string: '{expression_string}'")
        
        # Parse and solve
        solution = parse_and_solve(expression_parts)
        
        print(f"[DEBUG] Solution: {solution}")
        
        return jsonify({
            'detected_characters': detected_chars,
            'expression': solution['expression'],
            'result': solution['result'],
            'success': solution['success'],
            'error': solution.get('error', None)
        })
    
    except Exception as e:
        print(f"[ERROR] Exception in solve_math: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)