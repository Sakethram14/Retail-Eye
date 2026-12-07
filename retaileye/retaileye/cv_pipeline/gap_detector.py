import cv2
import numpy as np

GSD_CM_PER_PIXEL = 0.1 # Example: 1 pixel = 1mm (0.1cm)
EDGE_MARGIN_PX = 15    # skip the shelf edge itself
MIN_PRODUCT_PX = 15    # ignore specks narrower than this

def segment_shelf_regions(img_warped, shelf_lines):
    """
    Step 4: Per-shelf-region segmentation
    Divide warped image into shelf strips using horizontal lines.
    """
    shelf_strips = []
    
    # Get Y coordinates of unique shelf lines
    y_coords = sorted(list(set([(l[0][1] + l[0][3]) // 2 for l in shelf_lines])))
    
    for i in range(len(y_coords) - 1):
        # Products stand on the lower shelf edge, so a shelf's contents lie
        # between this edge and the next one. Skip a small margin so the
        # bright shelf edge itself is not detected as a product.
        y_top = y_coords[i] + EDGE_MARGIN_PX
        y_bottom = y_coords[i + 1] - 2
        if y_bottom - y_top < 20:
            continue

        strip = img_warped[y_top:y_bottom, 0:1280]
        shelf_strips.append({
            'strip': strip,
            'shelf_level': len(shelf_strips),
            'y_offset': y_top,
            'height': y_bottom - y_top
        })

    return shelf_strips

def detect_gaps(shelf_strips):
    """
    Step 5: Gap detection per shelf strip
    Uses Otsu thresholding to find dark gaps between bright product faces.
    """
    all_gaps = []
    
    for strip_info in shelf_strips:
        strip = strip_info['strip']
        gray_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        
        # Otsu's thresholding
        _, thresh = cv2.threshold(
            gray_strip, 0, 255, 
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        # Invert to make products white and gaps black (or vice versa)
        # Assuming product faces are brighter than gap background
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Keep product-sized blobs only, sorted left to right
        boxes = [cv2.boundingRect(c) for c in contours]
        strip_width = strip.shape[1]
        boxes = sorted(
            [b for b in boxes if MIN_PRODUCT_PX <= b[2] < 0.5 * strip_width],  # drop specks and shelf edges
            key=lambda b: b[0],
        )
        if len(boxes) < 2:
            continue

        # A gap is an empty slot only if it is wide compared with a product;
        # normal spacing between neighbouring products is ignored.
        median_width = float(np.median([b[2] for b in boxes]))
        min_gap_px = max(20, 0.5 * median_width)

        strip_gaps = []
        for i in range(len(boxes) - 1):
            x1, y1, w1, h1 = boxes[i]
            x2, y2, w2, h2 = boxes[i + 1]

            gap_start = x1 + w1
            gap_end = x2
            gap_width_px = gap_end - gap_start

            if gap_width_px > min_gap_px:
                gap_center_x = (gap_start + gap_end) / 2
                strip_gaps.append({
                    'shelf_level': strip_info['shelf_level'],
                    'x_start': gap_start,
                    'x_end': gap_end,
                    'width_px': gap_width_px,
                    'width_cm': gap_width_px * GSD_CM_PER_PIXEL,
                    'x_position_cm': gap_center_x * GSD_CM_PER_PIXEL,
                    'y_offset': strip_info['y_offset'],
                    'height': strip_info['height']
                })

        all_gaps.extend(strip_gaps)
        
    return all_gaps
