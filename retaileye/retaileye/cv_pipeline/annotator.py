import cv2
import numpy as np

def annotate_shelf(image, gaps):
    """
    Draws bounding boxes and labels for detected gaps.
    """
    output = image.copy()
    for gap in gaps:
        x_start = int(gap['x_start'])
        x_end = int(gap['x_end'])
        y_top = int(gap['y_offset'])
        y_bottom = int(gap['y_offset'] + gap.get('height', 300))

        # Draw red rectangle over the empty slot
        cv2.rectangle(output, (x_start, y_top), (x_end, y_bottom), (0, 0, 255), 3)
        
        # Label with expected SKU and confidence
        label = f"Gap: {gap['expected_sku']} ({gap['confidence']:.2f})"
        cv2.putText(output, label, (x_start, max(15, y_top - 8)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
    return output
