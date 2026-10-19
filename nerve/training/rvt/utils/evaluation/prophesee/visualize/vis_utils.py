"""
Functions to display events and boxes
Copyright: (c) 2019-2020 Prophesee
"""
from __future__ import print_function

import bbox_visualizer as bbv
import cv2
import numpy as np

LABELMAP_GEN1 = ("car", "pedestrian")
LABELMAP_GEN4 = ('pedestrian', 'two wheeler', 'car', 'truck', 'bus', 'traffic sign', 'traffic light')
LABELMAP_GEN4_SHORT = ('pedestrian', 'two wheeler', 'car')
LABELMAP_NERVE = ("person",)  # NERVE dataset has single class


def make_binary_histo(events, img=None, width=304, height=240):
    """
    simple display function that shows negative events as blacks dots and positive as white one
    on a gray background
    args :
        - events structured numpy array
        - img (numpy array, height x width x 3) optional array to paint event on.
        - width int
        - height int
    return:
        - img numpy array, height x width x 3)
    """
    if img is None:
        img = 127 * np.ones((height, width, 3), dtype=np.uint8)
    else:
        # if an array was already allocated just paint it grey
        img[...] = 127
    if events.size:
        assert events['x'].max() < width, "out of bound events: x = {}, w = {}".format(events['x'].max(), width)
        assert events['y'].max() < height, "out of bound events: y = {}, h = {}".format(events['y'].max(), height)

        img[events['y'], events['x'], :] = 255 * events['p'][:, None]
    return img


def draw_bboxes_bbv(img, boxes, labelmap=LABELMAP_GEN1) -> np.ndarray:
    """
    draw bboxes in the image img
    """
    colors = cv2.applyColorMap(np.arange(0, 255).astype(np.uint8), cv2.COLORMAP_HSV)
    # Ensure colors are native Python tuples of ints (required by OpenCV 4.8+)
    colors = [tuple(int(c) for c in item[0]) for item in colors.tolist()]

    if labelmap == LABELMAP_GEN1:
        classid2colors = {
            0: (255, 255, 0),  # car -> yellow (rgb)
            1: (0, 0, 255),  # ped -> blue (rgb)
        }
        scale_multiplier = 4
    elif labelmap == LABELMAP_NERVE:
        classid2colors = {
            0: (0, 255, 0),  # person -> green (rgb)
        }
        scale_multiplier = 4
    else:
        assert labelmap == LABELMAP_GEN4_SHORT
        classid2colors = {
            0: (0, 0, 255),  # ped -> blue (rgb)
            1: (0, 255, 255),  # 2-wheeler cyan (rgb)
            2: (255, 255, 0),  # car -> yellow (rgb)
        }
        scale_multiplier = 2

    add_score = True
    ht, wd, ch = img.shape
    dim_new_wh = (int(wd * scale_multiplier), int(ht * scale_multiplier))
    if scale_multiplier != 1:
        img = cv2.resize(img, dim_new_wh, interpolation=cv2.INTER_AREA)
    for i in range(boxes.shape[0]):
        # Convert numpy scalars to native Python ints (required by OpenCV 4.8+)
        # Use float() first to ensure proper type conversion, then int() for final conversion
        # Skip boxes with NaN or inf values
        try:
            x_val = float(boxes['x'][i])
            y_val = float(boxes['y'][i])
            w_val = float(boxes['w'][i])
            h_val = float(boxes['h'][i])
            
            # Skip invalid boxes (NaN, inf, or negative dimensions)
            if not (np.isfinite(x_val) and np.isfinite(y_val) and 
                    np.isfinite(w_val) and np.isfinite(h_val)):
                continue
            if w_val <= 0 or h_val <= 0:
                continue
                
            # Explicit native Python int conversion for OpenCV 4.8+ compatibility
            x = int(round(x_val))
            y = int(round(y_val))
            w = int(round(w_val))
            h = int(round(h_val))
        except (ValueError, OverflowError, TypeError):
            # Skip boxes that cannot be converted to valid integers
            continue
            
        pt1 = (x, y)
        pt2 = (x + w, y + h)
        bbox = (pt1[0], pt1[1], pt2[0], pt2[1])
        bbox = tuple(int(coord * scale_multiplier) for coord in bbox)

        try:
            score = float(boxes['class_confidence'][i])
            class_id_val = int(float(boxes['class_id'][i]))
            class_name = labelmap[class_id_val % len(labelmap)]
            bbox_txt = class_name
            if add_score:
                bbox_txt += f' {score:.2f}'
            color_tuple_rgb = classid2colors.get(class_id_val, (255, 255, 255))
            img = bbv.draw_rectangle(img, bbox, bbox_color=color_tuple_rgb)
            img = bbv.add_label(img, bbox_txt, bbox, text_bg_color=color_tuple_rgb, top=True)
        except (cv2.error, TypeError, ValueError):
            # Skip boxes that cause drawing errors
            continue

    return img


def draw_bboxes(img, boxes, labelmap=LABELMAP_GEN1) -> None:
    """
    draw bboxes in the image img
    """
    colors = cv2.applyColorMap(np.arange(0, 255).astype(np.uint8), cv2.COLORMAP_HSV)
    # Ensure colors are native Python tuples of ints (required by OpenCV 4.8+)
    colors = [tuple(int(c) for c in item[0]) for item in colors.tolist()]

    for i in range(boxes.shape[0]):
        # Convert numpy scalars to native Python ints (required by OpenCV 4.8+)
        # Use float() first to ensure proper type conversion, then int() for final conversion
        # Skip boxes with NaN or inf values
        try:
            x_val = float(boxes['x'][i])
            y_val = float(boxes['y'][i])
            w_val = float(boxes['w'][i])
            h_val = float(boxes['h'][i])
            
            # Skip invalid boxes (NaN, inf, or negative dimensions)
            if not (np.isfinite(x_val) and np.isfinite(y_val) and 
                    np.isfinite(w_val) and np.isfinite(h_val)):
                continue
            if w_val <= 0 or h_val <= 0:
                continue
                
            # Explicit native Python int conversion for OpenCV 4.8+ compatibility
            x = int(round(x_val))
            y = int(round(y_val))
            w = int(round(w_val))
            h = int(round(h_val))
        except (ValueError, OverflowError, TypeError):
            # Skip boxes that cannot be converted to valid integers
            continue
            
        pt1 = (x, y)
        pt2 = (x + w, y + h)
        
        try:
            score = float(boxes['class_confidence'][i])
            class_id_val = int(float(boxes['class_id'][i]))
            class_name = labelmap[class_id_val % len(labelmap)]
            color = colors[class_id_val * 60 % 255]
            center = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
            cv2.rectangle(img, pt1, pt2, color, 1)
            cv2.putText(img, class_name, (int(center[0]), int(pt2[1]) - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color)
            cv2.putText(img, f'{score:.2f}', (int(center[0]), int(pt1[1]) - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color)
        except (cv2.error, TypeError, ValueError):
            # Skip boxes that cause OpenCV errors
            continue
