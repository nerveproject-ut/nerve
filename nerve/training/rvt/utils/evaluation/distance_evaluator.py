"""
Distance Evaluator for RVT with distance estimation.

Extends PropheseeEvaluator to add distance metrics:
- ADE (Average Distance Error) / MAE
- RMSE (Root Mean Square Error)
- Accuracy at thresholds (0.5m, 1.0m, 2.0m)

Uses IoU-based matching for reliable distance metrics,
consistent with YOLOX evaluation methodology.
"""

from typing import Any, List, Optional, Dict, Tuple
from warnings import warn

import numpy as np
import torch

from utils.evaluation.prophesee.evaluator import PropheseeEvaluator
from utils.evaluation.prophesee.evaluation import evaluate_list


def box_iou_numpy(box1: np.ndarray, box2: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Compute IoU between two sets of boxes.
    
    Args:
        box1: Array of shape (N, 4) in xyxy format
        box2: Array of shape (M, 4) in xyxy format
        eps: Small value to avoid division by zero
        
    Returns:
        IoU matrix of shape (N, M)
    """
    # Get areas
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    # Get intersection coordinates
    inter_x1 = np.maximum(box1[:, None, 0], box2[:, 0])
    inter_y1 = np.maximum(box1[:, None, 1], box2[:, 1])
    inter_x2 = np.minimum(box1[:, None, 2], box2[:, 2])
    inter_y2 = np.minimum(box1[:, None, 3], box2[:, 3])
    
    # Get intersection area
    inter_w = np.maximum(inter_x2 - inter_x1, 0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0)
    inter_area = inter_w * inter_h
    
    # IoU = intersection / union
    union = area1[:, None] + area2 - inter_area
    iou = inter_area / (union + eps)
    
    return iou


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from center (x, y, w, h) format to corner (x1, y1, x2, y2) format."""
    if len(boxes) == 0:
        return boxes.copy()
    
    result = boxes.copy()
    result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
    result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
    result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
    result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
    
    return result


class DistancePropheseeEvaluator(PropheseeEvaluator):
    """
    Extended Prophesee Evaluator with distance estimation metrics.
    
    Inherits from PropheseeEvaluator and adds distance-specific metrics
    using IoU-based matching for reliability.
    """
    
    DISTANCES = 'distances'
    PRED_DISTANCES = 'pred_distances'
    
    def __init__(self, dataset: str, downsample_by_2: bool, 
                 min_dist: float = 0.0, max_dist: float = 10.0):
        """
        Initialize distance evaluator.
        
        Args:
            dataset: Dataset name ('gen1', 'gen4', 'nerve')
            downsample_by_2: Whether to downsample by factor 2
            min_dist: Minimum valid distance in meters
            max_dist: Maximum valid distance in meters
        """
        super().__init__(dataset=dataset, downsample_by_2=downsample_by_2)
        
        self.min_dist = min_dist
        self.max_dist = max_dist
        
        # Distance-specific buffers
        self._distance_buffer = None
        self._reset_distance_buffer()
    
    def _reset_buffer(self):
        """Reset all buffers including distance buffer."""
        super()._reset_buffer()
        self._reset_distance_buffer()
    
    def _reset_distance_buffer(self):
        """Reset distance-specific buffer."""
        self._distance_buffer = {
            self.DISTANCES: list(),       # Ground truth distances
            self.PRED_DISTANCES: list(),  # Predicted distances
        }
    
    def reset_buffer(self) -> None:
        """Reset all buffers."""
        super().reset_buffer()
        self._reset_distance_buffer()
    
    def add_labels_with_distance(self, labels: List[np.ndarray], 
                                  distances: List[np.ndarray]):
        """
        Add ground truth labels with distance annotations.
        
        Args:
            labels: List of label arrays per sample
            distances: List of distance arrays per sample (same structure as labels)
        """
        self.add_labels(labels)
        self._distance_buffer[self.DISTANCES].extend(distances)
    
    def add_predictions_with_distance(self, predictions: List[np.ndarray],
                                       pred_distances: List[np.ndarray]):
        """
        Add predictions with distance estimates.
        
        Args:
            predictions: List of prediction arrays per sample
            pred_distances: List of predicted distance arrays per sample
        """
        self.add_predictions(predictions)
        self._distance_buffer[self.PRED_DISTANCES].extend(pred_distances)
    
    def has_distance_data(self) -> bool:
        """Check if distance data is available."""
        return (len(self._distance_buffer[self.DISTANCES]) > 0 and 
                len(self._distance_buffer[self.PRED_DISTANCES]) > 0)
    
    def evaluate_buffer(self, img_height: int, img_width: int) -> Optional[Dict[str, Any]]:
        """
        Evaluate buffer with detection and distance metrics.
        
        Args:
            img_height: Image height
            img_width: Image width
            
        Returns:
            Dictionary with detection and distance metrics
        """
        # Get base detection metrics
        metrics = super().evaluate_buffer(img_height=img_height, img_width=img_width)
        
        if metrics is None:
            metrics = {}
        
        # Add distance metrics if available
        if self.has_distance_data():
            distance_metrics = self._compute_distance_metrics(img_height, img_width)
            metrics.update(distance_metrics)
        
        return metrics
    
    def _compute_distance_metrics(self, img_height: int, img_width: int,
                                   iou_threshold: float = 0.5) -> Dict[str, float]:
        """
        Compute distance metrics using IoU-based matching.
        
        Args:
            img_height: Image height for box normalization
            img_width: Image width for box normalization
            iou_threshold: IoU threshold for matching (default 0.5)
            
        Returns:
            Dictionary with distance metrics
        """
        labels = self._get_from_buffer(self.LABELS)
        predictions = self._get_from_buffer(self.PREDICTIONS)
        gt_distances = self._distance_buffer[self.DISTANCES]
        pred_distances = self._distance_buffer[self.PRED_DISTANCES]
        
        if len(labels) != len(gt_distances) or len(predictions) != len(pred_distances):
            warn("Mismatch between labels/predictions and distances", UserWarning)
            return {}
        
        # Collect matched distance pairs
        all_errors = []
        all_pred_dists = []
        all_gt_dists = []
        
        for i, (label, pred, gt_dist, pred_dist) in enumerate(
            zip(labels, predictions, gt_distances, pred_distances)):
            
            if len(label) == 0 or len(pred) == 0:
                continue
            
            # Extract boxes from labels and predictions
            # Prophesee format: structured array with 'x', 'y', 'w', 'h', etc.
            if hasattr(label, 'dtype') and label.dtype.names:
                # Structured array format
                gt_boxes = np.stack([
                    label['x'], label['y'], 
                    label['x'] + label['w'], label['y'] + label['h']
                ], axis=1)
            else:
                # Assume format is [x, y, w, h, ...]
                gt_boxes = xywh_to_xyxy(label[:, :4])
            
            if hasattr(pred, 'dtype') and pred.dtype.names:
                pred_boxes = np.stack([
                    pred['x'], pred['y'],
                    pred['x'] + pred['w'], pred['y'] + pred['h']
                ], axis=1)
            else:
                pred_boxes = xywh_to_xyxy(pred[:, :4])
            
            # Ensure distances are arrays
            gt_dist_arr = np.asarray(gt_dist).flatten() if gt_dist is not None else np.array([])
            pred_dist_arr = np.asarray(pred_dist).flatten() if pred_dist is not None else np.array([])
            
            if len(gt_dist_arr) == 0 or len(pred_dist_arr) == 0:
                continue
            
            # Ensure lengths match
            if len(gt_dist_arr) != len(gt_boxes):
                # Try to match by taking minimum
                min_len = min(len(gt_dist_arr), len(gt_boxes))
                gt_dist_arr = gt_dist_arr[:min_len]
                gt_boxes = gt_boxes[:min_len]
            
            if len(pred_dist_arr) != len(pred_boxes):
                min_len = min(len(pred_dist_arr), len(pred_boxes))
                pred_dist_arr = pred_dist_arr[:min_len]
                pred_boxes = pred_boxes[:min_len]
            
            if len(gt_boxes) == 0 or len(pred_boxes) == 0:
                continue
            
            # Compute IoU
            iou = box_iou_numpy(pred_boxes, gt_boxes)
            
            # Match predictions to ground truth using IoU
            max_iou = np.max(iou, axis=1)
            matched_gt_idx = np.argmax(iou, axis=1)
            valid_matches = max_iou > iou_threshold
            
            if not np.any(valid_matches):
                continue
            
            # Get matched distances
            matched_pred_dist = pred_dist_arr[valid_matches]
            matched_gt_dist = gt_dist_arr[matched_gt_idx[valid_matches]]
            
            # Filter invalid distances (< 0 means no radar data)
            valid_gt_mask = matched_gt_dist >= 0
            
            if not np.any(valid_gt_mask):
                continue
            
            matched_pred_dist = matched_pred_dist[valid_gt_mask]
            matched_gt_dist = matched_gt_dist[valid_gt_mask]
            
            # Compute errors
            errors = np.abs(matched_pred_dist - matched_gt_dist)
            
            all_errors.extend(errors.tolist())
            all_pred_dists.extend(matched_pred_dist.tolist())
            all_gt_dists.extend(matched_gt_dist.tolist())
        
        if len(all_errors) == 0:
            return {
                'distance/ADE': -1.0,
                'distance/MAE': -1.0,
                'distance/RMSE': -1.0,
                'distance/NumSamples': 0,
            }
        
        errors = np.array(all_errors)
        preds = np.array(all_pred_dists)
        targets = np.array(all_gt_dists)
        signed_errors = preds - targets
        
        mae = float(np.mean(errors))
        rmse = float(np.sqrt(np.mean(signed_errors ** 2)))
        
        metrics = {
            # Primary metrics (consistent with YOLOX ADE)
            'distance/ADE': mae,  # Average Distance Error = MAE
            'distance/MAE': mae,
            'distance/RMSE': rmse,
            
            # Additional statistics
            'distance/MedianAE': float(np.median(errors)),
            'distance/MaxError': float(np.max(errors)),
            'distance/MinError': float(np.min(errors)),
            'distance/StdError': float(np.std(errors)),
            'distance/MRE': float(np.mean(errors / (targets + 1e-6))),
            
            # Accuracy at thresholds
            'distance/Acc@0.5m': float(np.mean(errors <= 0.5)),
            'distance/Acc@1.0m': float(np.mean(errors <= 1.0)),
            'distance/Acc@2.0m': float(np.mean(errors <= 2.0)),
            
            # Sample information
            'distance/NumSamples': len(errors),
            'distance/MeanPrediction': float(np.mean(preds)),
            'distance/MeanTarget': float(np.mean(targets)),
        }
        
        return metrics


def postprocess_with_distance(prediction: torch.Tensor,
                               dist_preds: List[torch.Tensor],
                               num_classes: int,
                               conf_thre: float,
                               nms_thre: float,
                               class_agnostic: bool = False) -> Tuple[List, List]:
    """
    Postprocess predictions with distance handling.
    
    Args:
        prediction: Raw detection predictions
        dist_preds: List of distance predictions per FPN level
        num_classes: Number of classes
        conf_thre: Confidence threshold
        nms_thre: NMS threshold
        class_agnostic: Whether to use class-agnostic NMS
        
    Returns:
        Tuple of (detections_list, distances_list)
    """
    from models.detection.yolox.utils.boxes import postprocess
    
    # Get standard detections
    detections = postprocess(
        prediction=prediction,
        num_classes=num_classes,
        conf_thre=conf_thre,
        nms_thre=nms_thre,
        class_agnostic=class_agnostic
    )
    
    # Process distance predictions
    batch_size = prediction.shape[0]
    distances_list = []
    
    if dist_preds is not None and len(dist_preds) > 0:
        # Concatenate distance predictions from all FPN levels
        # Each has shape (B, nbins, H, W)
        
        # For simplicity, we'll use the first FPN level's distances
        # In production, you'd match distances to detections by anchor position
        
        for bi in range(batch_size):
            if detections[bi] is None or len(detections[bi]) == 0:
                distances_list.append(np.array([]))
                continue
            
            num_dets = len(detections[bi])
            
            # Get distance predictions and convert to distance values
            # This is a simplified approach - ideally match by anchor position
            all_dists = []
            for level_pred in dist_preds:
                # level_pred: (B, nbins, H, W)
                level_dist = level_pred[bi]  # (nbins, H, W)
                nbins = level_dist.shape[0]
                
                # Get max bin for each spatial location
                dist_bins = level_dist.argmax(dim=0)  # (H, W)
                
                # Convert bins to distance values
                # Assuming uniform bin spacing from 0 to 10m
                max_dist = 10.0
                dist_values = dist_bins.float() * (max_dist / nbins)
                
                all_dists.append(dist_values.flatten())
            
            # Concatenate across FPN levels
            all_dists = torch.cat(all_dists)
            
            # For each detection, we'd ideally match to the corresponding anchor
            # For now, we'll just take the first num_dets values
            # This is a placeholder - proper implementation needs anchor matching
            if len(all_dists) >= num_dets:
                det_distances = all_dists[:num_dets].cpu().numpy()
            else:
                det_distances = np.zeros(num_dets)
            
            distances_list.append(det_distances)
    else:
        for bi in range(batch_size):
            if detections[bi] is not None:
                distances_list.append(np.zeros(len(detections[bi])))
            else:
                distances_list.append(np.array([]))
    
    return detections, distances_list


def create_distance_evaluator(dataset: str, downsample_by_2: bool,
                               min_dist: float = 0.0, 
                               max_dist: float = 10.0) -> DistancePropheseeEvaluator:
    """
    Factory function to create a distance-aware evaluator.
    
    Args:
        dataset: Dataset name
        downsample_by_2: Whether to downsample
        min_dist: Minimum distance
        max_dist: Maximum distance
        
    Returns:
        DistancePropheseeEvaluator instance
    """
    return DistancePropheseeEvaluator(
        dataset=dataset,
        downsample_by_2=downsample_by_2,
        min_dist=min_dist,
        max_dist=max_dist
    )
