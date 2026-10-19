"""
YoloX Detector with Distance Estimation Head.

Extends the base YoloXDetector to add distance estimation capabilities
for NERVE's radar-fused event camera data.

The distance head predicts distance bins for each detection anchor,
similar to how the detection head predicts bounding box regression and
classification scores.
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

try:
    from torch import compile as th_compile
except ImportError:
    th_compile = None

from .detector import YoloXDetector
from .build import build_yolox_fpn, build_yolox_head
from ...recurrent_backbone import build_recurrent_backbone
from utils.timers import TimerDummy as CudaTimer
from data.utils.types import BackboneFeatures, LstmStates


class DistanceHead(nn.Module):
    """
    Distance estimation head for RVT.
    
    Predicts distance classification scores for each detection anchor.
    Uses the same FPN features as the detection head but with a separate
    branch for distance estimation.
    """
    
    def __init__(self,
                 in_channels: List[int],
                 strides: List[int],
                 nbins: int = 100,
                 min_dist: float = 0.0,
                 max_dist: float = 10.0,
                 width: float = 1.0):
        """
        Args:
            in_channels: Input channels for each FPN level
            strides: Detection strides for each FPN level
            nbins: Number of distance classification bins
            min_dist: Minimum distance in meters
            max_dist: Maximum distance in meters
            width: Width multiplier for convolutions
        """
        super().__init__()
        
        self.nbins = nbins
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.strides = strides
        self.n_levels = len(in_channels)
        
        # Create distance prediction branches for each FPN level
        self.stems = nn.ModuleList()
        self.dist_convs = nn.ModuleList()
        self.dist_preds = nn.ModuleList()
        
        for i, (ch, stride) in enumerate(zip(in_channels, strides)):
            # Stem: reduce channels
            hidden_ch = int(256 * width)
            stem = nn.Sequential(
                nn.Conv2d(ch, hidden_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.SiLU(inplace=True),
            )
            self.stems.append(stem)
            
            # Distance convolution layers
            dist_conv = nn.Sequential(
                nn.Conv2d(hidden_ch, hidden_ch, 3, 1, 1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden_ch, hidden_ch, 3, 1, 1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.SiLU(inplace=True),
            )
            self.dist_convs.append(dist_conv)
            
            # Distance prediction: output nbins channels
            dist_pred = nn.Conv2d(hidden_ch, nbins, 1, 1, 0)
            self.dist_preds.append(dist_pred)
        
        # Initialize weights
        self._init_weights()
        
        # Pre-compute bin edges for distance to bin conversion
        self.register_buffer(
            'bin_edges',
            torch.linspace(min_dist, max_dist, nbins + 1)
        )
        self.register_buffer(
            'bin_centers',
            (self.bin_edges[:-1] + self.bin_edges[1:]) / 2
        )
    
    def _init_weights(self):
        """Initialize weights with standard initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def distance_to_bins(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Convert distances in meters to bin indices.
        
        Args:
            distances: Distance values in meters (N,)
            
        Returns:
            Bin indices (N,) as long tensor
        """
        # Clamp distances to valid range
        distances = torch.clamp(distances, self.min_dist, self.max_dist - 1e-6)
        
        # Compute bin indices
        bin_width = (self.max_dist - self.min_dist) / self.nbins
        bin_indices = ((distances - self.min_dist) / bin_width).long()
        bin_indices = torch.clamp(bin_indices, 0, self.nbins - 1)
        
        return bin_indices
    
    def bins_to_distance(self, bin_logits: torch.Tensor) -> torch.Tensor:
        """
        Convert bin logits to distance predictions using soft-argmax.
        
        Args:
            bin_logits: Raw logits (N, nbins)
            
        Returns:
            Distance predictions in meters (N,)
        """
        # Apply softmax to get probabilities
        probs = F.softmax(bin_logits, dim=-1)
        
        # Weighted average of bin centers
        distances = (probs * self.bin_centers).sum(dim=-1)
        
        return distances
    
    def forward(self, 
                fpn_features) -> List[torch.Tensor]:
        """
        Forward pass through distance head.
        
        Args:
            fpn_features: FPN features - either tuple/list of tensors or dict
            
        Returns:
            List of distance predictions for each FPN level
            Each has shape (B, nbins, H, W)
        """
        outputs = []
        
        # Handle both tuple/list and dict formats for FPN features
        if isinstance(fpn_features, dict):
            features = [fpn_features[k] for k in sorted(fpn_features.keys())]
        else:
            # Tuple or list from PAFPN
            features = fpn_features
        
        for i, feat in enumerate(features):
            # Stem
            x = self.stems[i](feat)
            
            # Distance convolutions
            x = self.dist_convs[i](x)
            
            # Distance prediction
            dist_pred = self.dist_preds[i](x)
            
            outputs.append(dist_pred)
        
        return outputs
    
    def compute_loss(self,
                     dist_preds: List[torch.Tensor],
                     targets: torch.Tensor,
                     fg_mask: torch.Tensor,
                     matched_gt_inds: torch.Tensor) -> torch.Tensor:
        """
        Compute distance classification loss.
        
        Args:
            dist_preds: List of distance predictions per FPN level
            targets: Ground truth distances for ALL GT boxes in batch (N_gt,) in meters, image by image in the
                    order of the YOLOX labels; negative = unknown distance (no LiDAR/radar measurement)
            fg_mask: Single concatenated foreground mask from YOLOX head, image-major like the head's outputs:
                    the anchors of image 0 (FPN levels in order, each level row-major), then image 1, ...
                    Shape: (B * total_anchors_per_image,)
            matched_gt_inds: Index into targets of the GT box matched by each foreground anchor (batch-global)
                            Shape: (num_fg,)

        Returns:
            Distance loss (scalar); boxes with an unknown distance do not contribute
        """
        if targets is None or len(targets) == 0:
            return torch.tensor(0.0, device=dist_preds[0].device)

        # (B, nbins, H, W) per level -> (B, H*W, nbins), levels concatenated per image -> (B * anchors, nbins):
        # the same anchor order as the YOLOX outputs and fg_mask
        all_preds = torch.cat([pred.flatten(2).permute(0, 2, 1) for pred in dist_preds], dim=1)
        all_preds = all_preds.reshape(-1, all_preds.shape[-1])
        if fg_mask.numel() != all_preds.shape[0]:
            raise ValueError(f"fg_mask has {fg_mask.numel()} anchors, the distance head {all_preds.shape[0]}")

        # Get foreground predictions
        fg_preds = all_preds[fg_mask]

        num_fg = fg_preds.shape[0]
        if num_fg == 0 or matched_gt_inds is None:
            return torch.tensor(0.0, device=dist_preds[0].device)
        if len(matched_gt_inds) != num_fg or int(matched_gt_inds.max()) >= len(targets):
            raise ValueError(f"distance targets do not match the YOLOX assignment: {num_fg} foreground anchors, "
                             f"{len(matched_gt_inds)} matches, {len(targets)} distance targets")
        fg_targets = targets[matched_gt_inds]

        # Unknown distances (negative) carry no distance supervision
        known = fg_targets >= 0
        if not known.any():
            return torch.tensor(0.0, device=dist_preds[0].device)

        # Convert target distances to bins
        target_bins = self.distance_to_bins(fg_targets[known])

        # Cross-entropy loss for distance classification
        loss = F.cross_entropy(fg_preds[known], target_bins, reduction='mean')

        return loss


class YoloXDetectorWithDistance(YoloXDetector):
    """
    YoloX Detector extended with distance estimation head.
    
    This model predicts both object detections and distance estimates
    for each detection, supporting NERVE's radar-fused event camera data.
    
    Distance predictions are matched to detections using the same anchor
    positions used for detection, ensuring consistent evaluation.
    """
    
    def __init__(self, model_cfg: DictConfig):
        """
        Args:
            model_cfg: Model configuration with optional 'distance' section
        """
        super().__init__(model_cfg)
        
        # Check if distance estimation is enabled
        self.distance_enabled = hasattr(model_cfg, 'distance') and \
                               model_cfg.distance.get('enable', False)
        
        # Storage for foreground masks (set during training forward pass)
        self._fg_masks = None
        self._matched_gt_inds = None
        
        if self.distance_enabled:
            dist_cfg = model_cfg.distance
            
            # Get FPN configuration
            fpn_cfg = model_cfg.fpn
            in_channels = self.backbone.get_stage_dims(fpn_cfg.in_stages)
            strides = self.backbone.get_strides(fpn_cfg.in_stages)
            
            # Build distance head
            # FPN output channels match backbone stage dimensions (in_channels)
            self.distance_head = DistanceHead(
                in_channels=list(in_channels),
                strides=strides,
                nbins=dist_cfg.get('nbins', 100),
                min_dist=dist_cfg.get('min_dist', 0.0),
                max_dist=dist_cfg.get('max_dist', 10.0),
                width=model_cfg.head.get('width', 1.0),
            )
            
            self.distance_loss_multiplier = dist_cfg.get('loss_multiplier', 1.0)
            
            # Store distance config for inference
            self.dist_nbins = dist_cfg.get('nbins', 100)
            self.dist_min = dist_cfg.get('min_dist', 0.0)
            self.dist_max = dist_cfg.get('max_dist', 10.0)
    
    def forward_detect(self,
                       backbone_features: BackboneFeatures,
                       targets: Optional[th.Tensor] = None,
                       distance_targets: Optional[th.Tensor] = None) -> \
            Tuple[th.Tensor, Union[Dict[str, th.Tensor], None]]:
        """
        Forward pass through detection and distance heads.
        
        Args:
            backbone_features: Features from backbone
            targets: Detection targets (optional, for training)
            distance_targets: Distance targets (optional, for training)
            
        Returns:
            outputs: Detection outputs (with distance channel appended during inference)
            losses: Dictionary of losses (detection + distance)
        """
        device = next(iter(backbone_features.values())).device
        
        with CudaTimer(device=device, timer_name="FPN"):
            fpn_features = self.fpn(backbone_features)
        
        if self.training:
            assert targets is not None
            with CudaTimer(device=device, timer_name="HEAD + Loss"):
                outputs, losses, fg_masks, matched_gt_inds = self._forward_head_with_assignment(
                    fpn_features, targets)
            
            # Store fg_masks for distance loss computation
            self._fg_masks = fg_masks
            self._matched_gt_inds = matched_gt_inds
            
            # Add distance loss if enabled
            if self.distance_enabled and distance_targets is not None:
                with CudaTimer(device=device, timer_name="Distance HEAD + Loss"):
                    dist_preds = self.distance_head(fpn_features)
                    
                    if fg_masks is not None and matched_gt_inds is not None:
                        dist_loss = self.distance_head.compute_loss(
                            dist_preds, distance_targets, fg_masks, matched_gt_inds
                        )
                        losses['distance_loss'] = dist_loss * self.distance_loss_multiplier
                        losses['loss'] = losses['loss'] + losses['distance_loss']
                    else:
                        # Fallback: zero distance loss if no foreground
                        losses['distance_loss'] = th.tensor(0.0, device=device)
            
            return outputs, losses
        
        with CudaTimer(device=device, timer_name="HEAD"):
            outputs, losses = self.yolox_head(fpn_features)
        
        # Add distance predictions if enabled
        if self.distance_enabled:
            with CudaTimer(device=device, timer_name="Distance HEAD"):
                dist_preds = self.distance_head(fpn_features)
                
                # Convert distance predictions to actual distance values
                # and append to outputs for use in postprocessing
                dist_values = self._convert_dist_preds_to_values(dist_preds)
                
                # Append distance channel to outputs
                # outputs shape: (B, num_anchors, 5 + num_classes)
                # After: (B, num_anchors, 5 + num_classes + 1)
                outputs = th.cat([outputs, dist_values.unsqueeze(-1)], dim=-1)
        
        assert losses is None
        return outputs, losses
    
    def _forward_head_with_assignment(self, fpn_features, targets):
        """
        Forward through detection head and extract assignment info.
        
        This wrapper extracts fg_masks and matched_gt_inds from the
        detection head's loss computation for use in distance loss.
        """
        # Try to get assignment info from the head
        # This depends on the specific YoloX head implementation
        outputs, losses = self.yolox_head(fpn_features, targets)
        
        # Try to get stored assignment info
        fg_masks = None
        matched_gt_inds = None
        
        if hasattr(self.yolox_head, 'fg_masks'):
            fg_masks = self.yolox_head.fg_masks
        if hasattr(self.yolox_head, 'matched_gt_inds'):
            matched_gt_inds = self.yolox_head.matched_gt_inds
        
        return outputs, losses, fg_masks, matched_gt_inds
    
    def _convert_dist_preds_to_values(self, dist_preds: List[th.Tensor]) -> th.Tensor:
        """
        Convert distance predictions (bin logits) to distance values.
        
        Uses soft-argmax for smooth distance predictions.
        
        Args:
            dist_preds: List of distance predictions per FPN level
                       Each has shape (B, nbins, H, W)
                       
        Returns:
            Distance values with shape (B, total_anchors)
        """
        all_distances = []
        
        for level_pred in dist_preds:
            B, nbins, H, W = level_pred.shape
            
            # Reshape to (B, nbins, H*W)
            pred_flat = level_pred.view(B, nbins, -1)
            
            # Apply softmax to get probabilities
            probs = F.softmax(pred_flat, dim=1)  # (B, nbins, H*W)

            # Bin centers of the training targets (bin i covers [min + i*w, min + (i+1)*w))
            bin_centers = self.distance_head.bin_centers.to(probs.dtype)

            # Weighted average (soft-argmax)
            # probs: (B, nbins, H*W), bin_centers: (nbins,)
            distances = (probs * bin_centers.view(1, -1, 1)).sum(dim=1)  # (B, H*W)
            
            all_distances.append(distances)
        
        # Concatenate across FPN levels
        return th.cat(all_distances, dim=1)  # (B, total_anchors)
    
    def forward(self,
                x: th.Tensor,
                previous_states: Optional[LstmStates] = None,
                retrieve_detections: bool = True,
                targets: Optional[th.Tensor] = None,
                distance_targets: Optional[th.Tensor] = None) -> \
            Tuple[Union[th.Tensor, None], Union[Dict[str, th.Tensor], None], LstmStates]:
        """
        Full forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            previous_states: RNN states from previous timestep
            retrieve_detections: Whether to run detection head
            targets: Detection targets (optional)
            distance_targets: Distance targets (optional)
            
        Returns:
            outputs: Detection outputs (possibly with distance)
            losses: Loss dictionary
            states: Updated RNN states
        """
        backbone_features, states = self.forward_backbone(x, previous_states)
        outputs, losses = None, None
        
        if not retrieve_detections:
            assert targets is None
            return outputs, losses, states
        
        outputs, losses = self.forward_detect(
            backbone_features=backbone_features,
            targets=targets,
            distance_targets=distance_targets
        )
        
        return outputs, losses, states


def build_detector_with_distance(model_cfg: DictConfig) -> YoloXDetectorWithDistance:
    """
    Build YoloX detector with optional distance estimation.
    
    Args:
        model_cfg: Model configuration
        
    Returns:
        YoloXDetectorWithDistance instance
    """
    return YoloXDetectorWithDistance(model_cfg)

