from pathlib import Path
from typing import Any, List, Optional

import h5py
try:
    import hdf5plugin
except ImportError:
    pass
import numpy as np
import torch
from torch.utils.data import Dataset

from data.genx_utils.labels import ObjectLabelFactory, ObjectLabels
from data.utils.spatial import get_original_hw
from data.utils.types import DatasetType
from utils.timers import TimerDummy as Timer


def get_event_representation_dir(path: Path, ev_representation_name: str) -> Path:
    ev_repr_dir = path / 'event_representations_v2' / ev_representation_name
    assert ev_repr_dir.is_dir(), f'{ev_repr_dir}'
    return ev_repr_dir


def get_objframe_idx_2_repr_idx(path: Path, ev_representation_name: str) -> np.ndarray:
    ev_repr_dir = get_event_representation_dir(path=path, ev_representation_name=ev_representation_name)
    objframe_idx_2_repr_idx = np.load(str(ev_repr_dir / 'objframe_idx_2_repr_idx.npy'))
    return objframe_idx_2_repr_idx


class SequenceBase(Dataset):
    """
    Structure example of a sequence:
    .
    ├── event_representations_v2
    │ └── ev_representation_name
    │     ├── event_representations.h5
    │     ├── objframe_idx_2_repr_idx.npy
    │     └── timestamps_us.npy
    └── labels_v2
        ├── labels.npz
        └── timestamps_us.npy
    """

    def __init__(self,
                 path: Path,
                 ev_representation_name: str,
                 sequence_length: int,
                 dataset_type: DatasetType,
                 downsample_by_factor_2: bool,
                 only_load_end_labels: bool,
                 select_channels: int = None):
        assert sequence_length >= 1
        assert path.is_dir()
        assert dataset_type in {DatasetType.GEN1, DatasetType.GEN4, DatasetType.NERVE}, f'{dataset_type} not implemented'

        self.only_load_end_labels = only_load_end_labels
        self.select_channels = select_channels  # None = all channels, int = first N channels

        ev_repr_dir = get_event_representation_dir(path=path, ev_representation_name=ev_representation_name)

        labels_dir = path / 'labels_v2'
        assert labels_dir.is_dir()

        self.seq_len = sequence_length

        ds_factor_str = '_ds2_nearest' if downsample_by_factor_2 else ''
        self.ev_repr_file = ev_repr_dir / f'event_representations{ds_factor_str}.h5'
        assert self.ev_repr_file.exists(), f'{str(self.ev_repr_file)=}'

        # Height and width of the stored event representations: the frame the labels are in
        with h5py.File(str(self.ev_repr_file), 'r') as h5f:
            h5_shape = h5f['data'].shape  # Shape: (num_samples, channels, height, width)
            height, width = h5_shape[-2], h5_shape[-1]

        with Timer(timer_name='prepare labels'):
            label_data = np.load(str(labels_dir / 'labels.npz'))
            objframe_idx_2_label_idx = label_data['objframe_idx_2_label_idx']
            labels = label_data['labels']
            
            # Labels should already be in the correct coordinate space (DVS sensor + padding)
            # after being processed by MapLabels() + transform_annotation_dvs() during dataset generation.
            # This mirrors the PNG/YOLO pipeline approach.
            #
            # FALLBACK: labels in another coordinate space (not mapped with MapLabels) are detected and scaled.
            label_mapping = None
            if len(labels) > 0:
                max_y_h = (labels['y'] + labels['h']).max()
                max_x_w = (labels['x'] + labels['w']).max()
                
                # Detect if labels are in source camera space (RGB) instead of target frame space
                # If labels extend significantly beyond the target frame, they need mapping
                if max_y_h > height * 1.5 or max_x_w > width * 1.5:
                    import warnings
                    warnings.warn(
                        f"Labels appear to be in wrong coordinate space: max(x+w)={max_x_w:.0f}, max(y+h)={max_y_h:.0f} "
                        f"but frame is {width}x{height}. This indicates the dataset was generated without MapLabels. "
                        f"Please regenerate the dataset with nerve generate. "
                        f"Attempting auto-scaling as fallback..."
                    )
                    
                    # Infer source camera resolution from label bounds
                    if max_x_w <= 1280 + 10 and max_y_h <= 720 + 10:
                        src_width, src_height = 1280, 720
                        dst_width, dst_height = 346, 260  # DAVIS native
                    elif max_x_w <= 1920 + 10 and max_y_h <= 1080 + 10:
                        src_width, src_height = 1920, 1080
                        dst_width, dst_height = 346, 260
                    else:
                        src_width, src_height = int(max_x_w) + 1, int(max_y_h) + 1
                        dst_width, dst_height = width, height
                    
                    label_mapping = {
                        'scale_x': dst_width / src_width,
                        'scale_y': dst_height / src_height,
                    }
            
            label_factory = ObjectLabelFactory.from_structured_array(
                object_labels=labels,
                objframe_idx_2_label_idx=objframe_idx_2_label_idx,
                input_size_hw=(height, width),
                downsample_factor=2 if downsample_by_factor_2 else None,
                label_mapping=label_mapping)
            self.label_factory = label_factory

        with Timer(timer_name='load objframe_idx_2_repr_idx'):
            self.objframe_idx_2_repr_idx = get_objframe_idx_2_repr_idx(
                path=path, ev_representation_name=ev_representation_name)
        with Timer(timer_name='construct repr_idx_2_objframe_idx'):
            self.repr_idx_2_objframe_idx = dict(zip(self.objframe_idx_2_repr_idx,
                                                    range(len(self.objframe_idx_2_repr_idx))))

    def _get_labels_from_repr_idx(self, repr_idx: int) -> Optional[ObjectLabels]:
        objframe_idx = self.repr_idx_2_objframe_idx.get(repr_idx, None)
        return None if objframe_idx is None else self.label_factory[objframe_idx]

    def _get_event_repr_torch(self, start_idx: int, end_idx: int) -> List[torch.Tensor]:
        assert end_idx > start_idx
        with h5py.File(str(self.ev_repr_file), 'r') as h5f:
            ev_repr = h5f['data'][start_idx:end_idx]
        ev_repr = torch.from_numpy(ev_repr)
        # Always convert to float32 to ensure consistent dtype across all samples in a batch.
        # This prevents collate errors when stacking tensors of different dtypes.
        ev_repr = ev_repr.to(dtype=torch.float32)
        
        # Apply channel selection if specified (e.g., to exclude radar channel)
        # ev_repr shape: (num_samples, channels, height, width)
        if self.select_channels is not None:
            ev_repr = ev_repr[:, :self.select_channels, :, :]
        
        ev_repr = torch.split(ev_repr, 1, dim=0)
        # remove first dim that is always 1 due to how torch.split works
        ev_repr = [x[0] for x in ev_repr]
        return ev_repr

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError
