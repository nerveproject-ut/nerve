
import abc
import sys
import os
import torch
from torch.nn.functional import avg_pool2d, pad
import numpy as np
import cv2
import h5py
import hdf5plugin

from nerve.processing.histogram import HistogramGenerator, SimpleConvFilter
from nerve.extraction.mapping.mapping_utils import mapPoints, GetDelay_ms, overlapImageToBackground
from nerve.extraction.utils.cameraParams import Mapping
from nerve.extraction.utils.HiddenPrints import HiddenPrints

try:
    from nerve.radar import (
        get_backend as _get_radar_backend,
        open_recording as _open_radar_recording,
    )
    _RADAR_AVAILABLE = True
except ImportError:
    _RADAR_AVAILABLE = False

from nerve.extraction.custom_coco import CustomCOCO

# Import event representation functions for ReYOLOv8 compatibility
try:
    from nerve.processing.event_representations import process_events
except ImportError:
    # Fallback if not in the same directory
    from nerve.processing.event_representations import process_events



### This is a highly concrete code, usable from within dataset_creator.py.
# It aims to facilitate the handling and (eventual) pre-processing of data from various sensors which are going to be included into a custom dataset.
# So far, here it is supported just the case of DVS and TI radar data, but it can be improved with new modes.


class DataSource(abc.ABC):
    def __init__(self, settings:dict, transformation_function=None) -> None:

        assert 'data' in settings
        self.data = settings['data']

        if 'mapping' in settings and 'timings' in settings:
            self.mapping = Mapping.from_file(settings['mapping'])
            self.delay_ms = GetDelay_ms(self.mapping, settings['timings'])

        # since we need to perform temporal alignment, 
        # let's do it by defining a "target_time" --> where we would like to be
        # and a "actual_time" --> where we effectively are
        self.target_time_ms = 0
        self.actual_time_ms = 0
        self.transformation_func = transformation_function
    
    @abc.abstractmethod
    def GetFramePeriod_ms(self):
        pass
    
    def GetInitialDelay_ms(self):
        return self.delay_ms
    
    @abc.abstractmethod
    def __next__(self):
        """Note: what you are returning from here, is what later will be passed as `data` to method `StoreData`
        """
        pass

    def TotalNumberOfFrames(self):
        return len(self)

    @abc.abstractmethod
    def __len__(self):
        pass

    @abc.abstractmethod
    def Close(self):
        pass

    def Transform_annotation(self, annotation:dict)->dict:
        if self.transformation_func is None:
            return annotation
        else:
            return self.transformation_func(annotation, self)

    def Time_forward_ms(self, deltatime_ms:int, return_frame=True):
        # just MOVE FORWARD in time, not backwards.
        
        frame_period = self.GetFramePeriod_ms()
        if return_frame:
            assert deltatime_ms >= frame_period
        else:
            # we just aim to perform temporal alignment
            assert deltatime_ms >= 0
        
        self.target_time_ms += deltatime_ms
        last_data = None
        while self.actual_time_ms <= self.target_time_ms - frame_period:
            last_data = next(self)
            self.actual_time_ms += self._time_to_next_frame_ms(frame_period)

        if (self.target_time_ms - self.actual_time_ms)/frame_period > 0.5:
            last_data = next(self)
            self.actual_time_ms += self._time_to_next_frame_ms(frame_period)

        if return_frame:
            return last_data

    def _time_to_next_frame_ms(self, frame_period):
        """Time from the frame just read to the next one: one frame period, unless the source lost frames."""
        return frame_period
    
    @abc.abstractmethod
    def StoreData(self, data, directory_path:str, index:int) -> str:
        """Store the previously extracted data on disk. The value od `data` depends by the source itself. It must the return the path where data were stored.

        Args:
            data : The data extracted from this source using method `next`
            directory_path (str): The directory where you can store data
            index (int): A unique value to identify this data on disk.

        Returns:
            str: the complete path were you stored data.
            height: int
            width: int
        """
        pass

class DVS_Source(DataSource):
    def __init__(self, settings:dict, transformation_function=None, verbose=False) -> None:

        super().__init__(settings, transformation_function)
        
        self.frame_period_ms = settings['frame_period_ms']
        
        # Processing parameters
        self.accumulation_ms = settings.get('accumulation_ms', settings['frame_period_ms'])
        self.max_events = settings.get('max_events', 15)
        self.avg_pool_kernel = settings.get('avg_pool_kernel', 1)
        self.pad_size = settings.get('pad_size', [0, 0])  # [width_pad, height_pad] for making dims multiple of 32
        
        self.use_filter = settings['use_filter'] if 'use_filter' in settings else False
        
        # Event representation options (works with both HDF5 and PNG output)
        self.event_representation = settings.get('event_representation', None)  # vtei, voxel_grid, shist, mdes, ev_temporal_volume
        self.store_as_hdf5 = settings.get('store_as_hdf5', False)
        self.representation_bins = settings.get('bins', 10)
        
        # AUTO-ENABLE raw events when event representation is specified
        if self.event_representation:
            self.use_raw_events = True
            output_format = "HDF5" if self.store_as_hdf5 else "PNG"
            if verbose:
                print(f"Auto-enabled raw events for {self.event_representation} representation ({self.representation_bins} bins, {output_format} output)")
        else:
            self.use_raw_events = settings.get('use_raw_events', False)
        
        data_path = str(settings['data_path'])
        assert data_path.endswith('.hdf5'), "DVS file must be a .hdf5 file"
        assert os.path.isfile(data_path), "Apparently, the DVS file located at {} doesn't exist..".format(data_path)

        # If using raw events for ReYOLOv8, load them directly
        if self.use_raw_events:
            from nerve.extraction.utils.event_readers import hdf5_FixedDurationEventReader
            
            if verbose:
                self.reader = hdf5_FixedDurationEventReader(
                    data_path, 
                    duration_ms=self.frame_period_ms
                )
            else:
                with HiddenPrints():
                    self.reader = hdf5_FixedDurationEventReader(
                        data_path, 
                        duration_ms=self.frame_period_ms
                    )
            
            self.native_width = self.reader.frame_width
            self.native_height = self.reader.frame_height
            self.raw_events_file = None
            
            if verbose:
                print(f"Using raw event reader: {self.native_width}x{self.native_height}, {self.frame_period_ms}ms windows")
        else:
            # Use existing HistogramGenerator for PNG output
            if verbose:
                self.reader = HistogramGenerator(HistogramGenerator.from_recording(data_path, self.frame_period_ms, self. accumulation_ms))
            else:
                with HiddenPrints():
                    self.reader = HistogramGenerator(HistogramGenerator.from_recording(data_path, self.frame_period_ms, self. accumulation_ms))
            self.native_width = self.reader.width
            self.native_height = self.reader.height
            self.raw_events_file = None
            
            if verbose:
                print(f"Using histogram generator: {self.native_width}x{self.native_height}, 2 channels")
        
        # Calculate actual output dimensions: native / pool_kernel + padding
        # NO resizing - just pooling and padding like the original implementation
        self.width = self.native_width // self.avg_pool_kernel + self.pad_size[0]
        self.height = self.native_height // self.avg_pool_kernel + self.pad_size[1]
        
        if verbose:
            print(f"Output dimensions: {self.width}x{self.height} (native: {self.native_width}x{self.native_height}, pool: {self.avg_pool_kernel}, pad: {self.pad_size})")

        

    def GetFramePeriod_ms(self):
        return self.frame_period_ms
    
    def __next__(self):
        data = next(self.reader)
        
        # If using raw event reader, convert format to structured array for event_representations.py
        if self.use_raw_events:
            # hdf5_FixedDurationEventReader returns unstructured array [['t', 'x', 'y', 'p']]
            # We need to convert it to structured array with proper field names
            if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] == 4:
                # Convert from unstructured [[t,x,y,p], ...] to structured array
                structured_data = np.zeros(
                    data.shape[0],
                    dtype=[('t', 'f8'), ('x', 'i4'), ('y', 'i4'), ('p', 'i1')]
                )
                structured_data['t'] = data[:, 0]
                structured_data['x'] = data[:, 1].astype(np.int32)
                structured_data['y'] = data[:, 2].astype(np.int32)
                structured_data['p'] = data[:, 3].astype(np.int8)
                
                # Return with timestamp (use mean time of events)
                time_ms = structured_data['t'].mean() / 1000.0 if len(structured_data) > 0 else 0
                return (structured_data, time_ms)
        
        # Otherwise return as-is (histogram from HistogramGenerator)
        return data
    
    def __len__(self):
        return len(self.reader)
    
    def Close(self):
        if self.reader:
            # Close properly based on reader type
            if hasattr(self.reader, 'data_file'):
                # hdf5_FixedDurationEventReader has a data_file attribute
                if self.reader.data_file is not None:
                    self.reader.data_file.close()
            del self.reader
        if self.raw_events_file:
            self.raw_events_file.close()

    def StoreData(self, data, directory_path:str, index:int):
        """Store DVS data in either PNG (default) or HDF5 (ReYOLOv8) format."""
        
        # Check if we should use ReYOLOv8 HDF5 storage
        if self.store_as_hdf5 and self.event_representation:
            return self.StoreDataHDF5(data, directory_path, index)
        
        # If event representation is specified but storing as PNG, apply representation first
        if self.event_representation and self.use_raw_events:
            return self.StoreDataPNGWithRepresentation(data, directory_path, index)
        
        # Default PNG storage (basic histogram, existing behavior)
        (dvs_data, time_ms) = data

        if self.use_filter:
            dvs_data = SimpleConvFilter(dvs_data)
        dvs_data = torch.clamp(dvs_data, max=self.max_events) / self.max_events
        resize_dvs_data = avg_pool2d(dvs_data, kernel_size=self.avg_pool_kernel)
        padding = (0, self.pad_size[0], 0, self.pad_size[1])
        resize_dvs_data = pad(resize_dvs_data, padding, "constant", 0)
        
        # How to make the set the third channel? Here we are doing a simple sum, but it can be changed.
        additional_channel = (resize_dvs_data[0] + resize_dvs_data[1])/2
        resize_dvs_data = torch.cat((resize_dvs_data, additional_channel.unsqueeze(0)), dim=0) # shape ([3, H, W])
        resize_dvs_data = resize_dvs_data.cpu().numpy()

        back_frame = np.transpose((resize_dvs_data*255).astype(np.uint8), (1, 2, 0))
        frame_name = 'histogram_img__' + str(index).zfill(10) + '.png'
        frame_path = os.path.join(directory_path, frame_name)
        cv2.imwrite(frame_path, back_frame)

        return frame_path, resize_dvs_data.shape[1], resize_dvs_data.shape[2]

    def StoreDataHDF5(self, data, directory_path:str, index:int):
        """
        Store DVS data in HDF5 format for ReYOLOv8 compatibility.
        Uses event representations (vtei, voxel_grid, shist, mdes).
        """
        (dvs_data, time_ms) = data
        
        # If dvs_data is raw events (structured array), process them
        if isinstance(dvs_data, np.ndarray) and dvs_data.dtype.names:
            # Raw events with x, y, t, p fields
            # Process at native resolution
            representation = process_events(
                dvs_data, 
                self.event_representation, 
                self.representation_bins,
                self.native_height, 
                self.native_width
            )
            
            # Apply padding if specified (for making dimensions multiple of 32, etc.)
            if self.pad_size[0] > 0 or self.pad_size[1] > 0:
                # Pad format for numpy: ((before_1, after_1), (before_2, after_2), ...)
                # representation is (C, H, W), we pad H and W
                pad_width = ((0, 0), (0, self.pad_size[1]), (0, self.pad_size[0]))
                representation = np.pad(representation, pad_width, mode='constant', constant_values=0)
        else:
            # Already processed tensor data - convert to numpy
            if isinstance(dvs_data, torch.Tensor):
                representation = dvs_data.cpu().numpy()
            else:
                representation = dvs_data
        
        # Store as HDF5 file
        frame_name = 'event_frame__' + str(index).zfill(10) + '.h5'
        frame_path = os.path.join(directory_path, frame_name)
        
        with h5py.File(frame_path, 'w') as hf:
            hf.create_dataset(
                'events', 
                data=representation,
                compression='gzip',
                compression_opts=4
            )
        
        return frame_path, representation.shape[1], representation.shape[2]
    
    def StoreDataPNGWithRepresentation(self, data, directory_path:str, index:int):
        """
        Store DVS data as PNG after applying event representation.
        This allows direct PNG generation with VTEI, voxel_grid, etc. 
        without the two-step HDF5→PNG conversion process.
        
        Args:
            data: Tuple of (dvs_data, time_ms)
            directory_path: Output directory
            index: Frame index
            
        Returns:
            Tuple of (frame_path, height, width)
        """
        (dvs_data, time_ms) = data
        
        # Apply event representation to raw events
        if isinstance(dvs_data, np.ndarray) and dvs_data.dtype.names:
            # Raw events with x, y, t, p fields
            # Process at native resolution
            representation = process_events(
                dvs_data, 
                self.event_representation, 
                self.representation_bins,
                self.native_height, 
                self.native_width
            )
            
            # Apply padding if specified (for making dimensions multiple of 32, etc.)
            if self.pad_size[0] > 0 or self.pad_size[1] > 0:
                # Pad format for numpy: ((before_1, after_1), (before_2, after_2), ...)
                # representation is (C, H, W), we pad H and W
                pad_width = ((0, 0), (0, self.pad_size[1]), (0, self.pad_size[0]))
                representation = np.pad(representation, pad_width, mode='constant', constant_values=0)
        else:
            # Already processed tensor data
            if isinstance(dvs_data, torch.Tensor):
                representation = dvs_data.cpu().numpy()
            else:
                representation = dvs_data
        
        # representation is now (C, H, W) where C could be 10 (VTEI), 20 (voxel_grid), etc.
        channels, height, width = representation.shape
        
        # For multi-channel data (>3 channels), store as NPY to preserve all channels
        # This allows YOLOX/YOLOv8 with custom dataloaders to use full event representation info
        if channels > 3:
            frame_name = 'event_rep__' + str(index).zfill(10) + '.npy'
            frame_path = os.path.join(directory_path, frame_name)
            
            # Normalize to [0, 1] for consistency with training
            normalized = np.zeros_like(representation, dtype=np.float32)
            for c in range(channels):
                channel_data = representation[c]
                min_val = channel_data.min()
                max_val = channel_data.max()
                if max_val > min_val:
                    normalized[c] = (channel_data - min_val) / (max_val - min_val)
                else:
                    normalized[c] = channel_data
            
            np.save(frame_path, normalized)
            return frame_path, height, width
        
        # For 1-3 channels, store as PNG (standard image format)
        # Normalize for visualization (same logic as hdf5_to_png.py)
        normalized = np.zeros_like(representation, dtype=np.float32)
        for c in range(channels):
            channel_data = representation[c]
            min_val = channel_data.min()
            max_val = channel_data.max()
            
            if max_val > min_val:
                normalized[c] = (channel_data - min_val) / (max_val - min_val)
            else:
                normalized[c] = channel_data
        
        # Convert to uint8
        normalized = (normalized * 255).astype(np.uint8)
        
        # Create PNG image based on number of channels
        if channels == 1:
            # Grayscale
            img_data = normalized[0]
        elif channels == 2:
            # 2-channel (histogram) - convert to RGB for visualization
            # Channel 0 = positive events (red), Channel 1 = negative events (blue)
            img_data = np.zeros((height, width, 3), dtype=np.uint8)
            img_data[:, :, 2] = normalized[0]  # Red
            img_data[:, :, 0] = normalized[1]  # Blue
        else:  # channels == 3
            # RGB - transpose to (H, W, C)
            img_data = np.transpose(normalized, (1, 2, 0))
        
        # Save as PNG
        frame_name = 'event_frame__' + str(index).zfill(10) + '.png'
        frame_path = os.path.join(directory_path, frame_name)
        cv2.imwrite(frame_path, img_data)
        
        return frame_path, height, width
            
    
class Prophesee_source(DVS_Source):
    def __init__(self, settings: dict, transformation_function=None, verbose=False) -> None:
        assert 'data' in settings and settings['data'] == 'prophesee'
        super().__init__(settings, transformation_function, verbose)

class DAVIS_source(DVS_Source):
    def __init__(self, settings: dict, transformation_function=None, verbose=False) -> None:
        assert 'data' in settings and settings['data'] == 'davis'
        super().__init__(settings, transformation_function, verbose)


def _radar_frame_slots(radar_dir, num_frames):
    """Offset of every frame from the first, in frame periods, from the sequence numbers in the recording's
    data.h5; None (frames evenly spaced) if no frame was lost or the recording has no sequence numbers."""
    path = os.path.join(radar_dir, 'captured_data', 'set000', 'data.h5')
    if not os.path.isfile(path):
        return None
    with h5py.File(path, 'r') as f:
        if 'radar/dataset_1/sequencenumbers' not in f:
            return None
        seq = f['radar/dataset_1/sequencenumbers'][:].astype(np.int64).ravel()
    if len(seq) != num_frames or np.any(np.diff(seq) < 1):
        print(f"{path}: the sequence numbers do not match the {num_frames} radar frames; frames placed evenly",
              file=sys.stderr)
        return None
    slots = seq - seq[0]
    return slots if slots[-1] != num_frames - 1 else None


class Radar_source(DataSource):
    def __init__(self, settings: dict, transformation_function=None) -> None:
        super().__init__(settings, transformation_function)
        self.space_shape = (self.mapping.dst.width, self.mapping.dst.height) # W x H
        self.output_shape = settings['output_shape']    # W x H
        self.max_distance = settings["max_dist"]

        try:
            self.store_fft = settings['store_fft']
        except:
            self.store_fft = True

        try:
            self.project_poc = settings['project_poc']
        except:
            self.project_poc = True

        # ReYOLOv8 radar fusion mode: 'separate', 'fused', or 'both'
        self.fusion_mode = settings.get('fusion_mode', 'separate')
        self.dvs_fusion_channel = settings.get('dvs_fusion_channel', 2)  # Which DVS channel to replace (default: R channel = 2 in BGR)

        self.radar_dilation = settings.get('radar_dilation', 0)

        # Optional radar renderings beyond the distance image (all uint8, output_shape):
        #   speed   - speed of each return (|velocity|, 0..max_speed m/s), dilated like the distance image
        #   pillar  - each return drawn as a person-sized box at its depth: from pillar_y_range (radar
        #             frame, y points down: head to floor) and +-pillar_half_width laterally; nearer
        #             returns are brighter (255 * (1 - distance / max_dist))
        #   history - decaying memory of where the radar saw returns: max(now, history_decay * previous)
        # radar_extra_channels lists the renderings that sequence datasets append after the distance
        # channel; radar_render selects what the radar PNG (and the fused PNG) holds.
        self.radar_extra_channels = list(settings.get('radar_extra_channels', []))
        self.radar_render = settings.get('radar_render', 'distance')
        unknown = [c for c in self.radar_extra_channels + [self.radar_render]
                   if c not in ('distance', 'speed', 'pillar', 'history')]
        if unknown:
            raise ValueError(f"unknown radar rendering(s) {unknown}: use distance, speed, pillar or history")
        self.max_speed = settings.get('max_speed', 2.0)
        self.pillar_y_range = settings.get('pillar_y_range', [-0.6, 1.3])
        self.pillar_half_width = settings.get('pillar_half_width', 0.25)
        self.history_decay = settings.get('history_decay', 0.85)
        self._history = None
        self._history_idx = None

        self.resize_height_ratio = self.output_shape[1] / self.mapping.dst.height
        self.resize_width_ratio = self.output_shape[0] / self.mapping.dst.width

        if not _RADAR_AVAILABLE:
            raise ImportError(
                "No radar backend is available. Install a backend package "
                "or subclass nerve.radar.RadarBackend and call "
                "nerve.radar.register_backend()."
            )

        assert os.path.isdir(settings['data_path']), "Apparently, the radar directory located at {} doesn't exist..".format(settings['data_path'])

        # An explicit backend name in settings (e.g. "cached" or "my_backend")
        # bypasses the automatic cached-then-source fallback chain.  When
        # not specified, open_recording tries each registered backend in
        # registration order: the cached backend first (a precomputed
        # radar_cache.h5 next to data.h5 is preferred when it exists),
        # falling through to the source backend on FileNotFoundError.
        radar_backend_name = settings.get('radar_backend')
        self._backend = _open_radar_recording(
            settings['data_path'],
            name=radar_backend_name,
        )
        self._num_frames = self._backend.get_num_frames()
        self._frame_idx = 0

        if 'frame_period_ms' in settings:
            self.frame_period_ms = settings['frame_period_ms']
        elif 'frame_period_s' in settings:
            self.frame_period_ms = settings['frame_period_s'] * 1e3
        else:
            self.frame_period_ms = self._backend.get_frame_period() * 1e3

        # Frames are placed by their sequence numbers: frame k lies (seq_k - seq_0) frame periods after the
        # first, so lost frames leave a gap and the frames after them keep their time (2023-12-15_15-27-21 lost
        # 44). The sequence numbers come from the capture board's byte counter, which counts lost frames too;
        # the stored timestamps follow the host's arrival times instead.
        self._slots = _radar_frame_slots(settings['data_path'], self._num_frames)
        self._last_data = None

    def GetFramePeriod_ms(self):
        return self.frame_period_ms

    def TotalNumberOfFrames(self):
        """Frame periods that the recording spans, lost frames included."""
        return self._num_frames if self._slots is None else int(self._slots[-1]) + 1

    def _time_to_next_frame_ms(self, frame_period):
        i = self._frame_idx  # the frame just read is i - 1
        if self._slots is None or not 0 < i < self._num_frames:
            return frame_period
        return frame_period * int(self._slots[i] - self._slots[i - 1])

    def Time_forward_ms(self, deltatime_ms, return_frame=True):
        data = super().Time_forward_ms(deltatime_ms, return_frame)
        if data is None and return_frame:
            data = self._last_data  # no new frame in this step (frames were lost): the latest one again
        return data

    def __next__(self):
        if self._frame_idx >= self._num_frames:
            raise StopIteration
        idx = self._frame_idx
        points = self._backend.get_point_cloud(idx)
        fft = self._backend.get_range_doppler(idx)
        velocities = points[:, 3:] if points.shape[1] > 3 else np.empty((len(points), 0))
        coords = points[:, :3] if points.shape[1] >= 3 else points
        self._frame_idx += 1
        self._last_data = (idx, 0, coords, velocities, fft)
        return self._last_data

    def __len__(self):
        return self._num_frames

    def Close(self):
        self._backend.close()
        del self._backend


    def create_frame_from_points(self, points):

        point_cloud_frame = np.zeros((self.output_shape[1], self.output_shape[0]))
        if len(points) == 0:
            return point_cloud_frame
        
        mapping = self.mapping
        pixels, distances = mapPoints(points, mapping)

        visible_mask = np.where((pixels[:, 0] >= 0) & (pixels[:, 0] < self.space_shape[0]) & (pixels[:, 1] >= 0) & (pixels[:, 1] < self.space_shape[1]))
        pixels = pixels[visible_mask]
        distances = distances[visible_mask]

        point_cloud_frame = np.zeros((self.output_shape[1], self.output_shape[0]))
        pos_list = {}
        for i, p in enumerate(pixels):
            pos = (int(p[0] * self.resize_width_ratio), int(p[1] * self.resize_height_ratio))
            if pos in pos_list:
                if distances[i] < pos_list[pos]:
                    pos_list[pos] = distances[i]

            else:
                pos_list[pos] = distances[i]
    
        for pos in pos_list.keys():
            point_cloud_frame[pos[1],pos[0]] = pos_list[pos]


        return point_cloud_frame

    def _project_scaled(self, points):
        """Pixel coordinates (scaled to output_shape), distances and visibility of 3-D radar points."""
        pixels, distances = mapPoints(points, self.mapping)
        visible = ((pixels[:, 0] >= 0) & (pixels[:, 0] < self.space_shape[0]) &
                   (pixels[:, 1] >= 0) & (pixels[:, 1] < self.space_shape[1]))
        scaled = np.stack([pixels[:, 0] * self.resize_width_ratio, pixels[:, 1] * self.resize_height_ratio], 1)
        return scaled, distances, visible

    def render_speed(self, points, velocities):
        h, w = self.output_shape[1], self.output_shape[0]
        frame = np.zeros((h, w), np.uint8)
        if len(points) == 0 or velocities is None or velocities.shape[1] == 0:
            return frame
        pix, _, vis = self._project_scaled(points)
        speed = np.clip(np.linalg.norm(velocities[:, :3], axis=1) / self.max_speed * 255, 0, 255)
        for (x, y), v in zip(pix[vis], speed[vis]):
            c, r = min(int(x), w - 1), min(int(y), h - 1)
            frame[r, c] = max(frame[r, c], int(v))
        if self.radar_dilation > 0 and frame.any():
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.radar_dilation, self.radar_dilation))
            frame = cv2.dilate(frame, k)
        return frame

    def render_pillar(self, points):
        h, w = self.output_shape[1], self.output_shape[0]
        frame = np.zeros((h, w), np.uint8)
        if len(points) == 0:
            return frame
        pts = np.asarray(points, np.float32)[:, :3]
        n = len(pts)
        top, bottom, left, right = pts.copy(), pts.copy(), pts.copy(), pts.copy()
        top[:, 1], bottom[:, 1] = self.pillar_y_range
        left[:, 0] -= self.pillar_half_width
        right[:, 0] += self.pillar_half_width
        pix, dist, _ = self._project_scaled(np.concatenate([pts, top, bottom, left, right]))
        pix, dist = pix.reshape(5, n, 2), dist.reshape(5, n)
        _, _, vis = self._project_scaled(pts)
        nearness = np.clip((1.0 - dist[0] / self.max_distance) * 255, 1, 255)
        for i in np.nonzero(vis)[0]:
            c0, c1 = sorted((pix[3, i, 0], pix[4, i, 0]))
            r0, r1 = sorted((pix[1, i, 1], pix[2, i, 1]))
            c0, c1 = max(int(c0), 0), min(int(np.ceil(c1)), w - 1)
            r0, r1 = max(int(r0), 0), min(int(np.ceil(r1)), h - 1)
            if c1 >= c0 and r1 >= r0:
                np.maximum(frame[r0:r1 + 1, c0:c1 + 1], int(nearness[i]), out=frame[r0:r1 + 1, c0:c1 + 1])
        return frame

    def render_history(self, distance_frame, frame_idx=None):
        """Decaying radar memory, advanced once per radar frame (in order): repeated calls for the
        same frame_idx (the PNG path stores the radar frame twice) return the same image."""
        if frame_idx is not None and frame_idx == self._history_idx:
            return self._history.astype(np.uint8)
        now = (np.asarray(distance_frame) > 0).astype(np.float32) * 255.0
        decay = self.history_decay
        if self._slots is not None and frame_idx is not None and self._history_idx is not None:
            lost = int(self._slots[frame_idx] - self._slots[self._history_idx]) - (frame_idx - self._history_idx)
            if lost > 0:  # the memory also fades over the frames the radar lost
                decay = decay ** (1 + lost)
        self._history = now if self._history is None else np.maximum(now, self._history * decay)
        self._history_idx = frame_idx
        return self._history.astype(np.uint8)

    def render_extra_channels(self, points, velocities, distance_frame, frame_idx=None):
        """The template's radar_extra_channels for one radar frame (list of uint8 frames)."""
        out = []
        for name in self.radar_extra_channels:
            if name == 'speed':
                out.append(self.render_speed(points, velocities))
            elif name == 'pillar':
                out.append(self.render_pillar(points))
            elif name == 'history':
                out.append(self.render_history(distance_frame, frame_idx))
            elif name == 'distance':
                out.append(np.asarray(distance_frame, np.uint8))
        return out

    def StoreData(self, data, directory_path:str, index:int):
        (idx, ts, points, vels, fft) = data
        pc_frame = self.create_frame_from_points(points)

        if self.project_poc:
            back_frame = (pc_frame * 255/self.max_distance).clip(0, 255).astype(np.uint8)

            if self.radar_dilation > 0 and np.count_nonzero(back_frame) > 0:
                from nerve.generation.creator import dilate_sparse_radar
                back_frame = dilate_sparse_radar(back_frame, kernel_size=self.radar_dilation)

            # radar PNG (and fused PNG) content: the distance image or another rendering
            if self.radar_render == 'pillar':
                back_frame = self.render_pillar(points)
            elif self.radar_render == 'history':
                back_frame = self.render_history(back_frame, idx)
            elif self.radar_render == 'speed':
                back_frame = self.render_speed(points, vels)

            frame_name = 'point_cloud_img__' + str(index).zfill(10) + '.png'
            frame_path = os.path.join(directory_path, frame_name)
            cv2.imwrite(frame_path, back_frame)
    

        if self.store_fft:
            fft_name = 'fft__' + str(index).zfill(10) + '.npy'
            fft_path = os.path.join(directory_path, fft_name)
            np.save(fft_path, fft)

        # in this case we stored two different data, but that's not a problem. Just return the most significant.
        return frame_path, pc_frame.shape[0], pc_frame.shape[1]
    

class RGB_annotations_source(DataSource):
    def __init__(self, settings: dict, verbose=False) -> None:
        assert not 'mapping' in settings # annotations don't need any (other) mapping, we will use the ones provided by the other streams.
        super().__init__(settings)
        self.delay_ms = 0 # rgb annotations starts at time 0

        annotations_path = str(settings['data_path'])
        assert annotations_path.endswith('.json'), "Annotation file mus be a .json file"
        assert os.path.isfile(annotations_path), "Apparently, the annotation file located at {} doesn't exist..".format(annotations_path)
        
        self.classes =  settings['only_classes'] if 'only_classes' in settings else []

        if verbose:
            self.annotations = CustomCOCO(annotations_path)
        else:
            with HiddenPrints():
                self.annotations = CustomCOCO(annotations_path)
        self.period_ms = 1e3 / self.annotations.fps
        self.current_index = 0

    def GetFramePeriod_ms(self):
        return self.period_ms
    
    def __len__(self):
        return self.annotations.totalImages
    
    def __next__(self):
        annIds = self.annotations.getAnnIds(imgIds=[self.current_index], catIds=self.classes)
        # Advance even when the frame has no (filtered) annotation; otherwise the
        # index stays on that frame and every later frame of the session is unlabelled.
        self.current_index += 1
        if len(annIds) == 0:
            return None

        # let's load the annotations for this frame.
        return self.annotations.loadAnns(annIds)
    
    def Close(self):
        del self.annotations

    def StoreData(self, data, directory_path:str, index:int):
        # Labels are stored in a different way, since they have to be mapped toward each of the output streams, and store in the respective annotation file.
        # So, this method doesn't make sense for annotations handling, and it must not be invoked.
        raise NotImplementedError