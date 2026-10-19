"""
Stand-ins for the torchdata.datapipes classes that RVT uses, built on torch.utils.data
(torchdata conflicts with PyTorch 2.1+):
- MapDataPipe -> Dataset
- IterDataPipe -> IterableDataset
- Concater, IterableWrapper, Zipper, ZipperLongest
"""

from typing import Any, Iterator, List, Optional
from itertools import zip_longest

import torch
from torch.utils.data import Dataset, IterableDataset


# Alias for MapDataPipe - just use standard Dataset
MapDataPipe = Dataset


class IterDataPipe(IterableDataset):
    """Base class for iterable-style datapipes, compatible with torch IterableDataset."""
    
    def __iter__(self) -> Iterator:
        raise NotImplementedError
    
    def to_iter_datapipe(self):
        """Convert to iterable datapipe (returns self for IterDataPipe)."""
        return self


class IterableWrapper(IterDataPipe):
    """Wraps an iterable into an IterDataPipe."""
    
    def __init__(self, iterable):
        super().__init__()
        self.iterable = iterable
    
    def __iter__(self) -> Iterator:
        yield from self.iterable
    
    def cycle(self, count: Optional[int] = None) -> 'CycleIterDataPipe':
        """Cycle through the iterable indefinitely or for a fixed count."""
        return CycleIterDataPipe(self, count)


class CycleIterDataPipe(IterDataPipe):
    """Cycles through a datapipe indefinitely or for a fixed count."""
    
    def __init__(self, source_dp: IterDataPipe, count: Optional[int] = None):
        super().__init__()
        self.source_dp = source_dp
        self.count = count
    
    def __iter__(self) -> Iterator:
        if self.count is None:
            # Infinite cycling
            while True:
                yield from self.source_dp
        else:
            for _ in range(self.count):
                yield from self.source_dp


class Concater(IterDataPipe):
    """Concatenates multiple datapipes sequentially."""
    
    def __init__(self, *datapipes: IterDataPipe):
        super().__init__()
        self.datapipes = datapipes
    
    def __iter__(self) -> Iterator:
        for dp in self.datapipes:
            yield from dp


class Zipper(IterDataPipe):
    """Zips multiple datapipes together (stops at shortest)."""
    
    def __init__(self, *datapipes: IterDataPipe):
        super().__init__()
        self.datapipes = datapipes
    
    def __iter__(self) -> Iterator:
        yield from zip(*self.datapipes)
    
    def zip(self, other: IterDataPipe) -> 'Zipper':
        """Chain another zip operation."""
        return ZipChain(self, other)


class ZipChain(IterDataPipe):
    """Helper for chaining zip operations.
    
    Produces tuples of (source_item, other_item) - does NOT unpack source_item.
    This preserves the structure expected by collate functions.
    """
    
    def __init__(self, source_dp: IterDataPipe, other_dp: IterDataPipe):
        super().__init__()
        self.source_dp = source_dp
        self.other_dp = other_dp
    
    def __iter__(self) -> Iterator:
        for item, other in zip(self.source_dp, self.other_dp):
            # Don't unpack item - keep it as-is so (samples_tuple, worker_id) structure is preserved
            yield (item, other)


class ZipperLongest(IterDataPipe):
    """Zips multiple datapipes together (continues to longest, fills with fill_value)."""
    
    def __init__(self, *datapipes: IterDataPipe, fill_value: Any = None):
        super().__init__()
        self.datapipes = datapipes
        self.fill_value = fill_value
    
    def __iter__(self) -> Iterator:
        yield from zip_longest(*self.datapipes, fillvalue=self.fill_value)
    
    def zip(self, other: IterDataPipe) -> 'ZipChainLongest':
        """Chain another zip operation."""
        return ZipChainLongest(self, other)


class ZipChainLongest(IterDataPipe):
    """Helper for chaining zip_longest operations.
    
    Produces tuples of (source_item, other_item) - does NOT unpack source_item.
    This preserves the structure expected by collate functions.
    """
    
    def __init__(self, source_dp: IterDataPipe, other_dp: IterDataPipe):
        super().__init__()
        self.source_dp = source_dp
        self.other_dp = other_dp
    
    def __iter__(self) -> Iterator:
        for item, other in zip(self.source_dp, self.other_dp):
            # Don't unpack item - keep it as-is so (samples_tuple, worker_id) structure is preserved
            yield (item, other)


# For MapDataPipe compatibility - add to_iter_datapipe method
def _map_to_iter_datapipe(self):
    """Convert a map-style dataset to an iterable datapipe."""
    return MapToIterAdapter(self)


class MapToIterAdapter(IterDataPipe):
    """Adapts a map-style Dataset to an iterable IterDataPipe."""
    
    def __init__(self, map_dp: Dataset):
        super().__init__()
        self.map_dp = map_dp
    
    def __iter__(self) -> Iterator:
        for i in range(len(self.map_dp)):
            yield self.map_dp[i]


# Monkey-patch Dataset to add to_iter_datapipe method if not present
if not hasattr(Dataset, 'to_iter_datapipe'):
    Dataset.to_iter_datapipe = _map_to_iter_datapipe

