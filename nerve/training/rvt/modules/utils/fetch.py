import pytorch_lightning as pl
from omegaconf import DictConfig

from modules.data.genx import DataModule as genx_data_module
from modules.detection import Module as rnn_det_module
from modules.detection_distance import ModuleWithDistance as rnn_det_distance_module


def fetch_model_module(config: DictConfig) -> pl.LightningModule:
    model_str = config.model.name
    if model_str == 'rnndet':
        # Check if distance estimation is enabled
        distance_enabled = (hasattr(config.model, 'distance') and 
                           config.model.distance.get('enable', False))
        if distance_enabled:
            return rnn_det_distance_module(config)
        return rnn_det_module(config)
    raise NotImplementedError


def fetch_data_module(config: DictConfig) -> pl.LightningDataModule:
    # validation.py's config (config/val.yaml) only sets the evaluation batch size and workers
    batch_size_eval = config.batch_size.eval
    batch_size_train = config.batch_size.get('train', batch_size_eval)
    num_workers = config.hardware.get('num_workers', None)
    if isinstance(num_workers, DictConfig):  # {train: N, eval: M}
        num_workers_eval = num_workers.get('eval', None)
        num_workers_train = num_workers.get('train', num_workers_eval)
    else:  # one value for both
        num_workers_train = num_workers_eval = num_workers
    dataset_str = config.dataset.name
    if dataset_str in {'gen1', 'gen4', 'nerve'}:
        return genx_data_module(config.dataset,
                                num_workers_train=num_workers_train,
                                num_workers_eval=num_workers_eval,
                                batch_size_train=batch_size_train,
                                batch_size_eval=batch_size_eval)
    raise NotImplementedError
