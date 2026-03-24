"""
The implementation of TimeMixer for the partially-observed time-series imputation task.
"""

# License: BSD-3-Clause

from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _TimeMixer
from .data import DatasetForTimeMixer, DatasetForTimeMixer3B
from pypots.imputation.base import BaseNNImputer
from pypots.data.checking import key_in_data_set
from pypots.data.dataset import BaseDataset
from pypots.nn.modules.loss import Criterion, MAE, MSE
from pypots.optim.adam import Adam
from pypots.optim.base import Optimizer

class TimeMixer_MY(BaseNNImputer):
    """The PyTorch implementation of the TimeMixer model with alignment losses."""

    def __init__(
        self,
        loss_type: str,
        loss_weight: list,
        align_type: str,
        n_steps: int,
        n_features: int,
        n_layers: int,
        d_model: int,
        d_ffn: int,
        dropout: float = 0,
        top_k: int = 100,
        channel_independence: bool = False,
        decomp_method: str = "moving_avg",
        moving_avg: int = 5,
        downsampling_layers: int = 3,
        downsampling_window: int = 2,
        apply_nonstationary_norm: bool = False,
        batch_size: int = 32,
        epochs: int = 100,
        patience: Optional[int] = None,
        training_loss: Union[Criterion, type] = MAE,
        validation_metric: Union[Criterion, type] = MSE,
        optimizer: Union[Optimizer, type] = Adam,
        num_workers: int = 0,
        device: Optional[Union[str, torch.device, list]] = None,
        saving_path: Optional[str] = None,
        model_saving_strategy: Optional[str] = "best",
        verbose: bool = True,
        train_mr: float = 0.2,
        train_mr2: Optional[float] = None,
    ):
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type
        self.train_mr = float(train_mr)
        self.train_mr2 = float(train_mr if train_mr2 is None else train_mr2)

        self.n_steps = n_steps
        self.n_features = n_features
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.dropout = dropout
        self.top_k = top_k
        self.channel_independence = channel_independence
        self.decomp_method = decomp_method
        self.moving_avg = moving_avg
        self.downsampling_layers = downsampling_layers
        self.downsampling_window = downsampling_window
        self.apply_nonstationary_norm = apply_nonstationary_norm

        self.model = _TimeMixer(
            loss_type=self.loss_type,
            loss_weight=self.loss_weight,
            align_type=self.align_type,
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_layers=self.n_layers,
            d_model=self.d_model,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            top_k=self.top_k,
            channel_independence=self.channel_independence,
            decomp_method=self.decomp_method,
            moving_avg=self.moving_avg,
            downsampling_layers=self.downsampling_layers,
            downsampling_window=self.downsampling_window,
            apply_nonstationary_norm=self.apply_nonstationary_norm,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        data = list(self._send_data_to_given_device(data))

        if len(data) == 8:
            (
                indices,
                X, missing_mask,
                X_2, missing_mask_2,
                X_ori,
                indicating_mask, indicating_mask_2,
            ) = data

            return {
                "X": X,
                "missing_mask": missing_mask,
                "X_2": X_2,
                "missing_mask_2": missing_mask_2,
                "X_ori": X_ori,
                "indicating_mask": indicating_mask,
                "indicating_mask_2": indicating_mask_2,
            }

        elif len(data) == 5:
            indices, X, missing_mask, X_ori, indicating_mask = data
            return {
                "X": X,
                "missing_mask": missing_mask,
                "X_ori": X_ori,
                "indicating_mask": indicating_mask,
            }

        else:
            raise ValueError(f"Unexpected batch length: {len(data)}")

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        indices, X, missing_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": missing_mask}

    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> None:
        if self.train_mr2 is not None:
            training_set = DatasetForTimeMixer3B(
                train_set,
                return_X_ori=True,
                return_y=False,
                file_type=file_type,
                rate=self.train_mr,
                rate2=self.train_mr2,
            )
        else:
            training_set = DatasetForTimeMixer(
                train_set, return_X_ori=False, return_y=False, file_type=file_type
            )
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        val_loader = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_set = DatasetForTimeMixer(val_set, return_X_ori=True, return_y=False, file_type=file_type)
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    @torch.no_grad()
    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> dict:
        self.model.eval()
        test_set = BaseDataset(
            test_set,
            return_X_ori=False,
            return_X_pred=False,
            return_y=False,
            file_type=file_type,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        imputation_collector = []
        enc_out_collector = []

        for idx, data in enumerate(test_loader):
            inputs = self._assemble_input_for_testing(data)
            results = self.model.forward(inputs)
            imputation_collector.append(results["imputed_data"])
            enc_out_collector.append(results["enc_out"])

        imputation = torch.cat(imputation_collector).cpu().detach().numpy()
        enc_out = torch.cat(enc_out_collector).cpu().detach().numpy()
        return {"imputation": imputation, "enc_out": enc_out}

    def impute(
        self,
        X: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        results_dict = self.predict(X, file_type=file_type)
        return results_dict["imputation"]

    def get_all_info(
        self,
        data_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        result_dict = self.predict(data_set, file_type=file_type)
        return result_dict
