"""
Core wrapper for TimeMixer with optional alignment losses.
"""

# License: BSD-3-Clause

import os
import subprocess
import torch
import torch.nn as nn

from pypots.nn.functional import nonstationary_norm, nonstationary_denorm
from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import Criterion
from pypots.nn.modules.timemixer import BackboneTimeMixer

from transformers import AutoModelForCausalLM

from ..loss import MyContrastiveLoss_v1, MyContrastiveLoss_v2, MyAlignmentLoss

import muyi.utils as muu

class _TimeMixer(ModelCore):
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
        dropout: float,
        top_k: int,
        channel_independence: bool,
        decomp_method: str,
        moving_avg: int,
        downsampling_layers: int,
        downsampling_window: int,
        apply_nonstationary_norm: bool,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        super().__init__()

        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type
        self.apply_nonstationary_norm = apply_nonstationary_norm
        self.training_loss = training_loss
        if validation_metric.__class__.__name__ == "Criterion":
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

        self.model = BackboneTimeMixer(
            task_name="imputation",
            n_steps=n_steps,
            n_features=n_features,
            n_pred_steps=0,
            n_pred_features=n_features,
            n_layers=n_layers,
            d_model=d_model,
            d_ffn=d_ffn,
            dropout=dropout,
            channel_independence=channel_independence,
            decomp_method=decomp_method,
            top_k=top_k,
            moving_avg=moving_avg,
            downsampling_layers=downsampling_layers,
            downsampling_window=downsampling_window,
            downsampling_method="avg",
            use_future_temporal_feature=False,
        )

        self.contrastive_projection = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.ReLU(),
            nn.Linear(n_features, n_features),
        )

        if self.align_type == "FM_align":
            muu.color_print(
                "!!!!!!!!!! Using foundation model (Time-MoE 50M Frozen) !!!!!!!!!!"
            )
            self.foundation_model = AutoModelForCausalLM.from_pretrained(
                "../Time-MoE/TimeMoE-50M",
                device_map="cuda",
                trust_remote_code=True,
            )
            self.foundation_model.requires_grad_(False)
            self.alignment_projection = nn.Sequential(
                nn.Linear(n_features, n_features),
                nn.ReLU(),
                nn.Linear(n_features, n_features),
            )
        else:
            self.foundation_model = None
            self.alignment_projection = None

        self.contrastive_loss_v1 = MyContrastiveLoss_v1()
        self.contrastive_loss_v2 = MyContrastiveLoss_v2()
        self.alignment_loss = MyAlignmentLoss()

    def forward(self, inputs: dict) -> dict:
        if self.training:
            X, X_ori, missing_mask = (
                inputs["X"],
                inputs["X_ori"],
                inputs["missing_mask"],
            )
        else:
            X, missing_mask = inputs["X"], inputs["missing_mask"]

        if self.align_type == "FM_align":
            X_foundation = self.foundation_model.generate(
                X.reshape(-1, X.shape[-1]), max_new_tokens=X.shape[-1]
            )[:, -X.shape[-1] :].reshape(X.shape[0], -1, X.shape[-1])
        else:
            X_foundation = None

        if self.apply_nonstationary_norm:
            X, means, stdev = nonstationary_norm(X, missing_mask)

        reconstruction = self.model.imputation(X, None)

        if self.apply_nonstationary_norm:
            reconstruction = nonstationary_denorm(reconstruction, means, stdev)

        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction

        X_obs_z_contras = reconstruction
        X_obs_p_contras = self.contrastive_projection(X_obs_z_contras)

        if self.training:
            ones_mask = torch.ones_like(missing_mask)
            X_ori_in = X_ori
            if self.apply_nonstationary_norm:
                X_ori_in, means_ori, stdev_ori = nonstationary_norm(X_ori_in, ones_mask)
            reconstruction_ori = self.model.imputation(X_ori_in, None)
            if self.apply_nonstationary_norm:
                reconstruction_ori = nonstationary_denorm(reconstruction_ori, means_ori, stdev_ori)
            X_ori_z_contras = reconstruction_ori
            X_ori_p_contras = self.contrastive_projection(X_ori_z_contras)
        else:
            X_ori_z_contras = None
            X_ori_p_contras = None

        if self.align_type == "FM_align":
            X_ori_align = self.alignment_projection(X_obs_z_contras)
        else:
            X_ori_align = None

        return {
            "imputed_data": imputed_data,
            "reconstruction": reconstruction,
            "enc_out": reconstruction,
            "X_obs_z_contras": X_obs_z_contras,
            "X_obs_p_contras": X_obs_p_contras,
            "X_ori_z_contras": X_ori_z_contras,
            "X_ori_p_contras": X_ori_p_contras,
            "X_ori_align": X_ori_align,
            "X_foundation": X_foundation,
        }

    def calc_criterion(self, inputs: dict) -> dict:
        results = self.forward(inputs)
        X, missing_mask = inputs["X"], inputs["missing_mask"]
        reconstruction = results["reconstruction"]

        if self.training:
            loss1 = self.training_loss(reconstruction, X, missing_mask)

            has_view2 = ("X_2" in inputs) and ("missing_mask_2" in inputs)
            if has_view2:
                X_2 = inputs["X_2"]
                missing_mask_2 = inputs["missing_mask_2"]
                X_ori = inputs.get("X_ori", None)
                results2 = self.forward(
                    {
                        "X": X_2,
                        "missing_mask": missing_mask_2,
                        "X_ori": X_ori,
                    }
                )
                loss2 = self.training_loss(results2["reconstruction"], X_2, missing_mask_2)
                loss_recon = 0.5 * (loss1 + loss2)
            else:
                results2 = None
                loss_recon = loss1

            c1_v1 = self.contrastive_loss_v1(results=results)
            c1_v2 = self.contrastive_loss_v2(results=results)
            a1 = (
                self.alignment_loss(results=results)
                if self.align_type == "FM_align"
                else torch.tensor(0.0, device=missing_mask.device)
            )

            if has_view2 and (results2 is not None):
                c2_v1 = self.contrastive_loss_v1(results=results2)
                c2_v2 = self.contrastive_loss_v2(results=results2)
                a2 = (
                    self.alignment_loss(results=results2)
                    if self.align_type == "FM_align"
                    else torch.tensor(0.0, device=missing_mask.device)
                )
                results["Contrastive_loss_v1"] = 0.5 * (c1_v1 + c2_v1)
                results["Contrastive_loss_v2"] = 0.5 * (c1_v2 + c2_v2)
                if self.align_type == "FM_align":
                    results["Alignment_loss"] = 0.5 * (a1 + a2)
                else:
                    results["Alignment_loss"] = 0
            else:
                results["Contrastive_loss_v1"] = c1_v1
                results["Contrastive_loss_v2"] = c1_v2
                results["Alignment_loss"] = a1 if self.align_type == "FM_align" else 0

            results["loss"] = 0.0
            if "1" in self.loss_type:
                results["loss"] += loss_recon * self.loss_weight[0]
            if "3" in self.loss_type:
                if self.align_type == "contras_1":
                    results["loss"] += results["Contrastive_loss_v1"] * self.loss_weight[2]
                elif self.align_type == "contras_2":
                    results["loss"] += results["Contrastive_loss_v2"] * self.loss_weight[2]
                elif self.align_type == "FM_align":
                    results["loss"] += results["Alignment_loss"] * self.loss_weight[2]
        else:
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
            results["metric"] = self.validation_metric(reconstruction, X_ori, indicating_mask)

        return results
