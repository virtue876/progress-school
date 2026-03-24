"""
Core wrapper for iTransformer with optional alignment losses.
"""

# License: BSD-3-Clause

import os
import subprocess
import torch
import torch.nn as nn

from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import Criterion
from pypots.nn.modules.saits import SaitsLoss, SaitsEmbedding
from pypots.nn.modules.transformer import TransformerEncoder

from transformers import AutoModelForCausalLM

from ..loss import MyContrastiveLoss_v1, MyContrastiveLoss_v2, MyAlignmentLoss

import muyi.utils as muu

class _iTransformer(ModelCore):
    def __init__(
        self,
        loss_type: str,
        loss_weight: list,
        align_type: str,
        n_steps: int,
        n_features: int,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ffn: int,
        dropout: float,
        attn_dropout: float,
        ORT_weight: float,
        MIT_weight: float,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type

        self.n_layers = n_layers
        self.n_features = n_features
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight

        self.saits_embedding = SaitsEmbedding(n_steps, d_model, with_pos=False, dropout=dropout)
        self.encoder = TransformerEncoder(
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )
        self.output_projection = nn.Linear(d_model, n_steps)

        self.contrastive_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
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
                nn.Linear(d_model, n_features),
                nn.ReLU(),
                nn.Linear(n_features, n_features),
            )
        else:
            self.foundation_model = None
            self.alignment_projection = None

        self.contrastive_loss_v1 = MyContrastiveLoss_v1()
        self.contrastive_loss_v2 = MyContrastiveLoss_v2()
        self.alignment_loss = MyAlignmentLoss()

        # SAITS loss for ORT/MIT
        self.training_loss = SaitsLoss(ORT_weight, MIT_weight, training_loss)
        if validation_metric.__class__.__name__ == "Criterion":
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

    def _encode(self, X: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        input_X = torch.cat([X.permute(0, 2, 1), missing_mask.permute(0, 2, 1)], dim=1)
        input_X = self.saits_embedding(input_X)
        enc_out, _ = self.encoder(input_X)
        return enc_out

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
                X.reshape(-1, self.n_features), max_new_tokens=self.n_features
            )[:, -self.n_features :].reshape(X.shape[0], -1, self.n_features)
        else:
            X_foundation = None

        enc_out = self._encode(X, missing_mask)
        reconstruction = self.output_projection(enc_out)
        reconstruction = reconstruction.permute(0, 2, 1)[:, :, : self.n_features]
        imputed_data = missing_mask * X + (1 - missing_mask) * reconstruction

        X_obs_z_contras = enc_out
        X_obs_p_contras = self.contrastive_projection(X_obs_z_contras)

        if self.training:
            ones_mask = torch.ones_like(missing_mask)
            enc_ori = self._encode(X_ori, ones_mask)
            X_ori_z_contras = enc_ori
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
            "enc_out": enc_out,
            "X_obs_z_contras": X_obs_z_contras,
            "X_obs_p_contras": X_obs_p_contras,
            "X_ori_z_contras": X_ori_z_contras,
            "X_ori_p_contras": X_ori_p_contras,
            "X_ori_align": X_ori_align,
            "X_foundation": X_foundation,
        }

    def calc_criterion(self, inputs: dict) -> dict:
        results = self.forward(inputs)
        X_ori, indicating_mask, missing_mask = (
            inputs["X_ori"],
            inputs["indicating_mask"],
            inputs["missing_mask"],
        )
        reconstruction = results["reconstruction"]

        if self.training:
            loss1, ORT1, MIT1 = self.training_loss(
                reconstruction, X_ori, missing_mask, indicating_mask
            )

            has_view2 = ("X_2" in inputs) and ("missing_mask_2" in inputs) and ("indicating_mask_2" in inputs)
            if has_view2:
                X_2 = inputs["X_2"]
                missing_mask_2 = inputs["missing_mask_2"]
                indicating_mask_2 = inputs["indicating_mask_2"]

                results2 = self.forward(
                    {
                        "X": X_2,
                        "missing_mask": missing_mask_2,
                        "X_ori": X_ori,
                    }
                )
                loss2, ORT2, MIT2 = self.training_loss(
                    results2["reconstruction"], X_ori, missing_mask_2, indicating_mask_2
                )
                ORT_loss = 0.5 * (ORT1 + ORT2)
                MIT_loss = 0.5 * (MIT1 + MIT2)
                loss_recon = 0.5 * (loss1 + loss2)
            else:
                results2 = None
                ORT_loss = ORT1
                MIT_loss = MIT1
                loss_recon = loss1

            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss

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
            results["metric"] = self.validation_metric(reconstruction, X_ori, indicating_mask)

        return results
