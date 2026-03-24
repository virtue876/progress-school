"""
The core wrapper assembles the submodules of SAITS imputation model
and takes over the forward progress of the algorithm.

"""
# _SAITS 是“核心网络 + 计算loss的封装”

# License: BSD-3-Clause

import torch
import torch.nn as nn

from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import Criterion

from .backbone import BackboneSAITS

import subprocess
import os
from transformers import AutoModelForCausalLM

from ..loss import (
    MyContrastiveLoss_v1,
    MyContrastiveLoss_v2,
    MyAlignmentLoss,
)

import muyi.utils as muu

class _SAITS(ModelCore):

    # 3) __init__:把“主干 + 投影头 + 可选 foundation align + loss对象”都装好
    def __init__(
        self,
        loss_type: str,
        loss_weight: list,
        align_type: str,
        n_layers: int,
        n_steps: int,
        n_features: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ffn: int,
        dropout: float,
        attn_dropout: float,
        diagonal_attention_mask: bool,
        ORT_weight: float,
        MIT_weight: float,
        training_loss: Criterion,
        validation_metric: Criterion,
    ):
        # 3.1 保存超参与训练/验证 loss 接口
        super().__init__()
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type
        self.n_features = n_features
        self.n_layers = n_layers
        self.n_steps = n_steps
        self.diagonal_attention_mask = diagonal_attention_mask
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight
        self.training_loss = training_loss
        if validation_metric.__class__.__name__ == "Criterion":
            # in this case, we need validation_metric.lower_better in _train_model() so only pass Criterion()
            # we use training_loss as validation_metric for concrete calculation process
            self.validation_metric = self.training_loss
        else:
            self.validation_metric = validation_metric

        # 3.2 构建 SAITS 主干：BackboneSAITS
        self.encoder = BackboneSAITS(
            n_steps,
            n_features,
            n_layers,
            d_model,
            n_heads,
            d_k,
            d_v,
            d_ffn,
            dropout,
            attn_dropout,
        )

        # 3.3 构建对比投影头：contrastive_projection
        self.contrastive_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            # nn.BatchNorm1d(n_steps),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # 3.4 可选：foundation model 对齐模块
        if self.align_type == "FM_align":
            muu.color_print(
                f"!!!!!!!!!! Using foundation model (Time-MoE 50M Frozen) !!!!!!!!!!"
            )
            # self.foundation_model = AutoModelForCausalLM.from_pretrained(
            #     "Maple728/TimeMoE-50M",
            #     device_map="cuda",  # use "cpu" for CPU inference, and "cuda" for GPU inference.
            #     trust_remote_code=True,
            # )
            # 加载 Time-MoE：
            self.foundation_model = AutoModelForCausalLM.from_pretrained(
                "../Time-MoE/TimeMoE-50M",
                device_map="cuda",  # use "cpu" for CPU inference, and "cuda" for GPU inference.
                trust_remote_code=True,
            )

            self.foundation_model.requires_grad_(False)

            # alignment projection（把 encoder 的 d_model 映射到 n_features 空间）：
            self.alignment_projection = nn.Sequential(
                nn.Linear(d_model, n_features),
                nn.ReLU(),
                nn.Linear(n_features, n_features),
            )
        # 如果不是 FM_align，foundation_model 和 alignment_projection 都设为 None。
        else:
            self.foundation_model = None
            self.alignment_projection = None

        # 3.5 初始化 loss 对象(这些对象在 calc_criterion() 里使用)
        self.contrastive_loss_v1 = MyContrastiveLoss_v1()
        self.contrastive_loss_v2 = MyContrastiveLoss_v2()
        self.alignment_loss = MyAlignmentLoss()

    # 4) forward()：一次前向到底做了哪些事
    # 真正跑网络，输出 X_tilde_3 和 imputed_data
    def forward(
        self,
        inputs: dict,
        diagonal_attention_mask: bool = True,
    ) -> dict:
        # 原来
        # # 4.1 根据 self.training 决定读取哪些输入
        # # 训练模式
        # if self.training:
        #     X, X_ori, missing_mask = (
        #         inputs["X"],
        #         inputs["X_ori"],
        #         inputs["missing_mask"],
        #     )  # [B, T, N]
        # # 推理模式
        # else:
        #     X, missing_mask = (
        #         inputs["X"],
        #         inputs["missing_mask"],
        #     )  # [B, T, N]
        if self.training:
            X = inputs["X"]
            X_ori = inputs["X_ori"]
            missing_mask = inputs["missing_mask"]

            has_view2 = ("X_2" in inputs) and ("missing_mask_2" in inputs)
            if has_view2:
                X_2 = inputs["X_2"]
                missing_mask_2 = inputs["missing_mask_2"]
            else:
                X_2 = None
                missing_mask_2 = None
        else:
            X = inputs["X"]
            missing_mask = inputs["missing_mask"]
            has_view2 = False
            X_ori = None
            X_2 = None
            missing_mask_2 = None

        # 4.2 FM_align：先算 foundation 输出（作为“老师/目标”）
        if self.align_type == "FM_align":
            X_foundation = self.foundation_model.generate(
                X.reshape(-1, self.n_features), max_new_tokens=self.n_features
            )[:, -self.n_features :].reshape(X.shape[0], -1, self.n_features)
        else:
            X_foundation = None

        # determine the attention mask
        if (self.training and self.diagonal_attention_mask) or (
            (not self.training) and diagonal_attention_mask
        ):
            diagonal_attention_mask = (1 - torch.eye(self.n_steps)).to(X.device)
            # then broadcast on the batch axis
            diagonal_attention_mask = diagonal_attention_mask.unsqueeze(0)
        else:
            diagonal_attention_mask = None

        # SAITS processing
        # 4.4 SAITS 主干前向：得到三路重构与注意力权重

        # view1 X
        (
            enc_output_1,
            X_tilde_1,
            X_tilde_2,
            X_tilde_3,
            first_DMSA_attn_weights,
            second_DMSA_attn_weights,
            combining_weights,
        ) = self.encoder(X, missing_mask, diagonal_attention_mask)

        # 4.5 对比表征：Z 与投影 P
        X_obs_z_contras = enc_output_1
        X_obs_p_contras = self.contrastive_projection(X_obs_z_contras)

        # 新增view2 X_2
        if self.training and has_view2:
            (enc_output_1_2, X_tilde_1_2, X_tilde_2_2, X_tilde_3_2,
             first_DMSA_attn_weights_2, second_DMSA_attn_weights_2, combining_weights_2
             ) = self.encoder(X_2, missing_mask_2, diagonal_attention_mask)

            X_obs_z_contras_2 = enc_output_1_2
            X_obs_p_contras_2 = self.contrastive_projection(X_obs_z_contras_2)
        else:
            X_tilde_1_2 = X_tilde_2_2 = X_tilde_3_2 = None
            first_DMSA_attn_weights_2 = second_DMSA_attn_weights_2 = combining_weights_2 = None
            X_obs_z_contras_2 = X_obs_p_contras_2 = None

        # 训练模式下还会额外跑一遍 encoder 得到“全观测视图”的表征：
        # 对齐发生在 (X_obs_p_contras, X_ori_p_contras) 上
        # 教师
        if self.training:
            # only get the embedding of X_ori
            X_ori_z_contras = self.encoder(
                X_ori, torch.ones_like(missing_mask), diagonal_attention_mask
            )[0]
            X_ori_p_contras = self.contrastive_projection(X_ori_z_contras)
        else:
            X_ori_z_contras = None
            X_ori_p_contras = None

        #     4.6 FM_align：把 encoder 表征映射到 feature 空间
        if self.align_type == "FM_align":
            X_ori_align = self.alignment_projection(X_obs_z_contras)  # [B, N, T]
        else:
            X_ori_align = None

        # 4.7 生成最终插补序列 观测位置保留原值 + 缺失位置用 X_tilde_3 填
        # replace the observed part with values from X
        imputed_data = missing_mask * X + (1 - missing_mask) * X_tilde_3

        # 4.8 打包输出字典
        # ensemble the results as a dictionary for return
        results = {
            "first_DMSA_attn_weights": first_DMSA_attn_weights,
            "second_DMSA_attn_weights": second_DMSA_attn_weights,
            "combining_weights": combining_weights,
            "imputed_data": imputed_data,
            "X_tilde_1": X_tilde_1,
            "X_tilde_2": X_tilde_2,
            "X_tilde_3": X_tilde_3,
            "enc_out": enc_output_1,
            "X_obs_z_contras": X_obs_z_contras,  # [B, T, D]
            "X_obs_p_contras": X_obs_p_contras,  # [B, T, D]
            "X_ori_z_contras": X_ori_z_contras,  # [B, T, D]
            "X_ori_p_contras": X_ori_p_contras,  # [B, T, D]
            "X_foundation": X_foundation,  # [B, N, T]
            "X_ori_align": X_ori_align,  # [B, N, T]
        #新增
            "X_tilde_1_2": X_tilde_1_2,
            "X_tilde_2_2": X_tilde_2_2,
            "X_tilde_3_2": X_tilde_3_2,
            "X_obs_z_contras_2": X_obs_z_contras_2,
            "X_obs_p_contras_2": X_obs_p_contras_2,
            "missing_mask_2": missing_mask_2,
        }

        return results
    # 训练阶段计算 loss；验证阶段计算 metric
    # 训练/验证时算 loss 或 metric

    def calc_criterion(self, inputs: dict) -> dict:
        # 1) forward 产出重构与embedding等
        results = self.forward(inputs)

        # 2) 训练 or 验证 分支
        if self.training:
            # ---- 必要输入（训练一定有）----
            X = inputs["X"]
            missing_mask = inputs["missing_mask"]
            X_ori = inputs["X_ori"]
            indicating_mask = inputs["indicating_mask"]

            # 是否存在第二视图
            has_view2 = ("X_2" in inputs) and ("missing_mask_2" in inputs) and (
                    results.get("X_tilde_3_2", None) is not None
            )

            # -----------------------------
            # A) Recon loss: ORT + MIT
            # -----------------------------
            # ORT view1
            ORT_1 = (
                            self.training_loss(results["X_tilde_1"], X, missing_mask)
                            + self.training_loss(results["X_tilde_2"], X, missing_mask)
                            + self.training_loss(results["X_tilde_3"], X, missing_mask)
                    ) / 3.0

            # MIT view1（只在 indicating_mask=1 的“人工缺失位置”算）
            MIT_1 = self.training_loss(results["X_tilde_3"], X_ori, indicating_mask)

            if has_view2:
                X_2 = inputs["X_2"]
                missing_mask_2 = inputs["missing_mask_2"]
                indicating_mask_2 = inputs["indicating_mask_2"]

                # ORT view2
                ORT_2 = (
                                self.training_loss(results["X_tilde_1_2"], X_2, missing_mask_2)
                                + self.training_loss(results["X_tilde_2_2"], X_2, missing_mask_2)
                                + self.training_loss(results["X_tilde_3_2"], X_2, missing_mask_2)
                        ) / 3.0

                # MIT view2
                MIT_2 = self.training_loss(results["X_tilde_3_2"], X_ori, indicating_mask_2)

                ORT_loss = (ORT_1 + ORT_2) / 2.0
                MIT_loss = (MIT_1 + MIT_2) / 2.0
            else:
                ORT_loss = ORT_1
                MIT_loss = MIT_1

            # 加权（保持你原来写法）
            ORT_loss = self.ORT_weight * ORT_loss
            MIT_loss = self.MIT_weight * MIT_loss

            loss_recon = ORT_loss + MIT_loss

            results["ORT_loss"] = ORT_loss
            results["MIT_loss"] = MIT_loss

            # -----------------------------
            # B) Align loss（你原来的对比/对齐）
            # -----------------------------
            # results["Contrastive_loss_v1"] = self.contrastive_loss_v1(results=results)
            # results["Contrastive_loss_v2"] = self.contrastive_loss_v2(results=results)

            # strict teacher: stop-grad + no projector (use FULL encoder output)
            if results.get("X_ori_z_contras", None) is not None:
                teacher = results["X_ori_z_contras"].detach()
                results["X_ori_z_contras"] = teacher
                results["X_ori_p_contras"] = teacher

            # 加权对其
            # ------- contrastive loss for view1 -------
            c1_v1 = self.contrastive_loss_v1(results=results)
            c1_v2 = self.contrastive_loss_v2(results=results)

            # ------- if view2 exists: compute again and average -------
            has_view2 = ("X_obs_p_contras_2" in results) and (results["X_obs_p_contras_2"] is not None)

            if has_view2:
                # backup view1 keys
                _bak_p = results["X_obs_p_contras"]
                _bak_z = results["X_obs_z_contras"]

                # swap in view2
                results["X_obs_p_contras"] = results["X_obs_p_contras_2"]
                results["X_obs_z_contras"] = results["X_obs_z_contras_2"]

                c2_v1 = self.contrastive_loss_v1(results=results)
                c2_v2 = self.contrastive_loss_v2(results=results)

                # restore
                results["X_obs_p_contras"] = _bak_p
                results["X_obs_z_contras"] = _bak_z

                results["Contrastive_loss_v1"] = (c1_v1 + c2_v1) / 2.0
                results["Contrastive_loss_v2"] = (c1_v2 + c2_v2) / 2.0
            else:
                results["Contrastive_loss_v1"] = c1_v1
                results["Contrastive_loss_v2"] = c1_v2

            if self.align_type == "FM_align":
                results["Alignment_loss"] = self.alignment_loss(results=results)
            else:
                results["Alignment_loss"] = 0

            # -----------------------------
            # C) 总 loss = 0 起步，再按 loss_type 添加
            # -----------------------------
            results["loss"] = 0.0

            # "1" -> recon loss
            if "1" in self.loss_type:
                results["loss"] += loss_recon * self.loss_weight[0]

            # "3" -> alignment loss
            if "3" in self.loss_type:
                if self.align_type == "contras_1":
                    results["loss"] += results["Contrastive_loss_v1"] * self.loss_weight[2]
                elif self.align_type == "contras_2":
                    results["loss"] += results["Contrastive_loss_v2"] * self.loss_weight[2]
                elif self.align_type == "FM_align":
                    results["loss"] += results["Alignment_loss"] * self.loss_weight[2]

            return results

        else:
            # 验证阶段：算 metric（你的 val_loader 一般会提供 X_ori/indicating_mask）
            X_ori = inputs["X_ori"]
            indicating_mask = inputs["indicating_mask"]
            results["metric"] = self.validation_metric(results["X_tilde_3"], X_ori, indicating_mask)
            return results

    # def calc_criterion(self, inputs: dict) -> dict:
    #     # 5.1 一进来先跑 forward
    #     results = self.forward(inputs)
    #     # 5.2 取出重构与输入
    #     X_tilde_1, X_tilde_2, X_tilde_3 = (
    #         results["X_tilde_1"],
    #         results["X_tilde_2"],
    #         results["X_tilde_3"],
    #     )
    #     X, missing_mask = inputs["X"], inputs["missing_mask"]
    #
    #     # 5.3 训练模式：ORT + MIT +（可选）对比/对齐
    #     if (
    #         # 训练分支条件：
    #         self.training
    #     ):  # if in the training mode (the training stage), return loss result from training_loss
    #         # `loss` is always the item for backward propagating to update the model
    #         X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
    #
    #         # calculate loss for the observed reconstruction task (ORT)
    #         # this calculation is more complicated that pypots.nn.modules.saits.SaitsLoss because
    #         # SAITS model structure has three parts of representation
    #         # ORT：Observed Reconstruction Task（只在观测位置算）
    #         ORT_loss = 0
    #         ORT_loss += self.training_loss(X_tilde_1, X, missing_mask)
    #         ORT_loss += self.training_loss(X_tilde_2, X, missing_mask)
    #         ORT_loss += self.training_loss(X_tilde_3, X, missing_mask)
    #         ORT_loss /= 3
    #         ORT_loss = self.ORT_weight * ORT_loss
    #
    #         # (2) MIT：Masked Imputation Task（只在“人工抠掉”的位置算）
    #         MIT_loss = self.MIT_weight * self.training_loss(
    #             X_tilde_3, X_ori, indicating_mask
    #         )
    #         # `loss` is always the item for backward propagating to update the model
    #         # 重构损失计算
    #         loss = ORT_loss + MIT_loss
    #
    #         results["ORT_loss"] = ORT_loss
    #         results["MIT_loss"] = MIT_loss
    #
    #         results["Contrastive_loss_v1"] = self.contrastive_loss_v1(results=results)
    #         results["Contrastive_loss_v2"] = self.contrastive_loss_v2(results=results)
    #         if self.align_type == "FM_align":
    #             results["Alignment_loss"] = self.alignment_loss(results=results)
    #         else:
    #             results["Alignment_loss"] = 0
    #
    #         results["loss"] = 0.0
    #         if "1" in self.loss_type:
    #             results["loss"] += loss * self.loss_weight[0]
    #         if "3" in self.loss_type:
    #             if self.align_type == "contras_1":
    #                 results["loss"] += (
    #                     results["Contrastive_loss_v1"] * self.loss_weight[2]
    #                 )
    #             elif self.align_type == "contras_2":
    #                 results["loss"] += (
    #                     results["Contrastive_loss_v2"] * self.loss_weight[2]
    #                 )
    #             elif self.align_type == "FM_align":
    #                 results["loss"] += results["Alignment_loss"] * self.loss_weight[2]
    #     else:  # if in the eval mode (the validation stage), return metric result from validation_metric
    #         X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
    #         results["metric"] = self.validation_metric(
    #             X_tilde_3, X_ori, indicating_mask
    #         )
    #
    #     return results
