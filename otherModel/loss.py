import torch
import torch.nn as nn
import torch.nn.functional as F

from pypots.nn.modules.loss import Criterion, MAE, MSE, RMSE, MRE

import muyi.utils as muu

class MyBasicLoss(nn.Module):
    def __init__(
        self,
        ORT_weight,  # ORT (Observed Reconstruction Task)
        MIT_weight,  # MIT (Masked Imputation Task)
        loss_calc_func: Criterion = MSE(),
    ):
        super().__init__()
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight
        self.loss_calc_func = loss_calc_func

    def forward(self, reconstruction, X_ori, missing_mask, indicating_mask):
        # calculate loss for the observed reconstruction task (ORT)
        ORT_loss = self.ORT_weight * self.loss_calc_func(
            reconstruction, X_ori, missing_mask
        )
        # calculate loss for the masked imputation task (MIT)
        MIT_loss = self.MIT_weight * self.loss_calc_func(
            reconstruction, X_ori, indicating_mask
        )
        # calculate the loss to back propagate for model updating
        loss = ORT_loss + MIT_loss
        return loss, ORT_loss, MIT_loss

# class MyContrastiveLoss_v1(nn.Module):
#     # def __init__(
#     #     self,
#     #     loss_calc_func: Criterion = nn.CrossEntropyLoss(),
#     # ):
#     #     super().__init__()
#     #     self.loss_calc_func = loss_calc_func
#     #
#     # def forward(self, results):
#     #     # calculate loss for the observed reconstruction task (ORT)
#     #     X_obs_z, X_obs_p, X_ori_z, X_ori_p = (
#     #         results["X_obs_z_contras"],
#     #         results["X_obs_p_contras"],
#     #         results["X_ori_z_contras"],
#     #         results["X_ori_p_contras"],
#     #     )
#     #
#     #     X_obs_p = nn.functional.normalize(X_obs_p, dim=-1)
#     #     X_ori_p = nn.functional.normalize(X_ori_p, dim=-1)
#     #     X_ori_p = X_ori_p.detach()
#     #
#     #     logit_pos_neg = torch.matmul(X_obs_p, X_ori_p.transpose(-1, -2))
#     #     label_pos_neg = (
#     #         torch.arange(X_obs_p.shape[1])
#     #         .to(X_obs_p.device)
#     #         .repeat(logit_pos_neg.shape[0], 1)
#     #     )
#     #
#     #     ContrastiveLoss = self.loss_calc_func(logit_pos_neg, label_pos_neg)
#     #
#     #     # calculate the loss to back propagate for model updating
#     #     return ContrastiveLoss
#     def __init__(
#             self,
#             loss_calc_func: Criterion = nn.CrossEntropyLoss(),
#             temperature: float = 1.0,  # 可选，不想用就保持 1.0
#     ):
#         super().__init__()
#         self.loss_calc_func = loss_calc_func
#         self.temperature = temperature
#
#     def _loss_one_view(self, X_obs_p: torch.Tensor, X_ori_p: torch.Tensor) -> torch.Tensor:
#         """
#         单个视图的对比损失：
#         X_obs_p: [B, T, D]
#         X_ori_p: [B, T, D]
#         """
#         # normalize
#         X_obs_p = F.normalize(X_obs_p, dim=-1)
#         X_ori_p = F.normalize(X_ori_p, dim=-1).detach()
#
#         # logits: [B, T, T]
#         logit_pos_neg = torch.matmul(X_obs_p, X_ori_p.transpose(-1, -2))
#         if self.temperature is not None and self.temperature != 1.0:
#             logit_pos_neg = logit_pos_neg / self.temperature
#
#         B, T, _ = logit_pos_neg.shape
#
#         # CrossEntropy 需要 input=[N,C], target=[N]
#         logit_flat = logit_pos_neg.reshape(B * T, T)  # [B*T, T]
#         label_flat = torch.arange(T, device=logit_flat.device).repeat(B)  # [B*T]
#
#         return self.loss_calc_func(logit_flat, label_flat)
#
#     def forward(self, results):
#         # 读取你原来的 key（保持不变，core 无需改）
#         X_obs_p = results["X_obs_p_contras"]
#         X_ori_p = results["X_ori_p_contras"]
#
#         # view1
#         loss1 = self._loss_one_view(X_obs_p, X_ori_p)
#
#         # view2（如果存在三分支）
#         if ("X_obs_p_contras_2" in results) and (results["X_obs_p_contras_2"] is not None):
#             loss2 = self._loss_one_view(results["X_obs_p_contras_2"], X_ori_p)
#             return 0.5 * (loss1 + loss2)
#
#         return loss1
class MyContrastiveLoss_v1(nn.Module):
    """
    InfoNCE-style time-step contrastive loss.

    - Teacher alignment:
        view1 (X_obs_p_contras)  vs teacher (X_ori_p_contras)
        view2 (X_obs_p_contras_2) vs teacher (X_ori_p_contras)  [optional]
    - Explicit view1-view2 alignment:
        view1 vs view2  (time-step matching)  [optional]

    Total:
        L = 0.5*(L(v1, teacher) + L(v2, teacher)) + alpha * L(v1, v2)
        (If no view2, it falls back to L(v1, teacher))
    """

    def __init__(
        self,
        loss_calc_func: Criterion = nn.CrossEntropyLoss(),
        temperature: float = 1.0,
        view12_weight: float | None = None,   # alpha: weight for explicit view1-view2 alignment; None->default 0.5
        teacher_weight: float = 1.0,          # weight for view->teacher alignment term
        detach_view2_in_view12: bool = True,  # stabilize by stopping grad on view2 in v1-v2 term
        detach_teacher: bool = True,          # whether to stop-grad teacher in view->teacher term
    ):
        super().__init__()
        self.loss_calc_func = loss_calc_func
        self.temperature = temperature
        self.view12_weight = 0.5 if view12_weight is None else view12_weight
        self.teacher_weight = teacher_weight
        self.detach_view2_in_view12 = detach_view2_in_view12
        self.detach_teacher = detach_teacher

    def _loss_one_view(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Compute time-step classification contrastive loss:
        For each t in A, classify the matching t in B among T candidates.

        A: [B, T, D]
        B: [B, T, D]
        """
        A = F.normalize(A, dim=-1)
        B = F.normalize(B, dim=-1).detach()

        logits = torch.matmul(A, B.transpose(-1, -2))  # [B, T, T]
        if self.temperature is not None and self.temperature != 1.0:
            logits = logits / self.temperature

        Bsz, T, _ = logits.shape
        logits_flat = logits.reshape(Bsz * T, T)  # [B*T, T]
        labels_flat = torch.arange(T, device=logits.device).repeat(Bsz)  # [B*T]

        return self.loss_calc_func(logits_flat, labels_flat)

    def _loss_one_view_no_detach(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Same as _loss_one_view, but does NOT detach B by default.
        Used for explicit view1-view2 alignment when you want both sides trainable.
        """
        A = F.normalize(A, dim=-1)
        B = F.normalize(B, dim=-1)

        logits = torch.matmul(A, B.transpose(-1, -2))  # [B, T, T]
        if self.temperature is not None and self.temperature != 1.0:
            logits = logits / self.temperature

        Bsz, T, _ = logits.shape
        logits_flat = logits.reshape(Bsz * T, T)
        labels_flat = torch.arange(T, device=logits.device).repeat(Bsz)

        return self.loss_calc_func(logits_flat, labels_flat)

    def forward(self, results):
        # ---- teacher embeddings (complete view) ----
        teacher_p = results["X_ori_p_contras"]

        # ---- view1 ----
        v1 = results["X_obs_p_contras"]
        if self.detach_teacher:
            loss_v1_teacher = self._loss_one_view(v1, teacher_p)
        else:
            loss_v1_teacher = self._loss_one_view_no_detach(v1, teacher_p)

        # ---- if no view2, fallback ----
        if ("X_obs_p_contras_2" not in results) or (results["X_obs_p_contras_2"] is None):
            return loss_v1_teacher * self.teacher_weight

        # ---- view2 ----
        v2 = results["X_obs_p_contras_2"]
        if self.detach_teacher:
            loss_v2_teacher = self._loss_one_view(v2, teacher_p)
        else:
            loss_v2_teacher = self._loss_one_view_no_detach(v2, teacher_p)

        # ---- explicit view1-view2 alignment ----
        if self.view12_weight > 0:
            if self.detach_view2_in_view12:
                # stabilize: only update view1 from this term
                loss_v1_v2 = self._loss_one_view(v1, v2.detach())
            else:
                # both sides updated
                loss_v1_v2 = self._loss_one_view_no_detach(v1, v2)

            loss_teacher = 0.5 * (loss_v1_teacher + loss_v2_teacher)
            total = loss_teacher * self.teacher_weight + self.view12_weight * loss_v1_v2
            return total

        # no explicit term
        return 0.5 * (loss_v1_teacher + loss_v2_teacher) * self.teacher_weight

# class MyContrastiveLoss_v2(nn.Module):
#     # def __init__(
#     #     self,
#     #     loss_calc_func: Criterion = nn.CosineSimilarity(eps=1e-8, dim=1),
#     # ):
#     #     super().__init__()
#     #     self.loss_calc_func = loss_calc_func
#     #
#     # def forward(self, results):
#     #     # calculate loss for the observed reconstruction task (ORT)
#     #     ContrastiveLoss = (
#     #         1
#     #         - (
#     #             self.loss_calc_func(
#     #                 results["X_obs_p_contras"],
#     #                 results["X_ori_z_contras"].detach(),
#     #                 # results["X_obs_z_contras"],
#     #                 # results["X_ori_z_contras"].detach(),
#     #             ).mean()
#     #             # + self.loss_calc_func(
#     #             #     results["X_ori_p"], results["X_obs_z"].detach()
#     #             # ).mean()
#     #         )
#     #         # * 0.5
#     #     )
#     #
#     #     # calculate the loss to back propagate for model updating
#     #     return ContrastiveLoss
#
#     """
#         Cosine alignment loss for embeddings.
#
#         - view1: X_obs_p_contras vs X_ori_z_contras
#         - view2: X_obs_p_contras_2 vs X_ori_z_contras (if exists), then average
#         """
#
#     def __init__(self, eps: float = 1e-8):
#         super().__init__()
#         self.eps = eps
#
#     def _loss_one_view(self, X_obs_p: torch.Tensor, X_ori_z: torch.Tensor) -> torch.Tensor:
#         """
#         X_obs_p: [B, T, D]
#         X_ori_z: [B, T, D]
#         """
#         X_obs_p = F.normalize(X_obs_p, dim=-1, eps=self.eps)
#         X_ori_z = F.normalize(X_ori_z.detach(), dim=-1, eps=self.eps)
#
#         # cosine on embedding dim D -> [B, T]
#         cos = F.cosine_similarity(X_obs_p, X_ori_z, dim=-1, eps=self.eps)
#         return 1.0 - cos.mean()
#
#     def forward(self, results):
#         # view1
#         loss1 = self._loss_one_view(
#             results["X_obs_p_contras"],
#             results["X_ori_z_contras"],
#         )
#
#         # view2 (3-branch)
#         if ("X_obs_p_contras_2" in results) and (results["X_obs_p_contras_2"] is not None):
#             loss2 = self._loss_one_view(
#                 results["X_obs_p_contras_2"],
#                 results["X_ori_z_contras"],
#             )
#             return 0.5 * (loss1 + loss2)
#
#         return loss1
class MyContrastiveLoss_v2(nn.Module):
    """
    Cosine alignment loss with explicit view1-view2 alignment.

    loss = avg( loss(view1, teacher), loss(view2, teacher) ) + alpha * loss(view1, view2)

    - view1: results["X_obs_p_contras"]
    - view2: results["X_obs_p_contras_2"] (optional, only in 3-branch)
    - teacher: results["X_ori_p_contras"] (or change to X_ori_z_contras if you prefer)
    """
    def __init__(
        self,
        eps: float = 1e-8,
        view12_weight: float = 0.5,
        detach_view2: bool = True,
        detach_teacher: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.view12_weight = view12_weight   # alpha
        self.detach_view2 = detach_view2     # whether to stop gradient on view2 in view1-view2 term
        self.detach_teacher = detach_teacher

    def _cos_align(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        A, B: [B, T, D]
        return: scalar 1 - mean(cos(A,B))
        """
        A = F.normalize(A, dim=-1, eps=self.eps)
        B = F.normalize(B, dim=-1, eps=self.eps)
        cos = F.cosine_similarity(A, B, dim=-1, eps=self.eps)  # [B, T]
        return 1.0 - cos.mean()

    def forward(self, results):
        # ---- choose teacher embedding (recommended: p-to-p) ----
        teacher = results["X_ori_p_contras"]
        if self.detach_teacher:
            teacher = teacher.detach()

        # ---- view1 vs teacher ----
        v1 = results["X_obs_p_contras"]
        loss1 = self._cos_align(v1, teacher)

        # ---- if no view2, fallback to 2-branch ----
        if ("X_obs_p_contras_2" not in results) or (results["X_obs_p_contras_2"] is None):
            return loss1

        # ---- view2 vs teacher ----
        v2 = results["X_obs_p_contras_2"]
        loss2 = self._cos_align(v2, teacher)

        # ---- explicit view1 vs view2 ----
        v2_for_12 = v2.detach() if self.detach_view2 else v2
        loss12 = self._cos_align(v1, v2_for_12)

        # ---- combine ----
        loss_teacher = 0.5 * (loss1 + loss2)
        total = loss_teacher + self.view12_weight * loss12
        return total

class MyAlignmentLoss(nn.Module):
    def __init__(
        self,
        loss_calc_func: Criterion = nn.CosineSimilarity(eps=1e-8, dim=1),
    ):
        super().__init__()
        self.loss_calc_func = loss_calc_func

    def forward(self, results):
        # calculate loss for the observed reconstruction task (ORT)
        AlignmentLoss = 1 - (
            self.loss_calc_func(
                results["X_foundation"].detach(), results["X_ori_align"]
            ).mean()
        )

        # calculate the loss to back propagate for model updating
        return AlignmentLoss
