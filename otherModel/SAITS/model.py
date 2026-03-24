"""
The implementation of SAITS for the partially-observed time-series imputation task.

"""

# License: BSD-3-Clause
# 本文依赖的组建分别负责什么
from typing import Union, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .core import _SAITS
from .data import DatasetForSAITS, DatasetForSAITS3B
from pypots.imputation.base import BaseNNImputer
from pypots.data.checking import key_in_data_set
from pypots.data.dataset import BaseDataset
from pypots.nn.modules.loss import Criterion, MAE, MSE
from pypots.optim.adam import Adam
from pypots.optim.base import Optimizer
from pypots.utils.logging import logger

# 2 这是“训练器子类”
# 父类：BaseNNImputer（通用训练循环）
# 子类：SAITS_MY（你在这里自定义：如何组装输入、用哪个 core 模型）
# SAITS_MY 不是“网络本体”，它更像“Trainer/Estimator”，负责把数据喂给网络并跑训练；网络本体是 self.model = _SAITS(...)
class SAITS_MY(BaseNNImputer):
    """The PyTorch implementation of the SAITS model :cite:`du2023SAITS`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_layers :
        The number of layers in the 1st and 2nd DMSA blocks in the SAITS model.

    d_model :
        The dimension of the model's backbone.
        It is the input dimension of the multi-head DMSA layers.

    n_heads :
        The number of heads in the multi-head DMSA mechanism.
        ``d_model`` must be divisible by ``n_heads``, and the result should be equal to ``d_k``.

    d_k :
        The dimension of the `keys` (K) and the `queries` (Q) in the DMSA mechanism.
        ``d_k`` should be the result of ``d_model`` divided by ``n_heads``. Although ``d_k`` can be directly calculated
        with given ``d_model`` and ``n_heads``, we want it be explicitly given together with ``d_v`` by users to ensure
        users be aware of them and to avoid any potential mistakes.

    d_v :
        The dimension of the `values` (V) in the DMSA mechanism.

    d_ffn :
        The dimension of the layer in the Feed-Forward Networks (FFN).

    dropout :
        The dropout rate for all fully-connected layers in the model.

    attn_dropout :
        The dropout rate for DMSA.

    diagonal_attention_mask :
        Whether to apply a diagonal attention mask to the self-attention mechanism.
        If so, the attention layers will use DMSA. Otherwise, the attention layers will use the original.

    ORT_weight :
        The weight for the ORT loss.

    MIT_weight :
        The weight for the MIT loss.

    batch_size :
        The batch size for training and evaluating the model.

    epochs :
        The number of epochs for training the model.

    patience :
        The patience for the early-stopping mechanism. Given a positive integer, the training process will be
        stopped when the model does not perform better after that number of epochs.
        Leaving it default as None will disable the early-stopping.

    training_loss:
        The customized loss function designed by users for training the model.
        If not given, will use the default loss as claimed in the original paper.

    validation_metric:
        The customized metric function designed by users for validating the model.
        If not given, will use the default MSE metric.

    optimizer :
        The optimizer for model training.
        If not given, will use a default Adam optimizer.

    num_workers :
        The number of subprocesses to use for data loading.
        `0` means data loading will be in the main process, i.e. there won't be subprocesses.

    device :
        The device for the model to run on. It can be a string, a :class:`torch.device` object, or a list of them.
        If not given, will try to use CUDA devices first (will use the default CUDA device if there are multiple),
        then CPUs, considering CUDA and CPU are so far the main devices for people to train ML models.
        If given a list of devices, e.g. ['cuda:0', 'cuda:1'], or [torch.device('cuda:0'), torch.device('cuda:1')] , the
        model will be parallely trained on the multiple devices (so far only support parallel training on CUDA devices).
        Other devices like Google TPU and Apple Silicon accelerator MPS may be added in the future.

    saving_path :
        The path for automatically saving model checkpoints and tensorboard files (i.e. loss values recorded during
        training into a tensorboard file). Will not save if not given.

    model_saving_strategy :
        The strategy to save model checkpoints. It has to be one of [None, "best", "better", "all"].
        No model will be saved when it is set as None.
        The "best" strategy will only automatically save the best model after the training finished.
        The "better" strategy will automatically save the model during training whenever the model performs
        better than in previous epochs.
        The "all" strategy will save every model after each epoch training.

    verbose :
        Whether to print out the training logs during the training process.
    """

    # 3 init做三件事——保存超参、构建 core 模型、配置优化器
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
        train_mr: float = 0.2,
        train_mr2: Optional[float] = None,
        dropout: float = 0,
        attn_dropout: float = 0,
        diagonal_attention_mask: bool = True,
        ORT_weight: int = 1,
        MIT_weight: int = 1,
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
    ):

        # 3.1 先调用父类构造：把训练通用参数交给 BaseNNImputer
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

        # 3.2 参数一致性检查
        if d_model != n_heads * d_k:
            logger.warning(
                "‼️ d_model must = n_heads * d_k, it should be divisible by n_heads "
                f"and the result should be equal to d_k, but got d_model={d_model}, n_heads={n_heads}, d_k={d_k}"
            )
            d_model = n_heads * d_k
            logger.warning(
                f"⚠️ d_model is reset to {d_model} = n_heads ({n_heads}) * d_k ({d_k})"
            )

        # 3.3 保存一堆超参
        self.n_steps = n_steps
        self.n_features = n_features
        # model hype-parameters
        self.loss_type = loss_type
        self.loss_weight = loss_weight
        self.align_type = align_type
        self.train_mr = float(train_mr)
        self.train_mr2 = float(train_mr if train_mr2 is None else train_mr2)
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.diagonal_attention_mask = diagonal_attention_mask
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight

        # set up the model 3.4 关键：实例化 core 模型 _SAITS 并挂到 self.model,这一步是“model.py 与 core.py 建立连接”的核心：
        self.model = _SAITS(
            loss_type=self.loss_type,
            loss_weight=self.loss_weight,
            align_type=self.align_type,
            n_layers=self.n_layers,
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
            diagonal_attention_mask=self.diagonal_attention_mask,
            ORT_weight=self.ORT_weight,
            MIT_weight=self.MIT_weight,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        # 打印模型参数量,把 self.model 放到你配置的 device 上（cuda/cpu）
        self._print_model_size()
        self._send_model_to_given_device()

        # set up the optimizer 3.5 配置优化器
        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()  # instantiate the optimizer if it is a class
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

    # 4 把 dataloader 的 batch 变成 core 需要的 dict
    # 4.1 训练输入组装
    # 把 batch 整理成 core 需要的格式
    def _assemble_input_for_training(self, data: list) -> dict:

        # 两分支
        # 从 Dataset 返回的 batch 解包出这些张量，再送到 device
        # (
        #     indices,
        #     X,
        #     missing_mask,
        #     X_ori,
        #     indicating_mask,
        # ) = self._send_data_to_given_device(data)
        # # 最后拼成 dict，作为 core 的 forward/calc_criterion 的输入
        # inputs = {
        #     "X": X,
        #     "missing_mask": missing_mask,
        #     "X_ori": X_ori,
        #     "indicating_mask": indicating_mask,
        # }
        data = list(self._send_data_to_given_device(data))

        # 三分支：8个元素
        if len(data) == 8:
            (
                indices,
                X, missing_mask,
                X_2, missing_mask_2,
                X_ori,
                indicating_mask, indicating_mask_2,
            ) = data

            inputs = {
                "X": X,
                "missing_mask": missing_mask,

                "X_2": X_2,
                "missing_mask_2": missing_mask_2,

                "X_ori": X_ori,

                "indicating_mask": indicating_mask,
                "indicating_mask_2": indicating_mask_2,
            }
            return inputs

        # 兼容旧双分支：5个元素
        elif len(data) == 5:
            indices, X, missing_mask, X_ori, indicating_mask = data
            inputs = {
                "X": X,
                "missing_mask": missing_mask,
                "X_ori": X_ori,
                "indicating_mask": indicating_mask,
            }
            return inputs

        else:
            raise ValueError(f"Unexpected batch length: {len(data)}")

        return inputs

    # 4.2 验证输入组装
    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    # 4.3 测试输入组装
    def _assemble_input_for_testing(self, data: list) -> dict:
        data = list(self._send_data_to_given_device(data))  # ★同样转 list
        indices, X, missing_mask = self._send_data_to_given_device(data)

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
        }
        return inputs

    # 5 把数据包装成 DataLoader，然后调用父类训练循环
    # 训练入口（构造 DataLoader，调用训练循环）
    def fit(
        self,
        train_set: Union[dict, str],
        val_set: Optional[Union[dict, str]] = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        # 构造训练dataloader
        # 双分支
        # training_set = DatasetForSAITS(train_set, return_X_ori=False, return_y=False, file_type=file_type)
        # 三分支
        training_set = DatasetForSAITS3B(
            train_set,
            return_X_ori=True,
            return_y=False,
            file_type=file_type,
            rate=self.train_mr,
            rate2=self.train_mr2,
        )
        training_loader = DataLoader(
            training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        batch = next(iter(training_loader))
        print("train batch len =", len(batch))
        for i, t in enumerate(batch):
            if torch.is_tensor(t):
                print(i, tuple(t.shape), t.dtype)
            else:
                print(i, type(t))
        val_loader = None
        # 构造验证dataloader
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_set = DatasetForSAITS(
                val_set, return_X_ori=True, return_y=False, file_type=file_type
            )
            val_loader = DataLoader(
                val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        # Step 2: train the model and freeze it
        # 调用父类训练循环
        self._train_model(training_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)

        # Step 3: save the model if necessary
        # 自动保存模型
        self._auto_save_model_if_necessary(
            confirm_saving=self.model_saving_strategy == "best"
        )

    @torch.no_grad()
    # 推理阶段:只跑forward,不跑calc_criterion
    # 推理入口（跑 forward，把结果拼起来）
    def predict(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
        diagonal_attention_mask: bool = True,
        return_latent_vars: bool = False,
    ) -> dict:
        """Make predictions for the input data with the trained model.

        Parameters
        ----------
        test_set :
            The dataset for model validating, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is time-series data for validating, can contain missing values, and y should be array-like of shape
            [n_samples], which is classification labels of X.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

        file_type :
            The type of the given file if test_set is a path string.

        diagonal_attention_mask :
            Whether to apply a diagonal attention mask to the self-attention mechanism in the testing stage.

        return_latent_vars :
            Whether to return the latent variables in SAITS, e.g. attention weights of two DMSA blocks and
            the weight matrix from the combination block, etc.

        Returns
        -------
        file_type :
            The dictionary containing the clustering results and latent variables if necessary.

        """
        self.model.eval()  # set the model to evaluation mode
        # Step 1: wrap the input data with classes Dataset and DataLoader
        # 6.1 构造测试dataLoader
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
        first_DMSA_attn_weights_collector = []
        second_DMSA_attn_weights_collector = []
        combining_weights_collector = []

        # Step 2: process the data with the model
        # 6.2核心
        for idx, data in enumerate(test_loader):
            inputs = self._assemble_input_for_testing(data)
            # 推理只调用_SAITS.forward()
            results = self.model.forward(inputs, diagonal_attention_mask)
            # 插补后的序列
            imputation_collector.append(results["imputed_data"])
            # 额外收集的对比投影表示（通常用于分析/可视化/下游任务）
            enc_out_collector.append(results["X_obs_p_contras"])

            if return_latent_vars:
                first_DMSA_attn_weights_collector.append(
                    results["first_DMSA_attn_weights"].cpu().numpy()
                )
                second_DMSA_attn_weights_collector.append(
                    results["second_DMSA_attn_weights"].cpu().numpy()
                )
                combining_weights_collector.append(
                    results["combining_weights"].cpu().numpy()
                )

        # Step 3: output collection and return
        # 6.3拼接输出并返回 dict
        imputation = torch.cat(imputation_collector).cpu().detach().numpy()
        result_dict = {
            "imputation": imputation,
        }

        if return_latent_vars:
            latent_var_collector = {
                "first_DMSA_attn_weights": np.concatenate(
                    first_DMSA_attn_weights_collector
                ),
                "second_DMSA_attn_weights": np.concatenate(
                    second_DMSA_attn_weights_collector
                ),
                "combining_weights": np.concatenate(combining_weights_collector),
            }
            result_dict["latent_vars"] = latent_var_collector

        result_dict["enc_out"] = torch.cat(enc_out_collector).cpu().detach().numpy()

        return result_dict
    # predict 的简化封装
    # 只要插补结果,不要其他信息
    def impute(
        self,
        test_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["imputation"]

    def get_all_info(
        self,
        data_set: Union[dict, str],
        file_type: str = "hdf5",
    ) -> np.ndarray:
        result_dict = self.predict(data_set, file_type=file_type)
        return result_dict
