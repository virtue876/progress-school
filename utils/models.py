from pypots.imputation import (
    SAITS,
    Transformer,
    DLinear,
    TCN,
    TimesNet,
    FreTS,
    PatchTST,
    SCINet,
    iTransformer,
    CSDI,
    GPVAE,
    TimeMixer,
    USGAN,
)

import sys
sys.path.append("../")
from otherModel import SAITS_MY, TimesNet_MY, GPVAE_MY, DLinear_MY, TCN_MY, Transformer_MY, iTransformer_MY, TimeMixer_MY
from otherModel.Transformer.model import Transformer_MY3B
from otherModel.Transformer.model import Transformer_MY3B_VIB

def get_model(args, n_features):
    if args.model == "SAITS":
        return SAITS(n_steps=args.n_steps, 
                    n_features=n_features,
                    n_layers=args.n_layers,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_k=args.d_k,
                    d_v=args.d_v,
                    d_ffn=args.d_ffn,
                    dropout=args.dropout,
                    batch_size=args.batch_size,
                    epochs=args.epochs)
    elif args.model == "Transformer":
        return Transformer(n_steps=args.n_steps, 
                           n_features=n_features,
                           n_layers=args.n_layers,
                           d_model=args.d_model,
                           n_heads=args.n_heads,
                           d_k=args.d_k,
                           d_v=args.d_v,
                           d_ffn=args.d_ffn,
                           dropout=args.dropout,
                           batch_size=args.batch_size,
                           epochs=args.epochs)
    elif args.model == "DLinear":
        return DLinear(n_steps=args.n_steps, 
                       n_features=n_features,
                       moving_avg_window_size=args.moving_avg_window_size,
                       individual=args.individual,
                       d_model=args.d_model,
                       batch_size=args.batch_size,
                       epochs=args.epochs)
    elif args.model == "tcn":
        return TCN(n_steps=args.n_steps, 
                   n_features=n_features,
                   n_levels=args.n_levels,
                   d_hidden=args.d_model,
                   kernel_size=args.kernel_size,
                   dropout=args.dropout,
                   batch_size=args.batch_size,
                   epochs=args.epochs)
    elif args.model == "TimesNet":
        return TimesNet(n_steps=args.n_steps, 
                        n_features=n_features,
                        n_layers=args.n_layers,
                        top_k=args.top_k_timesnet,
                        d_model=args.d_model,
                        d_ffn=args.d_ffn,
                        n_kernels=args.n_kernels,
                        dropout=args.dropout,
                        batch_size=args.batch_size,
                        epochs=args.epochs)
    elif args.model == "FreTS":
        return FreTS(n_steps=args.n_steps, 
                     n_features=n_features,
                     embed_size=args.d_model,
                     hidden_size=args.d_model,
                     batch_size=args.batch_size,
                     epochs=args.epochs)
    elif args.model == "PatchTST":
        return PatchTST(n_steps=args.n_steps, 
                        n_features=n_features,
                        patch_size=args.patch_size,
                        patch_stride=args.patch_stride,
                        n_layers=args.n_layers,
                        d_model=args.d_model,
                        n_heads=args.n_heads,
                        d_k=args.d_k,
                        d_v=args.d_v,
                        d_ffn=args.d_ffn,
                        dropout=args.dropout,
                        attn_dropout=args.attn_dropout,
                        batch_size=args.batch_size,
                        epochs=args.epochs)
    elif args.model == "SCINet":
        return SCINet(n_steps=args.n_steps, 
                      n_features=n_features,
                      n_stacks=args.n_stacks,
                      n_levels=args.n_levels,
                      n_groups=args.n_groups,
                      n_decoder_layers=args.n_decoder_layers,
                      d_hidden=args.d_model,
                      batch_size=args.batch_size,
                      epochs=args.epochs)
    elif args.model == "iTransformer":
        return iTransformer(n_steps=args.n_steps, 
                            n_features=n_features,
                            n_layers=args.n_layers,
                            d_model=args.d_model,
                            n_heads=args.n_heads,
                            d_k=args.d_k,
                            d_v=args.d_v,
                            d_ffn=args.d_ffn,
                            dropout=args.dropout,
                            batch_size=args.batch_size,
                            epochs=args.epochs)
    elif args.model == "CSDI":
        return CSDI(n_steps=args.n_steps, 
                    n_features=n_features,
                    n_layers=args.n_layers,
                    n_heads=args.n_heads,
                    n_channels=args.n_channels,
                    d_time_embedding=args.d_time_embedding,
                    d_feature_embedding=args.d_feature_embedding,
                    d_diffusion_embedding=args.d_diffusion_embedding,
                    n_diffusion_steps=args.n_diffusion_steps,
                    batch_size=args.batch_size,
                    epochs=args.epochs)
    elif args.model == "GPVAE":
        return GPVAE(n_steps=args.n_steps, 
                    n_features=n_features,
                    latent_size=args.d_model,
                    window_size=args.n_steps,
                    batch_size=args.batch_size,
                    epochs=args.epochs)
    elif args.model == "TimeMixer":
        return TimeMixer(n_steps=args.n_steps, 
                        n_features=n_features,
                        n_layers=args.n_layers,
                        top_k=args.top_k_time_mixer,
                        d_model=args.d_model,
                        d_ffn=args.d_ffn,
                        dropout=args.dropout,
                        batch_size=args.batch_size,
                        epochs=args.epochs)
    elif args.model == "USGAN":
        return USGAN(n_steps=args.n_steps, 
                    n_features=n_features,
                    rnn_hidden_size=args.d_model,
                    batch_size=args.batch_size,
                    epochs=args.epochs)
    elif args.model == "saits_my":
        return SAITS_MY(loss_type=args.loss_type, 
                        loss_weight=[args.mse_weight, args.kl_weight, args.align_weight], 
                        align_type=args.align_type, 
                        train_mr=float(getattr(args, "missing_rate", 0.2)),
                        train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
                        n_steps=args.n_steps, 
                        n_features=n_features,
                        n_layers=args.n_layers,
                        d_model=args.d_model,
                        n_heads=args.n_heads,
                        d_k=args.d_k,
                        d_v=args.d_v,
                        d_ffn=args.d_ffn,
                        dropout=args.dropout,
                        batch_size=args.batch_size,
                        epochs=args.epochs)
    elif args.model == "timesnet_my":
        return TimesNet_MY(loss_type=args.loss_type, 
                           loss_weight=[args.mse_weight, args.kl_weight, args.align_weight], 
                           align_type=args.align_type, 
                           train_mr=float(getattr(args, "missing_rate", 0.2)),
                           train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
                           n_steps=args.n_steps, 
                           n_features=n_features,
                           n_layers=args.n_layers,
                           top_k=args.top_k_timesnet,
                           d_model=args.d_model,
                           d_ffn=args.d_ffn,
                           n_kernels=args.n_kernels,
                           dropout=args.dropout,
                           batch_size=args.batch_size,
                           epochs=args.epochs)
    elif args.model == "gpvae_my":
        return GPVAE_MY(loss_type=args.loss_type,
                        loss_weight=[args.mse_weight, args.kl_weight, args.align_weight], 
                        align_type=args.align_type, 
                        n_steps=args.n_steps, 
                        n_features=n_features,
                        latent_size=args.d_model,
                        window_size=args.n_steps,
                        batch_size=args.batch_size,
                        epochs=args.epochs)
    elif args.model == "dlinear_my":
        return DLinear_MY(loss_type=args.loss_type, 
                          loss_weight=[args.mse_weight, args.kl_weight, args.align_weight], 
                          align_type=args.align_type, 
                          train_mr=float(getattr(args, "missing_rate", 0.2)),
                          train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
                          n_steps=args.n_steps, 
                          n_features=n_features,
                          moving_avg_window_size=args.moving_avg_window_size,
                          individual=args.individual,
                          d_model=args.d_model,
                          batch_size=args.batch_size,
                          epochs=args.epochs)
    elif args.model == "tcn_my":
        return TCN_MY(loss_type=args.loss_type, 
                      loss_weight=[args.mse_weight, args.kl_weight, args.align_weight], 
                      align_type=args.align_type, 
                      train_mr=float(getattr(args, "missing_rate", 0.2)),
                      train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
                      n_steps=args.n_steps, 
                      n_features=n_features,
                      n_levels=args.n_levels,
                      d_hidden=args.d_model,
                      kernel_size=args.kernel_size,
                      dropout=args.dropout,
                      batch_size=args.batch_size,
                      epochs=args.epochs)
    elif args.model == "itransformer_my":
        return iTransformer_MY(
            loss_type=args.loss_type,
            loss_weight=[args.mse_weight, args.kl_weight, args.align_weight],
            align_type=args.align_type,
            train_mr=float(getattr(args, "missing_rate", 0.2)),
            train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
            n_steps=args.n_steps,
            n_features=n_features,
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_k=args.d_k,
            d_v=args.d_v,
            d_ffn=args.d_ffn,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
    elif args.model == "timemixer_my":
        return TimeMixer_MY(
            loss_type=args.loss_type,
            loss_weight=[args.mse_weight, args.kl_weight, args.align_weight],
            align_type=args.align_type,
            train_mr=float(getattr(args, "missing_rate", 0.2)),
            train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
            n_steps=args.n_steps,
            n_features=n_features,
            n_layers=args.n_layers,
            d_model=args.d_model,
            d_ffn=args.d_ffn,
            dropout=args.dropout,
            top_k=args.top_k_time_mixer,
            channel_independence=False,
            decomp_method="moving_avg",
            moving_avg=5,
            downsampling_layers=3,
            downsampling_window=2,
            apply_nonstationary_norm=False,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )

    elif args.model == "transformer_my":
        return Transformer_MY(
            loss_type=args.loss_type,
            loss_weight=[args.mse_weight, args.kl_weight, args.align_weight],
            align_type=args.align_type,
            align_view12_weight=getattr(args, "align_view12_weight", None),
            align_teacher_weight=getattr(args, "align_teacher_weight", 1.0),
            align_view12_detach=bool(getattr(args, "align_view12_detach", 1)),
            align_teacher_detach=bool(getattr(args, "align_teacher_detach", 1)),
            n_steps=args.n_steps,
            n_features=n_features,
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_k=args.d_k,
            d_v=args.d_v,
            d_ffn=args.d_ffn,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
    elif args.model == "transformer_my3b":
        from otherModel.Transformer.model import Transformer_MY3B


        return Transformer_MY3B(
            loss_type=str(args.loss_type),
            loss_weight=[1.0, getattr(args, "kl_weight", 0.0), getattr(args, "align_weight", 0.0)],
            align_type=str(args.align_type),
            align_view12_weight=getattr(args, "align_view12_weight", None),
            align_teacher_weight=getattr(args, "align_teacher_weight", 1.0),
            align_view12_detach=bool(getattr(args, "align_view12_detach", 1)),
            align_teacher_detach=bool(getattr(args, "align_teacher_detach", 1)),

            n_steps=getattr(args, "n_steps", args.seq_len if hasattr(args, "seq_len") else 96),
            n_features=n_features,

            n_layers=getattr(args, "n_layers", 2),
            d_model=getattr(args, "d_model", 128),
            n_heads=getattr(args, "n_heads", 4),
            d_k=getattr(args, "d_k", 32),
            d_v=getattr(args, "d_v", 32),
            d_ffn=getattr(args, "d_ffn", 256),
            dropout=getattr(args, "dropout", 0.1),
            attn_dropout=getattr(args, "attn_dropout", 0.0),
            diagonal_attention_mask=True,

            ORT_weight=getattr(args, "ORT_weight", 1.0),
            MIT_weight=getattr(args, "MIT_weight", 1.0),

            batch_size=getattr(args, "batch_size", 32),
            epochs=getattr(args, "epochs", 30),

            # 关键：用 getattr 防止 Namespace 没有这些字段
            patience=getattr(args, "patience", None),
            num_workers=getattr(args, "num_workers", 0),
            optimizer=getattr(args, "optimizer", None) if hasattr(args, "optimizer") else None,
            device=getattr(args, "device", None),
            saving_path=getattr(args, "saving_path", None),
            model_saving_strategy=getattr(args, "model_saving_strategy", "best"),
            verbose=getattr(args, "verbose", True),

            # 3-branch 内部生成 miss1/miss2 的缺失率（train_mr）
            train_mr=float(getattr(args, "missing_rate", 0.2)),
            train_mr2=float(getattr(args, "missing_rate_2", getattr(args, "missing_rate", 0.2))),
        )
    elif args.model == "transformer_my3b_vib":
        from otherModel.Transformer.model import Transformer_MY3B_VIB
        return Transformer_MY3B_VIB(
            loss_type=args.loss_type,
            loss_weight=[args.mse_weight, args.kl_weight, args.align_weight],
            align_type=args.align_type,
            align_view12_weight=getattr(args, "align_view12_weight", None),
            align_teacher_weight=getattr(args, "align_teacher_weight", 1.0),
            align_view12_detach=bool(getattr(args, "align_view12_detach", 1)),
            align_teacher_detach=bool(getattr(args, "align_teacher_detach", 1)),

            n_steps=args.n_steps,
            n_features=n_features,

            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_k=args.d_k,
            d_v=args.d_v,
            d_ffn=args.d_ffn,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,

            diagonal_attention_mask=getattr(args, "diagonal_attention_mask", True),
            ORT_weight=getattr(args, "ORT_weight", 1.0),
            MIT_weight=getattr(args, "MIT_weight", 1.0),

            batch_size=args.batch_size,
            epochs=args.epochs,

            # 关键：用 getattr 防止 Namespace 没有这些字段
            patience=getattr(args, "patience", None),
            num_workers=getattr(args, "num_workers", 0),
            optimizer=getattr(args, "optimizer", None) if hasattr(args, "optimizer") else None,
            device=getattr(args, "device", None),
            saving_path=getattr(args, "saving_path", None),
            model_saving_strategy=getattr(args, "model_saving_strategy", "best"),
            verbose=getattr(args, "verbose", True),

            train_mr=float(args.missing_rate),
            train_mr2=float(getattr(args, "missing_rate_2", args.missing_rate)),
        )




    else:
        raise ValueError(f"Model {args.model} not found")
