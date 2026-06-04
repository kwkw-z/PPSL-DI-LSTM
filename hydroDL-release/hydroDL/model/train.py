import numpy as np
import torch
import time
import os
from time import sleep
from tqdm import trange

from hydroDL.model.settings import make_train_settings
from hydroDL.model.data.load.train.default import load_data
from hydroDL.model.wrappers.ModelWrapper import ModelWrapper
from hydroDL.model import crit
import hydroDL.core.logger as logger

log = logger.get_logger("model.train_.train")


def trainModel(
    model,
    x,
    y,
    c,
    lossFun,
    nEpoch=500,
    load_data=load_data,
    miniBatch=[100, 30],
    saveEpoch=100,
    saveFolder=None,
    mode="seq2seq",
    bufftime=0,
    selective_cfg=None,   # <--- 新增：选择学习配置（可为 None）
):
   
    # ============ 1. 解析选择学习配置 ============
    use_selective = False
    if (
        selective_cfg is not None
        and selective_cfg.get("enable", False)
        and isinstance(lossFun, crit.RmseLoss)
    ):
        use_selective = True
        q_low = float(selective_cfg.get("q_low", 0.3))
        q_high = float(selective_cfg.get("q_high", 0.95))
        extreme_weight = float(selective_cfg.get("extreme_weight", 3.0))
        mode = selective_cfg.get("mode", "both")  # "low", "high", "both"
    # ==========================================

    optim = torch.optim.Adadelta(model.parameters())

    if saveFolder is not None:
        runFile = os.path.join(saveFolder, "run.csv")
        rf = open(runFile, "w+")

    # 准备训练数据迭代设置
    inputs, settings = make_train_settings(model, x, y, c, nEpoch, miniBatch, bufftime)

    if torch.cuda.is_available():
        lossFun = lossFun.cuda()

    # ============ 2. 若启用选择学习，预先计算“全局”高/低流阈值 ============
    if use_selective:
        # y: numpy, shape [nbasin, nt, ny]
        y_np = y
        if y_np.ndim == 3:
            y_np = y_np[:, :, 0]  # 只取第一个目标：径流 [nb, nt]

        valid = np.isfinite(y_np)
        y_flat = y_np[valid]
        if y_flat.size > 0:
            low_th = np.quantile(y_flat, q_low)   # 全局低流阈值
            high_th = np.quantile(y_flat, q_high) # 全局高流阈值
        else:
            low_th, high_th = 0.0, 0.0

        device = next(model.parameters()).device
        low_th_t = torch.tensor(low_th, dtype=torch.float32, device=device)
        high_th_t = torch.tensor(high_th, dtype=torch.float32, device=device)

        log.info(
            f"[Selective] enable=True, q_low={q_low}, q_high={q_high}, "
            f"low_th={low_th:.4f}, high_th={high_th:.4f}, "
            f"extreme_weight={extreme_weight}, mode={mode}"
        )
    # ==================================================================

    _model_ = ModelWrapper(model)

    with trange(1, nEpoch + 1) as pbar:
        for iEpoch in pbar:
            pbar.set_description(f"Training {_model_.model.name}")

            baseLossEp = 0.0   # 未加权 RMSE（epoch 平均）
            selLossEp = 0.0    # 若启用选择学习，则为加权 RMSE；否则与 baseLossEp 一样

            t0 = time.time()

            for iIter in range(settings["nIterEp"]):
                _model_.zero_grad()
                dataDict, iGrid = load_data(inputs, settings)
                results = _model_(dataDict)

                # 注意 bufftime
                y_pred = results["yP"][bufftime:, :, :]  # [T, B, ny]
                y_true = dataDict["yTrain"]              # [T, B, ny]

                # ===== 情况1：启用选择学习（且 lossFun 是 RmseLoss） =====
                if use_selective:
                    device = y_true.device

                    # 阈值 broadcast 到 [1,1,1]
                    low_th_batch = low_th_t.view(1, 1, 1).to(device)
                    high_th_batch = high_th_t.view(1, 1, 1).to(device)

                    if mode == "low":
                        extreme_mask = (y_true <= low_th_batch).float()
                    elif mode == "high":
                        extreme_mask = (y_true >= high_th_batch).float()
                    else:  # "both"
                        extreme_mask = (
                            (y_true <= low_th_batch) | (y_true >= high_th_batch)
                        ).float()

                    weights = 1.0 + (extreme_weight - 1.0) * extreme_mask  # [T,B,ny]

                    # NaN 掩蔽
                    valid_mask = torch.isfinite(y_true) & torch.isfinite(y_pred)
                    valid = valid_mask.float()

                    y_true_m = torch.where(valid_mask, y_true, torch.zeros_like(y_true))
                    y_pred_m = torch.where(valid_mask, y_pred, torch.zeros_like(y_pred))

                    se = (y_pred_m - y_true_m) ** 2  # [T,B,ny]

                    # base_loss: 无权重 RMSE
                    n_valid = valid.sum()
                    if n_valid > 0:
                        mse_base = se.sum() / (n_valid + 1e-8)
                        base_loss = torch.sqrt(mse_base + 1e-8)
                    else:
                        base_loss = (y_pred_m * 0).sum()

                    # sel_loss: 极端加权 RMSE
                    w_eff = weights * valid
                    w_sum = w_eff.sum()
                    if w_sum > 0:
                        weighted_mse = (se * w_eff).sum() / (w_sum + 1e-8)
                        sel_loss = torch.sqrt(weighted_mse + 1e-8)
                    else:
                        sel_loss = base_loss

                    loss = sel_loss

                # ===== 情况2：未启用选择学习（或 lossFun 不是 RmseLoss） =====
                else:
                    if isinstance(lossFun, (crit.NSELossBatch, crit.NSESqrtLossBatch)):
                        base_loss = lossFun(y_pred, y_true, igrid=iGrid)
                    else:
                        base_loss = lossFun(y_pred, y_true)
                    loss = base_loss
                    sel_loss = base_loss

                # 反向传播
                if torch.isnan(loss):
                    log.warning(f"NaN loss at epoch {iEpoch}, iter {iIter}")
                loss.backward()
                optim.step()

                baseLossEp += float(base_loss.detach().cpu().item())
                selLossEp += float(sel_loss.detach().cpu().item())

            # 每个 epoch 取均值
            baseLossEp /= settings["nIterEp"]
            selLossEp /= settings["nIterEp"]

            # 输出日志
            if use_selective:
                loss_str = (
                    f"Epoch {iEpoch} baseLoss {baseLossEp:.3f} "
                    f"selLoss {selLossEp:.3f} time {time.time() - t0:.2f}"
                )
                pbar.set_postfix(baseLoss=baseLossEp, selLoss=selLossEp)
            else:
                loss_str = (
                    f"Epoch {iEpoch} Loss {baseLossEp:.3f} "
                    f"time {time.time() - t0:.2f}"
                )
                pbar.set_postfix(loss=baseLossEp)

            log.debug(loss_str)
            sleep(0.1)

            # 保存模型
            if saveFolder is not None:
                rf.write(loss_str + "\n")
                if iEpoch % saveEpoch == 0:
                    modelFile = os.path.join(saveFolder, "model_Ep" + str(iEpoch) + ".pt")
                    torch.save(_model_.model, modelFile)

    if saveFolder is not None:
        rf.close()

    return model