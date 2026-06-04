# hydroDL/model/selective_learning_loss.py
# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn


class SelectiveLearningLoss(nn.Module):
    

    def __init__(
        self,
        y_train_np=None,         # 可传 yTrain 用于计算全局 peak 阈值（强烈建议）
        peak_q=0.95,             # 洪峰阈值分位数
        alpha_peak=2.0,          # 洪峰加权强度：w_peak=1+alpha_peak*p
        w_peak_min=1.0,          # 洪峰权重保底（防止被筛掉/降权到0）

        ru=0.10,                 # uncertainty drop ratio (top ru lead-times)
        ra=0.10,                 # anomaly drop ratio (bottom ra S)
        hard_mask=False,         # True=硬筛（mask=0/1），False=软权重（更稳）

        ema_beta=0.98,           # EMA 平滑系数（越大越平滑）
        tau_u=0.10,              # 不确定权重的 sigmoid 温度（soft mode）
        tau_a=0.10,              # 异常权重的 sigmoid 温度（soft mode）
        tau_p=0.10,              # 洪峰 p 的 sigmoid 温度

        keep_min=0.30,           # 最少保留比例，避免mask太狠导致梯度不稳定
        eps=1e-8,
        device=None,
    ):
        super().__init__()
        self.peak_q = float(peak_q)
        self.alpha_peak = float(alpha_peak)
        self.w_peak_min = float(w_peak_min)

        self.ru = float(ru)
        self.ra = float(ra)
        self.hard_mask = bool(hard_mask)

        self.ema_beta = float(ema_beta)
        self.tau_u = float(tau_u)
        self.tau_a = float(tau_a)
        self.tau_p = float(tau_p)

        self.keep_min = float(keep_min)
        self.eps = float(eps)

        # peak threshold（在归一化空间）
        peak_th = 0.0
        if y_train_np is not None:
            y_np = y_train_np
            if y_np.ndim == 3:
                y_np = y_np[:, :, 0]
            y_flat = y_np[np.isfinite(y_np)]
            if y_flat.size > 0:
                peak_th = float(np.quantile(y_flat, self.peak_q))
        self.register_buffer("peak_th", torch.tensor(peak_th, dtype=torch.float32))

        # lead-time EMA variance：长度 T 在第一次 forward 时初始化
        self.register_buffer("ema_var", torch.tensor([], dtype=torch.float32))
        self._ema_inited = False

        if device is not None:
            self.to(device)

    def _init_ema(self, T, device):
        self.ema_var = torch.zeros((T,), dtype=torch.float32, device=device)
        self._ema_inited = True

    @staticmethod
    def _safe_quantile(x, q, default):
        # x: 1D tensor
        if x.numel() == 0:
            return default
        return torch.quantile(x, q)

    def forward(self, y_pred, y_true):
        # ---- align length (bufftime makes y_pred shorter) ----
        if y_true.shape[0] != y_pred.shape[0]:
            y_true = y_true[: y_pred.shape[0], ...]

        # ---- mask NaNs ----
        valid_mask = torch.isfinite(y_true) & torch.isfinite(y_pred)
        valid = valid_mask.float()

        y_true_m = torch.where(valid_mask, y_true, torch.zeros_like(y_true))
        y_pred_m = torch.where(valid_mask, y_pred, torch.zeros_like(y_pred))

        T = y_pred_m.shape[0]
        device = y_pred_m.device
        if (not self._ema_inited) or (self.ema_var.numel() != T):
            self._init_ema(T, device)

        # squared error
        se = (y_pred_m - y_true_m) ** 2  # [T,B,1]

        # ======================================================
        # 1) Peak protection weight (important for NSE/KGE)
        # ======================================================
        peak_th = self.peak_th.to(device).view(1, 1, 1)
        p = torch.sigmoid((y_true_m - peak_th) / (self.tau_p + self.eps))  # [T,B,1]
        w_peak = 1.0 + self.alpha_peak * p

        # ======================================================
        # 2) Uncertainty gating (lead-time EMA variance)
        #    var_t = Var_B( residual_t ), then EMA update
        # ======================================================
        resid = (y_pred_m - y_true_m).detach()  # detach for statistics
        # var over batch dimension B (only valid)
        # compute per t: var of resid[t, :, 0] with valid
        var_t = torch.zeros((T,), device=device)
        for t in range(T):
            r = resid[t, :, 0]
            m = valid_mask[t, :, 0]
            rv = r[m]
            if rv.numel() >= 2:
                var_t[t] = torch.var(rv, unbiased=False)
            else:
                var_t[t] = 0.0

        # EMA update
        self.ema_var = self.ema_beta * self.ema_var + (1.0 - self.ema_beta) * var_t

        # uncertainty score per lead time
        u_score = self.ema_var  # [T]

        # choose threshold to drop top ru (uncertain) lead-times
        u_valid = u_score[torch.isfinite(u_score)]
        th_u = self._safe_quantile(u_valid, 1.0 - self.ru, default=torch.tensor(0.0, device=device))

        # build uncertainty weight/mask for each element by lead-time
        u_score_bt = u_score.view(T, 1, 1).expand_as(y_true_m)  # [T,B,1]
        if self.hard_mask:
            m_u = (u_score_bt <= th_u).float()
        else:
            # soft: high uncertainty -> smaller weight
            m_u = torch.sigmoid((th_u - u_score_bt) / (self.tau_u + self.eps))

        # ======================================================
        # 3) Anomaly gating (paper-inspired lower-bound gap)
        #    baseline g: persistence y_base[t]=y_true[t-1]
        #    S = |e_f| - |e_g| , mask bottom ra (small S)
        # ======================================================
        y_base = torch.cat([y_true_m[0:1], y_true_m[:-1]], dim=0)  # [T,B,1]
        eps_f = torch.abs(y_true_m - y_pred_m)
        eps_g = torch.abs(y_true_m - y_base)
        S = (eps_f - eps_g).detach()

        S_valid = S[valid_mask]
        th_a = self._safe_quantile(S_valid, self.ra, default=torch.tensor(0.0, device=device))

        if self.hard_mask:
            m_a = (S >= th_a).float()
        else:
            # soft: smaller S => smaller weight
            m_a = torch.sigmoid((S - th_a) / (self.tau_a + self.eps))

        # ======================================================
        # 4) Combine selective masks + peak floor
        # ======================================================
        m = m_u * m_a

        # enforce keep_min: if too few kept, relax (avoid training collapse)
        kept = (m * valid).sum()
        total = valid.sum() + self.eps
        keep_ratio = kept / total
        if keep_ratio < self.keep_min:
            # relax by mixing with 1
            relax = (self.keep_min / (keep_ratio + self.eps)).clamp(min=1.0, max=10.0)
            m = torch.clamp(m * relax, 0.0, 1.0)

        # peak is always kept: apply floor weight
        # ensure peaks not suppressed
        m = torch.maximum(m, self.w_peak_min * p)

        # final weight
        w = m * w_peak

        # ======================================================
        # 5) Weighted RMSE (like your train.py style)
        # ======================================================
        w_eff = w * valid
        w_sum = w_eff.sum()
        if w_sum <= 0:
            # fallback
            mse = (se * valid).sum() / (valid.sum() + self.eps)
        else:
            mse = (se * w_eff).sum() / (w_sum + self.eps)

        rmse = torch.sqrt(mse + self.eps)
        return rmse