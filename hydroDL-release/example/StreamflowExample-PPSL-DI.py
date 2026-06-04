# -*- coding: utf-8 -*-
import sys
import glob
sys.path.append('../')
from hydroDL.model.selective_learning_loss import SelectiveLearningLoss
from hydroDL import master, utils
from hydroDL.master import default
from hydroDL.master.master import loadModel, wrapMaster, writeMasterFile
from hydroDL.master.master import readMasterFile
from hydroDL.post import stat, plot
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10


plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
from matplotlib.dates import DateFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from hydroDL.data import camels
from hydroDL.model.test import testModel
from hydroDL.model.train import trainModel
from hydroDL.model.rnn import CudnnLstmModel, CpuLstmModel
from hydroDL.model.crit import RmseLoss, NSELossBatch

import numpy as np
import pandas as pd
import os
import torch
import random
import datetime as dt
import json
import cartopy.crs as ccrs
import matplotlib.colors as mcolors

def calStat4(x):
    a = np.array(x).reshape(-1)
    b = a[np.isfinite(a)]
    if b.size == 0:
        return [0.0, 0.0, 0.0, 1.0]
    p10 = float(np.percentile(b, 10))
    p90 = float(np.percentile(b, 90))
    mean = float(np.mean(b))
    std = float(np.std(b))
    if std < 1e-6:
        std = 1.0
    return [p10, p90, mean, std]


def norm_by_stat(x, stat4):
    return (x - stat4[2]) / stat4[3]


def make_dq_pos_features(dadata):
    dq1 = np.diff(dadata, axis=1, prepend=dadata[:, 0:1, :])
    dq1_pos = np.maximum(dq1, 0.0)

    dq3 = np.zeros_like(dadata, dtype=np.float32)
    dq3[:, 3:, :] = (dadata[:, 3:, :] - dadata[:, :-3, :]) / 3.0
    dq3_pos = np.maximum(dq3, 0.0)
    return dq1_pos.astype(np.float32), dq3_pos.astype(np.float32)


def make_dq_neg_lowflow_features(dadata, low_th_global):
    dq1 = np.diff(dadata, axis=1, prepend=dadata[:, 0:1, :])
    dq1_neg = np.maximum(-dq1, 0.0)

    dq3 = np.zeros_like(dadata, dtype=np.float32)
    dq3[:, 3:, :] = (dadata[:, 3:, :] - dadata[:, :-3, :]) / 3.0
    dq3_neg = np.maximum(-dq3, 0.0)

    low_mask = (dadata <= low_th_global).astype(np.float32)
    dq1_neg_low = dq1_neg * low_mask
    dq3_neg_low = dq3_neg * low_mask
    return dq1_neg_low.astype(np.float32), dq3_neg_low.astype(np.float32)
 
 
def fdc_from_bt(q_bt, p_exc=None, eps=1e-6):
    
    if p_exc is None:
        p_exc = np.linspace(0.1, 99.9, 200)

    q = np.asarray(q_bt, dtype=float)
    q[~np.isfinite(q)] = np.nan
    q[q < 0] = np.nan

    # per-basin FDC: for exceedance p_exc, use percentile (100 - p_exc)
    # np.nanpercentile returns shape [nP, nB] -> transpose to [nB, nP]
    q_fdc_basin = np.nanpercentile(q, 100.0 - p_exc, axis=1).T  # [nB, nP]

    fdc_med = np.nanmedian(q_fdc_basin, axis=0)
    fdc_p25 = np.nanpercentile(q_fdc_basin, 25, axis=0)
    fdc_p75 = np.nanpercentile(q_fdc_basin, 75, axis=0)
    return p_exc, fdc_med, fdc_p25, fdc_p75
       
def plot_fdc_compare(ax, series_dict, title="", logy=True, shade=True):
    
    for name, q_bt in series_dict.items():
        p_exc, med, p25, p75 = fdc_from_bt(q_bt)
        if logy:
            ax.semilogy(p_exc, med, label=name, lw=2)
        else:
            ax.plot(p_exc, med, label=name, lw=2)

    if shade:
       
        ax.axvspan(0, 2, color="r", alpha=0.06, lw=0)
        
        ax.axvspan(70, 100, color="b", alpha=0.06, lw=0)

    ax.set_xlim(0, 100)
    ax.set_xlabel("Exceedance probability (%)")
    ax.set_ylabel("Flow (mm/day)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

def identify_flood_events(obs_flow, sim_flow, threshold_percentile=98, min_peak_distance=30):
    from scipy.signal import find_peaks
    import numpy as np
    threshold = np.percentile(obs_flow, threshold_percentile)
    above_threshold = obs_flow > threshold
    if not np.any(above_threshold):
        return []

    from scipy.ndimage import label
    labeled, num_events = label(above_threshold)

    events = []
    for event_id in range(1, num_events + 1):
        event_indices = np.where(labeled == event_id)[0]

        obs_event = obs_flow[event_indices]
        sim_event = sim_flow[event_indices]

        obs_peak_idx_local = np.argmax(obs_event)
        obs_peak_idx_global = event_indices[obs_peak_idx_local]
        obs_peak_value = obs_event[obs_peak_idx_local]

        sim_peak_idx_local = np.argmax(sim_event)
        sim_peak_idx_global = event_indices[sim_peak_idx_local]
        sim_peak_value = sim_event[sim_peak_idx_local]

        events.append({
            'obs_peak_idx': obs_peak_idx_global,
            'sim_peak_idx': sim_peak_idx_global,
            'obs_peak_value': obs_peak_value,
            'sim_peak_value': sim_peak_value,
            'magnitude_error': sim_peak_value - obs_peak_value,
            'relative_error': (sim_peak_value - obs_peak_value) / obs_peak_value * 100,
            'timing_error': (sim_peak_idx_global - obs_peak_idx_global)
        })
    return events
def select_topk_peaks_minsep(obs_flow, k=10, min_sep=7):
    
    obs_flow = np.asarray(obs_flow)
    idx_sorted = np.argsort(-obs_flow) 
    peaks = []
    for idx in idx_sorted:
        if not np.isfinite(obs_flow[idx]):
            continue
        ok = True
        for p in peaks:
            if abs(idx - p) < min_sep:
                ok = False
                break
        if ok:
            peaks.append(int(idx))
        if len(peaks) >= k:
            break
    peaks.sort()
    return peaks


def calc_pfe_tpe_paper(obs_flow, sim_flow, k=10, min_sep=7, half_win_steps=3, eps=1e-6):
    
    obs_flow = np.asarray(obs_flow).astype(float)
    sim_flow = np.asarray(sim_flow).astype(float)

    peak_idx_list = select_topk_peaks_minsep(obs_flow, k=k, min_sep=min_sep)

    pfe_list = []
    tpe_list = []

    n = len(obs_flow)
    for pk in peak_idx_list:
        s = pk - half_win_steps
        e = pk + half_win_steps + 1
        if s < 0 or e > n:
            continue

        obs_w = obs_flow[s:e]
        sim_w = sim_flow[s:e]
        if not (np.any(np.isfinite(obs_w)) and np.any(np.isfinite(sim_w))):
            continue

        obs_peak = np.nanmax(obs_w)
        sim_peak = np.nanmax(sim_w)

        # PFE (ratio)
        pfe = abs(sim_peak - obs_peak) / (abs(obs_peak) + eps)

       
        t_obs = int(np.nanargmax(obs_w))
        t_sim = int(np.nanargmax(sim_w))
        tpe_days = abs(t_sim - t_obs)

        pfe_list.append(pfe)
        tpe_list.append(tpe_days)

    return pfe_list, tpe_list
def build_valid_peak_list(obs_flow, k=10, min_sep=7, half_win_steps=3):
    
    obs_flow = np.asarray(obs_flow, dtype=float)
    n = len(obs_flow)
    peaks = select_topk_peaks_minsep(obs_flow, k=k, min_sep=min_sep)
    peaks = [pk for pk in peaks if (pk - half_win_steps >= 0) and (pk + half_win_steps < n)]
    return peaks


def calc_pfe_tpe_from_peaks(obs_flow, sim_flow, peak_list, half_win_steps=3, eps=1e-6):
    
    obs_flow = np.asarray(obs_flow, dtype=float)
    sim_flow = np.asarray(sim_flow, dtype=float)

    pfe_list, tpe_list = [], []
    for pk in peak_list:
        s = pk - half_win_steps
        e = pk + half_win_steps + 1
        obs_w = obs_flow[s:e]
        sim_w = sim_flow[s:e]
        if not (np.any(np.isfinite(obs_w)) and np.any(np.isfinite(sim_w))):
            continue

        obs_peak = np.nanmax(obs_w)
        sim_peak = np.nanmax(sim_w)
        pfe = abs(sim_peak - obs_peak) / (abs(obs_peak) + eps)

        t_obs = int(np.nanargmax(obs_w))
        t_sim = int(np.nanargmax(sim_w))
        tpe_days = abs(t_sim - t_obs)

        pfe_list.append(pfe)
        tpe_list.append(tpe_days)

    return pfe_list, tpe_list
    
    
def plot_fdc_on_ax(ax, series_dict, logy=False, eps=1e-6):
    
    
    for name, q in series_dict.items():
        x = np.asarray(q, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        x = np.sort(x)[::-1]  # descending
        p = (np.arange(1, x.size + 1) / (x.size + 1)) * 100.0  # exceedance prob (%)
        if logy:
            ax.semilogy(p, np.maximum(x, eps), lw=1.6, label=name)
        else:
            ax.plot(p, x, lw=1.6, label=name)
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.3)
    
    
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)

import numpy as np
import matplotlib.pyplot as plt
import os

def _ecdf(arr):
    
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None, None
    x = np.sort(x)
    y = np.arange(1, x.size + 1) / x.size
    return x, y

def plot_metrics_cdf_2x2(statDictLst, labelname, out_png,
                         xlim_dict=None, title_prefix="CDF"):
    

    metrics = ["NSE", "KGE", "FLV", "FHV"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axs = axs.ravel()

    for i, m in enumerate(metrics):
        ax = axs[i]
        for name, sd in zip(labelname, statDictLst):
            if m not in sd:
                continue
            x, y = _ecdf(sd[m])
            if x is None:
                continue
            ax.plot(x, y, lw=2, label=name)

        ax.set_title(f"({chr(97+i)}) {title_prefix}: {m}")
        ax.set_xlabel(m if m not in ["FLV", "FHV"] else f"{m} (%)")
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3)
        if xlim_dict is not None and m in xlim_dict:
            ax.set_xlim(xlim_dict[m])
        if i == 0:
            ax.legend()

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("Saved:", out_png)




interfaceOpt = 1
flow_regime = 0  # 0: low flow expert; 1: high flow expert

# Options for training and testing
Action = [2]  # 2:PPSL 3:TEST   
gpuid = 0
torch.cuda.set_device(gpuid)
device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")

EPOCH = 300
BATCH_SIZE = 100
RHO = 365
HIDDENSIZE = 256
saveEPOCH = 1
Ttrain = [19801001, 19951001]
forType = 'daymet'
trainBuff = 365
loadTrain = True
subset_train = 'All'

seedid = 888
random.seed(seedid)
torch.manual_seed(seedid)
np.random.seed(seedid)
torch.cuda.manual_seed(seedid)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

rootDatabase = os.path.join(os.sep, "/home/hydroDL-release/scratch", "Camels")
GAUGE_META_FILE = os.path.join(rootDatabase, "camels_attributes_v2.0", "camels_name.txt")
camels.initcamels(flow_regime=flow_regime, rootDB=rootDatabase, forType=forType)

rootOut = os.path.join(
    os.sep, "/home//hydroDL-releaseNEW/hydroDLnew/hydroDL-release/example/data/",
    "kas7897", "lstm_tuning", "hydroDL", "output", "rnnStreamflow"
)

if forType == 'daymet':
    varF = ['dayl', 'prcp', 'srad', 'tmean', 'vp']
else:
    varF = ['dayl', 'prcp', 'srad', 'tmax', 'vp']

attrLst = [
    'p_mean','pet_mean','p_seasonality','frac_snow','aridity','high_prec_freq','high_prec_dur',
    'low_prec_freq','low_prec_dur','elev_mean','slope_mean','area_gages2','frac_forest','lai_max',
    'lai_diff','gvf_max','gvf_diff','dom_land_cover_frac','dom_land_cover','root_depth_50',
    'soil_depth_pelletier','soil_depth_statsgo','soil_porosity','soil_conductivity',
    'max_water_content','sand_frac','silt_frac','clay_frac','geol_1st_class','glim_1st_class_frac',
    'geol_2nd_class','glim_2nd_class_frac','carbonate_rocks_frac','geol_porostiy','geol_permeability'
]

optData = default.optDataCamels
optData = default.update(
    optData, varT=varF, varC=attrLst, tRange=Ttrain, forType=forType, subset=subset_train
)


if (interfaceOpt == 1) and (loadTrain is True):
    df = camels.DataframeCamels(subset=optData["subset"], tRange=optData["tRange"], forType=forType)
    x = df.getDataTs(varLst=optData["varT"], doNorm=False, rmNan=False, flow_regime=flow_regime)
    y = df.getDataObs(doNorm=False, rmNan=False, basinnorm=False, flow_regime=flow_regime)
    y_temp = camels.basinNorm(y, optData["subset"], toNorm=True)
    c = df.getDataConst(varLst=optData["varC"], doNorm=False, rmNan=False, flow_regime=flow_regime)

    series_data = np.concatenate([x, y_temp], axis=2)
    seriesvarLst = varF + ["runoff"]

    statDict = camels.getStatDic(
        flow_regime=flow_regime,
        attrLst=attrLst,
        attrdata=c,
        seriesLst=seriesvarLst,
        seriesdata=series_data,
    )

    attr_norm = camels.transNormbyDic(c, attrLst, statDict, toNorm=True, flow_regime=flow_regime)
    attr_norm[np.isnan(attr_norm)] = 0.0
    series_norm = camels.transNormbyDic(
        series_data, seriesvarLst, statDict, toNorm=True, flow_regime=flow_regime
    )

    xTrain = series_norm[:, :, :-1]
    xTrain[np.isnan(xTrain)] = 0.0
    yTrain = np.expand_dims(series_norm[:, :, -1], 2)
    attrs = attr_norm

    y_flat = yTrain.reshape(-1)
    y_flat = y_flat[np.isfinite(y_flat)]
    if y_flat.size > 0:
        q_low = 0.3
        global_low_th = float(np.quantile(y_flat, q_low))
    else:
        global_low_th = 0.0
    statDict["global_low_th_q30"] = global_low_th
    print("[LowFlow] global_low_th_q30 (on yTrain norm) =", global_low_th)


if torch.cuda.is_available():
    optModel = default.optLstm
else:
    optModel = default.update(default.optLstm, name="hydroDL.model.rnn.CpuLstmModel")
optModel = default.update(default.optLstm, hiddenSize=HIDDENSIZE)

if flow_regime == 0:
    optLoss = default.optLossRMSE
elif flow_regime == 1:
    optLoss = default.optLossNSEBatch

optTrain = default.update(
    default.optTrainCamels,
    miniBatch=[BATCH_SIZE, RHO],
    nEpoch=EPOCH,
    saveEpoch=saveEPOCH,
    seed=seedid,
    trainBuff=trainBuff
)

exp_name = f"CAMELSDemo{seedid}"
exp_disp = "TestRun"
save_path = os.path.join(
    exp_name,
    exp_disp,
    "epochs{}_batch{}_rho{}_hiddensize{}_Tstart{}_Tend{}_trainBuff{}_flowregime{}".format(
        optTrain["nEpoch"],
        optTrain["miniBatch"][0],
        optTrain["miniBatch"][1],
        optModel["hiddenSize"],
        optData["tRange"][0],
        optData["tRange"][1],
        optTrain['trainBuff'],
        flow_regime,
    ),
)

# ===========================================================
# 4. 基础 LSTM 训练：不改（略）
# ===========================================================
if 0 in Action:
    out = os.path.join(rootOut, save_path, "All")
    masterDict = wrapMaster(out, optData, optModel, optLoss, optTrain)
    if interfaceOpt == 1:
        nx = xTrain.shape[-1] + attrs.shape[-1]
        ny = yTrain.shape[-1]
        if torch.cuda.is_available():
            model = CudnnLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
        else:
            model = CpuLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
        optModel = default.update(optModel, nx=nx, ny=ny)
        if flow_regime == 0:
            lossFun = SelectiveLearningLoss(
                y_train_np=yTrain,     ）
                peak_q=0.95,           
                alpha_peak=2.5,        
                w_peak_min=1.1,        
        
                ru=0.02,               
                ra=0.02,              
                hard_mask=False,
        
                ema_beta=0.95,
                keep_min=0.60,         
                device=device if torch.cuda.is_available() else None,
            )
        elif flow_regime == 1:
            lossFun = NSELossBatch(np.nanstd(yTrain, axis=1), device=device)
                
        
        #if flow_regime == 0:
            #lossFun = RmseLoss()
        #elif flow_regime == 1:
            #lossFun = NSELossBatch(np.nanstd(yTrain, axis=1), device=device)

        masterDict = wrapMaster(out, optData, optModel, optLoss, optTrain)
        writeMasterFile(masterDict)
        statFile = os.path.join(out, "statDict.json")
        with open(statFile, "w") as fp:
            json.dump(statDict, fp, indent=4)

        model = trainModel(
            model, xTrain, yTrain, attrs, lossFun,
            nEpoch=EPOCH, miniBatch=[BATCH_SIZE, RHO],
            saveEpoch=saveEPOCH, saveFolder=out,
            bufftime=trainBuff
        )
    elif interfaceOpt == 0:
        master.train(masterDict)

# Train DI model
if 1 in Action:
    nDayLst = [2]
    for nDay in nDayLst:
        # nDay: previous Nth day observation to integrate
        # update parameter "daObs" for data dictionary variable
        optData = default.update(default.optDataCamels, daObs=nDay)
        # define output folder for DI models
        out = os.path.join(rootOut, save_path, "All-DI2" + str(nDay))
        masterDict = wrapMaster(out, optData, optModel, optLoss, optTrain)#将输出数据out和四个可选参数（数据、模型、损失函数、训练器）封装成一个主字典masterDict
        if interfaceOpt == 1:
            # optData['daObs'] != 0, load previous observation data to integrate
            sd = utils.time.t2dt(optData["tRange"][0]) - dt.timedelta(days=nDay)#将optData中的时间范围起始和结束时间转换为datetime对象，并都减去nDay天数
            ed = utils.time.t2dt(optData["tRange"][1]) - dt.timedelta(days=nDay)#使用调整后的时间范围和指定子集创建camels数据框架实例
            dfdi = camels.DataframeCamels(subset=optData["subset"], tRange=[sd, ed])#指定要加载的数据子集，sd和ed分别表示开始和结束时间，将符合条件的CAMELS数据加载到pandas DataFrame中以便后续分析使用
            datatemp = dfdi.getDataObs(#获取观测数据
                doNorm=False, rmNan=False, basinnorm=True, flow_regime=flow_regime
            )  # 'basinnorm=True': output = discharge/(area*mean_precip)
            # normalize data
            dadata = camels.transNormbyDic(datatemp, "runoff", statDict, toNorm=True, flow_regime=flow_regime)
            dadata[np.where(np.isnan(dadata))] = 0.0#对datatemp数据进行标准化转换

            xIn = np.concatenate([xTrain, dadata], axis=2)#将训练数据xTrain和dadata在第三个维度(axis=2)上进行拼接
            nx = xIn.shape[-1] + attrs.shape[-1]  # update nx, nx = nx + nc重新计算特征维度nx，将其更新为拼接后数据的特征数加上属性数据的特征数
            ny = yTrain.shape[-1]#获取目标变量yTrain的特征维度数ny
            # load model for training
            if torch.cuda.is_available():
                model = CudnnLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
            else:
                model = CpuLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
            optModel = default.update(optModel, nx=nx, ny=ny)
            lossFun = RmseLoss()
            # update and write dictionary variable to out folder for logging and future testing
            masterDict = wrapMaster(out, optData, optModel, optLoss, optTrain)
            writeMasterFile(masterDict)
            # log statistics
            statFile = os.path.join(out, "statDict.json")
            with open(statFile, "w") as fp:
                json.dump(statDict, fp, indent=4)
            # train model
            model = trainModel(
                model,
                xIn,
                yTrain,
                attrs,
                lossFun,
                nEpoch=EPOCH,
                miniBatch=[BATCH_SIZE, RHO],
                saveEpoch=saveEPOCH,
                saveFolder=out,
            )
        elif interfaceOpt == 0:
            master.train(masterDict)






if 2 in Action:
    nDayLst = [1]
    for nDay in nDayLst:
        optData_DI = default.update(default.optDataCamels, daObs=nDay)
        out = os.path.join(rootOut, save_path, "All-DI" + str(nDay))
        masterDict = wrapMaster(out, optData_DI, optModel, optLoss, optTrain)
        if interfaceOpt == 1:
            sd = utils.time.t2dt(optData_DI["tRange"][0]) - dt.timedelta(days=nDay)
            ed = utils.time.t2dt(optData_DI["tRange"][1]) - dt.timedelta(days=nDay)
            dfdi = camels.DataframeCamels(subset=optData_DI["subset"], tRange=[sd, ed])
            datatemp = dfdi.getDataObs(
                doNorm=False, rmNan=False, basinnorm=True, flow_regime=flow_regime
            )
            dadata = camels.transNormbyDic(datatemp, "runoff", statDict, toNorm=True, flow_regime=flow_regime)
            dadata[np.where(np.isnan(dadata))] = 0.0

            dq1_pos, dq3_pos = make_dq_pos_features(dadata)
            low_th_global = statDict["global_low_th_q30"]
            dq1_neg_low, dq3_neg_low = make_dq_neg_lowflow_features(dadata, low_th_global)

            statDict["dq1_pos"] = calStat4(dq1_pos)
            statDict["dq3_pos"] = calStat4(dq3_pos)
            statDict["dq1_neg_low"] = calStat4(dq1_neg_low)
            statDict["dq3_neg_low"] = calStat4(dq3_neg_low)

            dq1_pos_n = norm_by_stat(dq1_pos, statDict["dq1_pos"])
            dq3_pos_n = norm_by_stat(dq3_pos, statDict["dq3_pos"])
            dq1_neg_low_n = norm_by_stat(dq1_neg_low, statDict["dq1_neg_low"])
            dq3_neg_low_n = norm_by_stat(dq3_neg_low, statDict["dq3_neg_low"])
            for arr in [dq1_pos_n, dq3_pos_n, dq1_neg_low_n, dq3_neg_low_n]:
                arr[np.isnan(arr)] = 0.0

            xIn = np.concatenate(
                [xTrain, dadata, dq1_pos_n, dq3_pos_n, dq1_neg_low_n, dq3_neg_low_n],
                axis=2
            )
            nx = xIn.shape[-1] + attrs.shape[-1]
            ny = yTrain.shape[-1]

            if torch.cuda.is_available():
                model = CudnnLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
            else:
                model = CpuLstmModel(nx=nx, ny=ny, hiddenSize=HIDDENSIZE)
            optModel = default.update(optModel, nx=nx, ny=ny)
            #lossFun = RmseLoss()
            lossFun = SelectiveLearningLoss(
            y_train_np=yTrain,     
            peak_q=0.80,
            alpha_peak=1.5,
            w_peak_min=1.5,
        
            ru=0.1,               
            ra=0.1,               
            hard_mask=False,       
        
            ema_beta=0.95,
            keep_min=0.50,
            device=device if torch.cuda.is_available() else None,
        )

            masterDict = wrapMaster(out, optData_DI, optModel, optLoss, optTrain)
            writeMasterFile(masterDict)

            statFile = os.path.join(out, "statDict.json")
            with open(statFile, "w") as fp:
                json.dump(statDict, fp, indent=4)

            selective_cfg = dict(
                enable=True,
                q_low=0.30,
                q_high=0.80,
                extreme_weight=1.2,
                mode="high",#both
            )

            model = trainModel(
                model, xIn, yTrain, attrs, lossFun,
                nEpoch=EPOCH, miniBatch=[BATCH_SIZE, RHO],
                saveEpoch=saveEPOCH, saveFolder=out,
                bufftime=trainBuff,
                selective_cfg=selective_cfg,
            )
        elif interfaceOpt == 0:
            master.train(masterDict)


def infer_flow_regime_from_out(out_path, default_fr=0):
    
    if "flowregime1" in out_path:
        return 1
    if "flowregime0" in out_path:
        return 0
    return default_fr


def load_forcing_norm(subset, tRange, forType, varT, statDict_model, fr):
    df = camels.DataframeCamels(subset=subset, tRange=tRange, forType=forType)
    x = df.getDataTs(varLst=varT, doNorm=False, rmNan=False, flow_regime=fr)
    xN = camels.transNormbyDic(x, varT, statDict_model, toNorm=True, flow_regime=fr)
    xN[np.isnan(xN)] = 0.0
    return xN


def load_attr_norm(subset, tRange_any, forType, varC, statDict_model, fr):
    df = camels.DataframeCamels(subset=subset, tRange=tRange_any, forType=forType)
    c = df.getDataConst(varLst=varC, doNorm=False, rmNan=False, flow_regime=fr)
    cN = camels.transNormbyDic(c, varC, statDict_model, toNorm=True, flow_regime=fr)
    cN[np.isnan(cN)] = 0.0
    return cN


def load_dadata_norm(subset, tRange, nDay, statDict_model, fr):
    
    sd = utils.time.t2dt(tRange[0]) - dt.timedelta(days=nDay)
    ed = utils.time.t2dt(tRange[1]) - dt.timedelta(days=nDay)
    dfdi = camels.DataframeCamels(subset=subset, tRange=[sd, ed])
    datatemp = dfdi.getDataObs(doNorm=False, rmNan=False, basinnorm=True, flow_regime=fr)
    dadata = camels.transNormbyDic(datatemp, "runoff", statDict_model, toNorm=True, flow_regime=fr)
    dadata[np.where(np.isnan(dadata))] = 0.0
    return dadata


def compute_dq_pack(dadata, statDict_model):
   
    need_keys = ["dq1_pos", "dq3_pos", "dq1_neg_low", "dq3_neg_low", "global_low_th_q30"]
    if not all(k in statDict_model for k in need_keys):
        return []

    dq1_pos, dq3_pos = make_dq_pos_features(dadata)
    low_th = float(statDict_model["global_low_th_q30"])
    dq1_neg_low, dq3_neg_low = make_dq_neg_lowflow_features(dadata, low_th)

    dq1_pos_n = norm_by_stat(dq1_pos, statDict_model["dq1_pos"])
    dq3_pos_n = norm_by_stat(dq3_pos, statDict_model["dq3_pos"])
    dq1_neg_low_n = norm_by_stat(dq1_neg_low, statDict_model["dq1_neg_low"])
    dq3_neg_low_n = norm_by_stat(dq3_neg_low, statDict_model["dq3_neg_low"])

    for arr in [dq1_pos_n, dq3_pos_n, dq1_neg_low_n, dq3_neg_low_n]:
        arr[np.isnan(arr)] = 0.0

    return [dq1_pos_n.astype(np.float32),
            dq3_pos_n.astype(np.float32),
            dq1_neg_low_n.astype(np.float32),
            dq3_neg_low_n.astype(np.float32)]


if 3 in Action:
    
    testTrainBuff = True
    loadtrainBuff = 0
    TestEPOCH = 300
    testBatch = 15

    subset = "All"
    tRange_test = [19951001, 20101001]

    
    out_lstm = os.path.join(rootOut, save_path, "lstm")
    out_di_orig = os.path.join(rootOut, save_path, "DI(orig)")
    out_di_new = os.path.join(rootOut, save_path, "DI(improved)")
    
   

    outLst = [out_lstm, out_di_orig, out_di_new]
    labelname = ["LSTM", "DI(orig)", "DI(improved)"]

    for p in outLst:
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Model folder not found: {p}")

   
    def infer_flow_regime_from_out(out_path, default_fr=0):
        if "flowregime1" in out_path:
            return 1
        if "flowregime0" in out_path:
            return 0
        return default_fr

    def load_forcing_norm(subset, tRange, forType_m, varT_m, statDict_m, fr_m):
        df = camels.DataframeCamels(subset=subset, tRange=tRange, forType=forType_m)
        x = df.getDataTs(varLst=varT_m, doNorm=False, rmNan=False, flow_regime=fr_m)
        xN = camels.transNormbyDic(x, varT_m, statDict_m, toNorm=True, flow_regime=fr_m)
        xN[np.isnan(xN)] = 0.0
        return xN

    def load_attr_norm(subset, tRange_any, forType_m, varC_m, statDict_m, fr_m):
        df = camels.DataframeCamels(subset=subset, tRange=tRange_any, forType=forType_m)
        c = df.getDataConst(varLst=varC_m, doNorm=False, rmNan=False, flow_regime=fr_m)
        cN = camels.transNormbyDic(c, varC_m, statDict_m, toNorm=True, flow_regime=fr_m)
        cN[np.isnan(cN)] = 0.0
        return cN

    def load_dadata_norm(subset, tRange, nDay, statDict_m, fr_m):
        sd = utils.time.t2dt(tRange[0]) - dt.timedelta(days=nDay)
        ed = utils.time.t2dt(tRange[1]) - dt.timedelta(days=nDay)
        dfdi = camels.DataframeCamels(subset=subset, tRange=[sd, ed])
        datatemp = dfdi.getDataObs(doNorm=False, rmNan=False, basinnorm=True, flow_regime=fr_m)
        dadata = camels.transNormbyDic(datatemp, "runoff", statDict_m, toNorm=True, flow_regime=fr_m)
        dadata[np.where(np.isnan(dadata))] = 0.0
        return dadata

    def compute_dq_pack(dadata, statDict_m):
        need_keys = ["dq1_pos", "dq3_pos", "dq1_neg_low", "dq3_neg_low", "global_low_th_q30"]
        if not all(k in statDict_m for k in need_keys):
            return []

        dq1_pos, dq3_pos = make_dq_pos_features(dadata)
        low_th = float(statDict_m["global_low_th_q30"])
        dq1_neg_low, dq3_neg_low = make_dq_neg_lowflow_features(dadata, low_th)

        dq1_pos_n = norm_by_stat(dq1_pos, statDict_m["dq1_pos"])
        dq3_pos_n = norm_by_stat(dq3_pos, statDict_m["dq3_pos"])
        dq1_neg_low_n = norm_by_stat(dq1_neg_low, statDict_m["dq1_neg_low"])
        dq3_neg_low_n = norm_by_stat(dq3_neg_low, statDict_m["dq3_neg_low"])

        for arr in [dq1_pos_n, dq3_pos_n, dq1_neg_low_n, dq3_neg_low_n]:
            arr[np.isnan(arr)] = 0.0

        return [
            dq1_pos_n.astype(np.float32),
            dq3_pos_n.astype(np.float32),
            dq1_neg_low_n.astype(np.float32),
            dq3_neg_low_n.astype(np.float32),
        ]

  
    predLst = []
    obs_keep = None  # mm/day

    for out in outLst:
        print("\n==== Testing:", out, "====")

        fr_m = infer_flow_regime_from_out(out, default_fr=flow_regime)

        mDict = readMasterFile(out)
        optData_m = mDict["data"]
        optModel_m = mDict["model"]

        expected_nx = int(optModel_m.get("nx", -1))
        tRange_train = optData_m["tRange"]
        forType_m = optData_m["forType"]
        varT_m = optData_m["varT"]
        varC_m = optData_m["varC"]
        daObs_m = int(optData_m.get("daObs", 0))

        statFile = os.path.join(out, "statDict.json")
        with open(statFile, "r") as fp:
            statDict_m = json.load(fp)

        attrsN = load_attr_norm(subset, tRange_test, forType_m, varC_m, statDict_m, fr_m)
        xTestN = load_forcing_norm(subset, tRange_test, forType_m, varT_m, statDict_m, fr_m)

        # warm-up
        TestBuff = 0
        if testTrainBuff:
            xTrainN = load_forcing_norm(subset, tRange_train, forType_m, varT_m, statDict_m, fr_m)
            TestBuff = xTrainN.shape[1] - loadtrainBuff
            xTestN = np.concatenate([xTrainN[:, -TestBuff:, :], xTestN], axis=1)

        dq_list = []
        if daObs_m > 0:
            dadataTest = load_dadata_norm(subset, tRange_test, daObs_m, statDict_m, fr_m)
            if testTrainBuff:
                dadataTrain = load_dadata_norm(subset, tRange_train, daObs_m, statDict_m, fr_m)
                dadata = np.concatenate([dadataTrain, dadataTest], axis=1)
            else:
                dadata = dadataTest

            feat_list = [xTestN, dadata]
            dq_list = compute_dq_pack(dadata, statDict_m)
            if len(dq_list) > 0:
                feat_list.extend(dq_list)

            xIn = np.concatenate(feat_list, axis=2)
        else:
            xIn = xTestN

        actual_nx = xIn.shape[-1] + attrsN.shape[-1]
        print(f"  flow_regime(infer)        = {fr_m}")
        print(f"  daObs                     = {daObs_m}")
        print(f"  xIn dim(time-vary)        = {xIn.shape[-1]}")
        print(f"  attrs dim(const)          = {attrsN.shape[-1]}")
        print(f"  actual nx (xIn+attrs)     = {actual_nx}")
        print(f"  expected nx (master.json) = {expected_nx}")
        if expected_nx > 0 and actual_nx != expected_nx:
            raise RuntimeError(
                f"[NX mismatch]\n"
                f"out={out}\nexpected nx={expected_nx}, got nx={actual_nx}\n"
                f"varT={len(varT_m)}, varC={len(varC_m)}, daObs={daObs_m}, dq_used={len(dq_list)}"
            )

        testmodel = loadModel(out, epoch=TestEPOCH)
        filePathLst = master.master.namePred(out, tRange_test, "All", epoch=TestEPOCH)
        testModel(testmodel, xIn, c=attrsN, batchSize=testBatch, filePathLst=filePathLst)

        dataPred = np.ndarray([xTestN.shape[0], xTestN.shape[1], len(filePathLst)])
        for k in range(len(filePathLst)):
            dataPred[:, :, k] = pd.read_csv(filePathLst[k], dtype=float, header=None).values

        temppred = camels.transNormbyDic(dataPred, "runoff", statDict_m, toNorm=False, flow_regime=fr_m)
        pred = camels.basinNorm(temppred, subset, toNorm=False)  # ft3/s

        if obs_keep is None:
            df_obs = camels.DataframeCamels(subset=subset, tRange=tRange_test, forType=forType_m)
            obs0 = df_obs.getDataObs(doNorm=False, rmNan=False, basinnorm=False, flow_regime=fr_m)  # ft3/s
            obs0 = obs0 * 0.0283168  # m3/s
            obs0 = camels.basinTrans(obs0, subset)  # mm/day
            obs_keep = obs0

        if testTrainBuff:
            pred = pred[:, TestBuff:, :]

        pred = pred * 0.0283168
        pred = camels.basinTrans(pred, subset)  # mm/day
        predLst.append(pred)

    obs = obs_keep  # mm/day

   
    obs2 = obs.squeeze()  # [nB, nT]
    
    statDictLst = []
    for i, p in enumerate(predLst):
        pred2 = p.squeeze()  # [nB, nT]
        sd = stat.statError(pred2, obs2)
    
        
        if "PBias" not in sd:
            denom = np.nansum(obs2, axis=1) + 1e-12
            sd["PBias"] = 100.0 * np.nansum(pred2 - obs2, axis=1) / denom
    
        statDictLst.append(sd)
    
    ）
    keyLst = ["NSE", "KGE", "FLV", "FHV", "AFLV", "AFHV",
              "highRMSE", "lowRMSE", "midRMSE",
              "Bias", "R2", "Corr", "PBias"]
    
   
    plt.rcParams["font.size"] = 14
    dataBox = []
    for statStr in keyLst:
        temp = []
        for d in statDictLst:
            if statStr not in d:
                temp.append(np.array([]))
                continue
            a = np.asarray(d[statStr], dtype=float)
            a = a[np.isfinite(a)]
            temp.append(a)
        dataBox.append(temp)
    
    fig = plot.plotBoxFig(dataBox, keyLst, labelname, sharey=False, figsize=(14, 6))
    fig.patch.set_facecolor("white")
    fig.show()
    plt.savefig(os.path.join(rootOut, save_path, "Boxplot_AllMetrics.png"), dpi=500)
    
   
    def summarize_metric(sd, k, how="median"):
        if k not in sd:
            return np.nan
        v = np.asarray(sd[k], dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan
        if how == "mean":
            return float(np.nanmean(v))
        return float(np.nanmedian(v))
    
    rows = []
    for name, sd in zip(labelname, statDictLst):
        row = {"model": name}
        for k in keyLst:
            row[k] = summarize_metric(sd, k, how="median")
        rows.append(row)
    
    df_metric = pd.DataFrame(rows).set_index("model")
    
    print("\n========== Test metrics summary (median over basins) ==========")
    print(df_metric.round(4).to_string())
    
    csv_metric = os.path.join(rootOut, save_path, "TestMetrics_MedianOverBasins.csv")
    df_metric.to_csv(csv_metric)
    print("Saved:", csv_metric)
    
    
    # ----------------------------
    direction = {
        "NSE": "higher",
        "KGE": "higher",
        "R2": "higher",
        "Corr": "higher",
    
        "highRMSE": "lower",
        "lowRMSE": "lower",
        "midRMSE": "lower",
    
        
        "Bias": "abs0",
        "PBias": "abs0",
        "FLV": "abs0",
        "FHV": "abs0",
    
      
        "AFLV": "lower",
        "AFHV": "lower",
    }
    
    idx_old = labelname.index("DI(orig)")
    idx_new = labelname.index("DI(improved)")
    
    old_row = df_metric.iloc[idx_old]
    new_row = df_metric.iloc[idx_new]
    
    gain_rows = []
    for k in keyLst:
        o = float(old_row.get(k, np.nan))
        n = float(new_row.get(k, np.nan))
        if not np.isfinite(o) or not np.isfinite(n):
            continue
    
        mode = direction.get(k, "higher")
        if mode == "higher":
            gain = n - o
            gain_pct = (gain / (abs(o) + 1e-12)) * 100.0
        elif mode == "lower":
            gain = o - n
            gain_pct = (gain / (abs(o) + 1e-12)) * 100.0
        else:  # abs0
            gain = abs(o) - abs(n)
            gain_pct = (gain / (abs(o) + 1e-12)) * 100.0
    
        gain_rows.append({
            "metric": k,
            "DI(orig)_median": o,
            "DI(improved)_median": n,
            "gain(>0 better)": gain,
            "gain_percent(%)": gain_pct,
            "rule": mode
        })
    
    df_gain = pd.DataFrame(gain_rows)
    
    print("\n========== DI(improved) vs DI(orig): gain table (gain>0 means better) ==========")
    print(df_gain.round(4).to_string(index=False))
    
    csv_gain = os.path.join(rootOut, save_path, "DI_Improvement_vs_Orig.csv")
    df_gain.to_csv(csv_gain, index=False)
    print("Saved:", csv_gain)
    dataBox = []
    for statStr in keyLst:
        temp = []
        for d in statDictLst:
            a = d[statStr]
            a = a[~np.isnan(a)]
            temp.append(a)
        dataBox.append(temp)

    fig = plot.plotBoxFig(dataBox, keyLst, labelname, sharey=False, figsize=(12, 5))
    fig.patch.set_facecolor("white")
    fig.show()
    plt.savefig(os.path.join(rootOut, save_path, "Boxplot.png"), dpi=500)

    # ===========================================================
    # 5) Timeseries + locations（画三模型）
    # ===========================================================
    plt.rcParams["font.size"] = 12
    gageinfo = camels.gageDict
    gagelat = gageinfo["lat"]
    gagelon = gageinfo["lon"]

    gageindex = np.random.randint(0, 671, size=7).tolist()
    plat = gagelat[gageindex]
    plon = gagelon[gageindex]
    t = utils.time.tRange2Array(tRange_test)

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), constrained_layout=True)
    axes = axes.ravel()
    fig.delaxes(axes[-1])
    axes[-1] = fig.add_subplot(4, 2, 8, projection=ccrs.PlateCarree())

    npred = min(len(predLst), 3)
    subtitle = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(k)", "(l)"]
    txt = ["a", "b", "c", "d", "e", "f", "g", "h", "k"]
    ylabel = "Flow rate ($\\mathregular{m^3}$/s)"  # 你原代码这么写，这里不改

    for k in range(len(gageindex)):
        iGrid = gageindex[k]
        yPlot = [obs.squeeze()[iGrid, :]] + [predLst[i].squeeze()[iGrid, :] for i in range(npred)]

        leg = ["USGS"]
        for mi in range(npred):
            leg.append(f"{labelname[mi]}: {statDictLst[mi]['NSE'][iGrid]:.2f}")

        nLine = len(yPlot)
        plot.plotTS(
            t, yPlot,
            ax=axes[k],
            cLst="kbrmg",
            markerLst=["-"] * nLine,
            legLst=leg,
            title=subtitle[k],
            linespec=["-"] + [":"] * (nLine - 1),
            ylabel=ylabel,
        )

    plot.plotlocmap(
        plat, plon,
        ax=axes[-1],
        baclat=gagelat,
        baclon=gagelon,
        title=subtitle[-1],
        txtlabel=txt,
    )
    fig.patch.set_facecolor("white")
    fig.show()
    plt.savefig(os.path.join(rootOut, save_path, "Timeseries.png"), dpi=500)

    
    fig, axs = plt.subplots(
        4, 1, figsize=(8, 11),
        constrained_layout=True,
        subplot_kw={"projection": ccrs.PlateCarree()}
    )
    axs = axs.ravel()

    idx_lstm, idx_old, idx_new = 0, 1, 2

    plot.plotMap(
        statDictLst[idx_lstm]["NSE"],
        fig=fig, ax=axs[0],
        lat=gagelat, lon=gagelon,
        title="(a) LSTM",
        cRange=[0.0, 1.0],
        shape=None,
    )
    plot.plotMap(
        statDictLst[idx_old]["NSE"],
        fig=fig, ax=axs[1],
        lat=gagelat, lon=gagelon,
        title="(b) DI (orig)",
        cRange=[0.0, 1.0],
        shape=None,
    )
    plot.plotMap(
        statDictLst[idx_new]["NSE"],
        fig=fig, ax=axs[2],
        lat=gagelat, lon=gagelon,
        title="(c) DI (improved)",
        cRange=[0.0, 1.0],
        shape=None,
    )

    deltaNSE = statDictLst[idx_new]["NSE"] - statDictLst[idx_old]["NSE"]
    
        
    deltaNSE = statDictLst[idx_new]["NSE"] - statDictLst[idx_old]["NSE"]

    d = np.asarray(deltaNSE, dtype=float)
    d = d[np.isfinite(d)]  
    eps0 = 1e-6            

    inc = d[d > eps0]      
    dec = d[d < -eps0]    
    same = d[np.abs(d) <= eps0]

    print("\n========== Delta NSE (improved - orig) summary ==========")
    print(f"Total valid basins: {d.size}")
    print(f"Increased basins  : {inc.size} ({inc.size/d.size*100:.1f}%)")
    print(f"Decreased basins  : {dec.size} ({dec.size/d.size*100:.1f}%)")
    print(f"Unchanged basins  : {same.size} ({same.size/d.size*100:.1f}%)")

   
    bins = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1.00], dtype=float)

    def bin_stats(vals, bins):
        
        if vals.size == 0:
            cnt = np.zeros(len(bins) - 1, dtype=int)
            ratio = np.zeros(len(bins) - 1, dtype=float)
            return cnt, ratio
        cnt, _ = np.histogram(vals, bins=bins)
        ratio = cnt / vals.size
        return cnt, ratio

    inc_cnt, inc_ratio = bin_stats(inc, bins)
    dec_cnt, dec_ratio = bin_stats(np.abs(dec), bins)

    
    labels = [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins)-1)]

    df_delta = pd.DataFrame({
        "bin": labels,
        "inc_count": inc_cnt,
        "inc_ratio_of_increases": inc_ratio,
        "dec_count": dec_cnt,
        "dec_ratio_of_decreases": dec_ratio,
    })

    print("\n[Delta NSE bins] ratios are within increases/decreases respectively:")
    print(df_delta.to_string(index=False))

  
    out_csv = os.path.join(rootOut, save_path, "DeltaNSE_bins_summary.csv")
    df_delta.to_csv(out_csv, index=False)
    print("Saved:", out_csv)
    
    
    import numpy as np
    import matplotlib.pyplot as plt
    
    figH, axH = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)
    
    x = np.arange(len(df_delta["bin"]))
    width = 0.8
    
    # (a) increases: ratio within increased basins
    axH[0].bar(x, df_delta["inc_ratio_of_increases"].values, width=width)
    axH[0].set_xticks(x)
    axH[0].set_xticklabels(df_delta["bin"].values, rotation=45, ha="right")
    axH[0].set_ylabel("Fraction within increased basins")
    axH[0].set_title("Delta NSE > 0 (improved - orig)")
    axH[0].set_ylim(0, max(0.05, np.nanmax(df_delta["inc_ratio_of_increases"].values) * 1.2))
    axH[0].grid(axis="y", alpha=0.3)
    
    # annotate counts on top
    for i, (r, c) in enumerate(zip(df_delta["inc_ratio_of_increases"].values, df_delta["inc_count"].values)):
        if c > 0:
            axH[0].text(i, r + 0.005, f"{c}", ha="center", va="bottom", fontsize=9)
    
    # (b) decreases: ratio within decreased basins (use |delta|)
    axH[1].bar(x, df_delta["dec_ratio_of_decreases"].values, width=width, color="tab:orange")
    axH[1].set_xticks(x)
    axH[1].set_xticklabels(df_delta["bin"].values, rotation=45, ha="right")
    axH[1].set_ylabel("Fraction within decreased basins")
    axH[1].set_title("Delta NSE < 0 (absolute magnitude |delta|)")
    axH[1].set_ylim(0, max(0.05, np.nanmax(df_delta["dec_ratio_of_decreases"].values) * 1.2))
    axH[1].grid(axis="y", alpha=0.3)
    
    for i, (r, c) in enumerate(zip(df_delta["dec_ratio_of_decreases"].values, df_delta["dec_count"].values)):
        if c > 0:
            axH[1].text(i, r + 0.005, f"{c}", ha="center", va="bottom", fontsize=9)
    
    out_png = os.path.join(rootOut, save_path, "DeltaNSE_hist.png")
    plt.savefig(out_png, dpi=300)
    plt.show()
    print("Saved:", out_png)
    # ===== END NEW =====
    
   
    
    plot.plotMap(
        deltaNSE,
        fig=fig, ax=axs[3],
        lat=gagelat, lon=gagelon,
        title="(d) Delta NSE = improved - orig",
        shape=None,
        cRange=[-0.5, 0.5],
    )

    fig.show()
    plt.savefig(os.path.join(rootOut, save_path, "NSEPattern.png"), dpi=500)

  
    print("\nRunning sensitivity analysis for PFE/TPE ...")

    obs2 = obs.squeeze()  # 
    pred2_lst = [p.squeeze() for p in predLst]  # 3 models, each [nB, nT]
    nB = obs2.shape[0]

    idx_lstm, idx_old, idx_new = 0, 1, 2
    half_win_steps = 3  
    min_sep_list = [7, 14, 30]
    topk_list = [10, 20, 30]

    sens_dir = os.path.join(rootOut, save_path, "PeakSensitivity")
    os.makedirs(sens_dir, exist_ok=True)

    rows = []  # for summary table

    for min_sep_days in min_sep_list:
        for topk in topk_list:
            print(f"\n[Config] topk={topk}, min_sep_days={min_sep_days}, window={half_win_steps} days")

          
            peak_lists = []
            for b in range(nB):
                peaks = build_valid_peak_list(
                    obs2[b, :], k=topk, min_sep=min_sep_days, half_win_steps=half_win_steps
                )
                peak_lists.append(peaks)

            
            basin_pfe_all = []
            basin_tpe_all = []
            for m in range(len(pred2_lst)):
                basin_pfe = np.full((nB,), np.nan, dtype=float)
                basin_tpe = np.full((nB,), np.nan, dtype=float)

                for b in range(nB):
                    peaks = peak_lists[b]
                    if len(peaks) == 0:
                        continue
                    pfe_list, tpe_list = calc_pfe_tpe_from_peaks(
                        obs2[b, :], pred2_lst[m][b, :], peaks, half_win_steps=half_win_steps
                    )
                    if len(pfe_list) > 0:
                        basin_pfe[b] = float(np.mean(pfe_list))  # ratio
                        basin_tpe[b] = float(np.mean(tpe_list))  # days

                basin_pfe_all.append(basin_pfe)
                basin_tpe_all.append(basin_tpe)

            for m, name in enumerate(labelname):
                med_pfe = np.nanmedian(basin_pfe_all[m]) * 100
                med_tpe = np.nanmedian(basin_tpe_all[m])
                n_valid = int(np.sum(np.isfinite(basin_pfe_all[m])))
                rows.append(dict(
                    topk=topk,
                    min_sep_days=min_sep_days,
                    win_pm_days=half_win_steps,
                    model=name,
                    basins_with_events=n_valid,
                    median_PFE_percent=med_pfe,
                    median_TPE_days=med_tpe
                ))
                print(f"  {name:12s}: basins={n_valid}/{nB}, median_PFE={med_pfe:.2f}%, median_TPE={med_tpe:.2f} d")

            # --- 4) improved vs orig better fraction）---
            pfe_old = basin_pfe_all[idx_old]
            pfe_new = basin_pfe_all[idx_new]
            tpe_old = basin_tpe_all[idx_old]
            tpe_new = basin_tpe_all[idx_new]

            v_pfe = np.isfinite(pfe_old) & np.isfinite(pfe_new)
            v_tpe = np.isfinite(tpe_old) & np.isfinite(tpe_new)
            better_pfe = int(np.sum(pfe_new[v_pfe] < pfe_old[v_pfe])) if np.any(v_pfe) else 0
            better_tpe = int(np.sum(tpe_new[v_tpe] < tpe_old[v_tpe])) if np.any(v_tpe) else 0

         
            figP, axP = plt.subplots(2, 2, figsize=(12, 10))
            axP = axP.ravel()

        
            data_pfe = [basin_pfe_all[i] * 100 for i in range(3)]
            data_pfe = [d[np.isfinite(d)] for d in data_pfe]
            axP[0].boxplot(data_pfe, labels=labelname)
            axP[0].set_ylabel("PFE (%)")
            axP[0].set_title(f"(a) PFE (Top{topk}, minSep={min_sep_days}d, window={half_win_steps}d)")
            axP[0].grid(True, alpha=0.3)

          )
            data_tpe = [basin_tpe_all[i] for i in range(3)]
            data_tpe = [d[np.isfinite(d)] for d in data_tpe]
            axP[1].boxplot(data_tpe, labels=labelname)
            axP[1].set_ylabel("TPE (days)")
            axP[1].set_title(f"(b) TPE (Top{topk}, minSep={min_sep_days}d, window={half_win_steps}d)")
            axP[1].grid(True, alpha=0.3)

          
            x = pfe_old[v_pfe] * 100
            y = pfe_new[v_pfe] * 100
            axP[2].scatter(x, y, alpha=0.5, s=20)
            if x.size > 0:
                mn = min(x.min(), y.min())
                mx = max(x.max(), y.max())
                axP[2].plot([mn, mx], [mn, mx], "r--", alpha=0.6, label="1:1 line")
                axP[2].text(
                    0.05, 0.95,
                    f"Improved better: {better_pfe}/{x.size} ({better_pfe/x.size*100:.1f}%)",
                    transform=axP[2].transAxes, va="top"
                )
            axP[2].set_xlabel("DI(orig) PFE (%)")
            axP[2].set_ylabel("DI(improved) PFE (%)")
            axP[2].set_title("(c) PFE: orig vs improved")
            axP[2].grid(True, alpha=0.3)
            axP[2].legend()

            # (d) TPE scatter orig vs improved
            x = tpe_old[v_tpe]
            y = tpe_new[v_tpe]
            axP[3].scatter(x, y, alpha=0.5, s=20)
            if x.size > 0:
                mn = min(x.min(), y.min())
                mx = max(x.max(), y.max())
                axP[3].plot([mn, mx], [mn, mx], "r--", alpha=0.6, label="1:1 line")
                axP[3].text(
                    0.05, 0.95,
                    f"Improved better: {better_tpe}/{x.size} ({better_tpe/x.size*100:.1f}%)",
                    transform=axP[3].transAxes, va="top"
                )
            axP[3].set_xlabel("DI(orig) TPE (days)")
            axP[3].set_ylabel("DI(improved) TPE (days)")
            axP[3].set_title("(d) TPE: orig vs improved")
            axP[3].grid(True, alpha=0.3)
            axP[3].legend()

            plt.tight_layout()
            fig_path = os.path.join(
                sens_dir,
                f"PeakErrors_k{topk}_sep{min_sep_days}_winpm{half_win_steps}.png"
            )
            plt.savefig(fig_path, dpi=500)
            plt.close(figP)  
            print("  Saved figure:", fig_path)

   
    df_sens = pd.DataFrame(rows)
    csv_path = os.path.join(sens_dir, "PeakSensitivitySummary.csv")
    df_sens.to_csv(csv_path, index=False)
    print("\nSaved summary table:", csv_path)

   
    try:
        pivot_pfe = df_sens.pivot_table(
            index=["min_sep_days", "topk"],
            columns="model",
            values="median_PFE_percent"
        )
        print("\nMedian PFE(%) pivot table:\n", pivot_pfe)

        pivot_tpe = df_sens.pivot_table(
            index=["min_sep_days", "topk"],
            columns="model",
            values="median_TPE_days"
        )
        print("\nMedian TPE(days) pivot table:\n", pivot_tpe)
    except Exception as e:
        print("Pivot print skipped due to:", e)
        
        
        
