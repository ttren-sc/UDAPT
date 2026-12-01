import os
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr


def CCCscore(y_pred, y_true, mode='all'):
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.numpy()
    elif isinstance(y_pred, pd.DataFrame):
        y_pred = np.array(y_pred)
    elif not isinstance(y_pred, np.ndarray):
        y_pred = np.array(y_pred)

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.numpy()
    elif isinstance(y_true, pd.DataFrame):
        y_true = np.array(y_true)
    elif not isinstance(y_true, np.ndarray):
        y_true = np.array(y_true)

    # mode='all'：原版flatten全局CCC（你原来的overall）
    if mode == 'all':
        y_pred = y_pred.reshape(-1, 1)
        y_true = y_true.reshape(-1, 1)
        ccc_value = 0
        for i in range(y_pred.shape[1]):
            yp = y_pred[:, i]
            yt = y_true[:, i]
            if np.var(yp) < 1e-8 or np.var(yt) < 1e-8:
                ccc = np.nan
            else:
                r = np.corrcoef(yp, yt)[0, 1]
                mean_t = np.mean(yt)
                mean_p = np.mean(yp)
                var_t = np.var(yt)
                var_p = np.var(yp)
                sd_t = np.std(yt)
                sd_p = np.std(yp)
                numerator = 2 * r * sd_t * sd_p
                denominator = var_t + var_p + (mean_t - mean_p) ** 2
                ccc = numerator / denominator
            ccc_value += ccc
        ccc_score = ccc_value / y_pred.shape[1]
        return ccc_score

    # mode='avg'：每个细胞单独算CCC，再取平均（新增的合理overall）
    elif mode == 'avg':
        ccc_list = []
        for i in range(y_pred.shape[1]):
            yp = y_pred[:, i]
            yt = y_true[:, i]
            if np.var(yp) < 1e-8 or np.var(yt) < 1e-8:
                ccc_list.append(np.nan)
                continue
            r = np.corrcoef(yp, yt)[0, 1]
            mean_t = np.mean(yt)
            mean_p = np.mean(yp)
            var_t = np.var(yt)
            var_p = np.var(yp)
            sd_t = np.std(yt)
            sd_p = np.std(yp)
            numerator = 2 * r * sd_t * sd_p
            denominator = var_t + var_p + (mean_t - mean_p) ** 2
            ccc = numerator / denominator
            ccc_list.append(ccc)
        return np.nanmean(ccc_list)


def L1error(pred, true):
    return np.mean(np.abs(pred - true))


def rmse_eval(y_pred, y_true):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return rmse


def output_eval(predict_df, target_df, result_path, method, run):
    cols = target_df.columns.tolist()
    k = len(cols)
    print(cols)
    # 两列汇总：原版flatten overall + 细胞均值overall_avg
    cols.extend(["overall", "overall_avg"])

    result = pd.DataFrame(np.zeros((4, k + 2)), columns=cols, index=['CCC', 'MAE', 'RMSE', 'Pearson'])

    # ===== 单个细胞指标 =====
    pearson_list = []
    mae_list = []
    rmse_list = []
    ccc_list = []
    for i in range(predict_df.shape[1]):
        yp = predict_df.iloc[:, i].values
        yt = target_df.iloc[:, i].values
        c = CCCscore(yp, yt, mode='all')
        m = L1error(yp, yt)
        r = rmse_eval(yp, yt)
        p, _ = pearsonr(yp, yt)

        result.iloc[0, i] = c
        result.iloc[1, i] = m
        result.iloc[2, i] = r
        result.iloc[3, i] = p

        ccc_list.append(c)
        mae_list.append(m)
        rmse_list.append(r)
        pearson_list.append(p)

    # ===== 1. 原版 overall（flatten，保留你原来的逻辑） =====
    ccc_flat = CCCscore(predict_df.values, target_df.values, mode='all')
    mae_flat = L1error(predict_df.values, target_df.values)
    rmse_flat = rmse_eval(predict_df.values, target_df.values)
    pear_flat, _ = pearsonr(predict_df.values.flatten(order='F'), target_df.values.flatten(order='F'))

    result.loc['CCC', 'overall'] = ccc_flat
    result.loc['MAE', 'overall'] = mae_flat
    result.loc['RMSE', 'overall'] = rmse_flat
    result.loc['Pearson', 'overall'] = pear_flat

    print(f"\n【flatten overall】CCC:{ccc_flat:.6f}, MAE:{mae_flat:.6f}, RMSE:{rmse_flat:.6f}, Pearson:{pear_flat:.6f}")

    # ===== 2. 新增 overall_avg：每个细胞指标求平均（推荐正文用） =====
    ccc_avg = np.nanmean(ccc_list)
    mae_avg = np.nanmean(mae_list)
    rmse_avg = np.nanmean(rmse_list)
    pear_avg = np.nanmean(pearson_list)

    result.loc['CCC', 'overall_avg'] = ccc_avg
    result.loc['MAE', 'overall_avg'] = mae_avg
    result.loc['RMSE', 'overall_avg'] = rmse_avg
    result.loc['Pearson', 'overall_avg'] = pear_avg

    print(f"【per-cell avg overall】CCC:{ccc_avg:.6f}, MAE:{mae_avg:.6f}, RMSE:{rmse_avg:.6f}, Pearson:{pear_avg:.6f}")
    print("\n", result)

    new_result_path = result_path + '/evals'
    if not os.path.exists(new_result_path):
        os.makedirs(new_result_path)
    result.to_csv(new_result_path + '/' + method + '_eval_' + str(run) + '.csv')
    return result


def cal_evals(path, name, src, tgt, run, methods, target_df):
    if tgt is None:
        result_path_final = path + "/" + name + "_" + src
    else:
        result_path_final = path + "/" + name + "_" + src + "_" + tgt
    for item in methods:
        prop_path = result_path_final + '/props/' + item + '_prop_' + str(run) + '.csv'
        item_prop = pd.read_csv(prop_path)
        output_eval(item_prop, target_df, result_path_final, item, run)


if __name__ == "__main__":
    methods = ["scADDA", "Scaden", "TAPE",
               "CIBERSORT", "DeconRNASeq", "EPIC", "DSA",
               "MuSiC", "BisqueRNA", "DWLS", "deconvSeq", "SCDC"]
    name = 'Marrow'
    src = 'droplet'
    tgt = 'smart'
    run = 2
    result_path = 'D:/Program/Pycharm/PyCharmProjects/Exp4/results'
    data_path = 'D:/Program/Pycharm/PyCharmProjects/Exp4/data'
    target_num = 500
    store2 = pd.HDFStore(data_path + '/' + 'sim_target/' + name + '_tgt_' + str(target_num) + '.h5')
    tgt_prop = store2['y_tgt']
    cal_evals(result_path, name, src, tgt, run, methods, tgt_prop)
