# utils.py
import numpy as np
import pandas as pd
import os
import torch
import anndata
import scanpy as sc
import scvelo as scv
import csv
from tqdm import tqdm
from numpy.random import choice
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class MyDataset(Dataset):
    def __init__(self, x, y):
        super(MyDataset, self).__init__()
        assert x.shape[0] == y.shape[0]
        self.x = x
        # self.y = y
        self.y = np.asarray(y) if not isinstance(y, np.ndarray) else y

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def preprocess(counts1, counts2, meta1, meta2):
    cts1 = meta1['cellType'].tolist()
    cts2 = meta2['cellType'].tolist()
    common_cts = list(set(cts1).intersection(set(cts2)))
    k = len(common_cts)
    meta1 = meta1.loc[meta1['cellType'].isin(common_cts)]
    meta2 = meta2.loc[meta2['cellType'].isin(common_cts)]
    cells1 = meta1.index
    cells2 = meta2.index
    counts1 = counts1.loc[cells1, ]
    counts2 = counts2.loc[cells2, ]
    cts1 = meta1['cellType'].tolist()
    cts2 = meta2['cellType'].tolist()
    counts1.index = cts1
    counts2.index = cts2
    return counts1, counts2, k

def counts2FPKM(counts, genelen):
    genelen = pd.read_csv(genelen, sep=',')
    genelen['TranscriptLength'] = genelen['Transcript end (bp)'] - genelen['Transcript start (bp)']
    genelen = genelen[['Gene name', 'TranscriptLength']]
    genelen = genelen.groupby('Gene name').max()
    inter = counts.columns.intersection(genelen.index)
    samplename = counts.index
    counts = counts[inter].values
    genelen = genelen.loc[inter].T.values
    totalreads = counts.sum(axis=1)
    counts = counts * 1e9 / (genelen * totalreads.reshape(-1, 1))
    counts = pd.DataFrame(counts, columns=inter, index=samplename)
    return counts

def FPKM2TPM(fpkm):
    genename = fpkm.columns
    samplename = fpkm.index
    fpkm = fpkm.values
    total = fpkm.sum(axis=1).reshape(-1, 1)
    fpkm = fpkm * 1e6 / total
    fpkm = pd.DataFrame(fpkm, columns=genename, index=samplename)
    return fpkm

def counts2TPM(counts, genelen):
    fpkm = counts2FPKM(counts, genelen)
    tpm = FPKM2TPM(fpkm)
    return tpm

def ProcessInputData(train_x, test_x, sep=None, datatype='counts', variance_threshold=0.9,
                     scaler="mms", genelenfile=None, scaler_axis='sample'):
    """预处理函数，支持 per-sample 和 per-gene 缩放（训练集 scaler 固定）"""
    # 数据类型转换
    if datatype == 'FPKM':
        if genelenfile is None:
            raise Exception("Please add gene length file!")
        print('Transforming to FPKM')
        train_x = counts2FPKM(train_x, genelenfile)
    elif datatype == 'CPM':
        print('Applying CPM normalization to source domain (scRNA-seq counts)...')
        train_x = train_x.div(train_x.sum(axis=1), axis=0) * 1e6
        # test_x 不做 CPM（microarray 等非 count 数据不适用）
        print('Note: target domain unchanged (CPM only applicable to count-based source data)')

    elif datatype == 'TPM':
        if genelenfile is None:
            raise Exception("Please add gene length file!")
        print('Transforming to TPM')
        train_x = counts2TPM(train_x, genelenfile)
    elif datatype == 'counts':
        print('Using counts data to train model')

    # 方差筛选：仅基于训练集（Point 7）
    print('Cutting variance (only on training set)...')

    # var_cutoff = train_x.var(axis=0).sort_values(ascending=False)[int(train_x.shape[1] * variance_threshold)]
    # train_x = train_x.loc[:, train_x.var(axis=0) > var_cutoff]

    train_var = train_x.var(axis=0)
    n_train_keep = max(200, int(train_x.shape[1] * (1 - variance_threshold)))
    train_cutoff = train_var.sort_values(ascending=False).iloc[n_train_keep - 1]
    train_highvar = train_x.columns[train_var >= train_cutoff]

    # 测试集不做独立筛选，直接取与训练集交集的基因
    # inter = train_x.columns.intersection(test_x.columns)
    inter = train_highvar.intersection(test_x.columns)

    train_x = train_x[inter]
    test_x = test_x[inter]

    # log 变换
    print('Log transforming...')
    train_x = np.log2(train_x + 1)
    test_x = np.log2(test_x + 1)

    if scaler == 'ss':
        print("Using standard scaler...")
        if scaler_axis == 'sample':
            # Per-sample scaling (each sample standardized independently)
            print("Per-sample scaling...")

            ss_train_x = StandardScaler().fit_transform(train_x.T).T
            ss_test_x = StandardScaler().fit_transform(test_x.T).T  # 测试集独立缩放
        elif scaler_axis == 'gene':
            # Per-gene scaling with scaler fitted on training set only
            print("Per-gene scaling, scaler fitted on training set only...")
            ss = StandardScaler()
            ss_train_x = ss.fit_transform(train_x.values)
            ss_test_x = ss.transform(test_x.values)
            # ★ clip 到 [0,1]
            ss_train_x = np.clip(ss_train_x, 0, 1)
            ss_test_x = np.clip(ss_test_x, 0, 1)
        else:
            raise ValueError("scaler_axis must be 'sample' or 'gene'.")
        return ss_train_x, ss_test_x, inter

    elif scaler == 'mms':
        print("Using minmax scaler...")
        if scaler_axis == 'sample':
            # Per-sample scaling (as TAPE)
            print("Per-sample scaling...")
            # mms = MinMaxScaler()
            # mms_train_x = mms.fit_transform(train_x.T).T
            mms_train_x = MinMaxScaler().fit_transform(train_x.T).T
            # mms_test_x = mms.fit_transform(test_x.T).T  # 每个样本独立缩放
            mms_test_x = MinMaxScaler().fit_transform(test_x.T).T  # 测试集独立缩放

        elif scaler_axis == 'gene':
            # Per-gene scaling with scaler fitted on training set only
            print("Per-gene scaling, scaler fitted on training set only...")
            mms = MinMaxScaler()
            mms_train_x = mms.fit_transform(train_x.values)  # 用 .values 避免索引干扰
            mms_test_x = mms.transform(test_x.values)  # 关键：只用 transform

            # ★ clip 到 [0,1]
            mms_train_x = np.clip(mms_train_x, 0, 1)
            mms_test_x = np.clip(mms_test_x, 0, 1)
        else:
            raise ValueError("scaler_axis must be 'sample' or 'gene'.")
        return mms_train_x, mms_test_x, inter


def ProcessInputData_intersect_both(
    train_x, test_x, datatype='counts', variance_threshold=0.85,
    scaler="mms", genelenfile=None, log_transform=False, scaler_axis='gene',
    test_variance_threshold=None
):
    """
    分别取高变基因后取交集（修正版）：
    - variance_threshold 语义与 ProcessInputData 一致：(1 - threshold) 比例的高变基因
    - 支持 log_transform 开关
    - scaler 规则与 source_only 一致
    - 交集过小自动 fallback
    """
    if test_variance_threshold is None:
        test_variance_threshold = variance_threshold

    if datatype == 'counts':
        print('Using counts data (intersect_both)')
    elif datatype == 'FPKM':
        if genelenfile is None:
            raise Exception("Please add gene length file!")
        train_x = counts2FPKM(train_x, genelenfile)
    elif datatype == 'TPM':
        if genelenfile is None:
            raise Exception("Please add gene length file!")
        train_x = counts2TPM(train_x, genelenfile)

    # ---- 分别方差筛选（语义修正：与 source_only 一致）----
    print('Cutting variance on BOTH train and test independently...')

    # Train: 保留 top (1 - variance_threshold) 比例
    train_var = train_x.var(axis=0)
    n_train_keep = max(200, int(train_x.shape[1] * (1 - variance_threshold)))
    train_cutoff = train_var.sort_values(ascending=False).iloc[n_train_keep - 1]
    train_highvar = train_x.columns[train_var >= train_cutoff]

    # Test: 保留 top (1 - test_variance_threshold) 比例
    test_var = test_x.var(axis=0)
    n_test_keep = max(200, int(test_x.shape[1] * (1 - test_variance_threshold)))
    test_cutoff = test_var.sort_values(ascending=False).iloc[n_test_keep - 1]
    test_highvar = test_x.columns[test_var >= test_cutoff]

    # 交集
    inter = list(set(train_highvar) & set(test_highvar) & set(train_x.columns) & set(test_x.columns))
    print(f'  train_highvar={len(train_highvar)} (keep {n_train_keep}), '
          f'test_highvar={len(test_highvar)} (keep {n_test_keep}), '
          f'intersect={len(inter)}')

    # Fallback：交集过小
    if len(inter) < 100:
        print(f'  [WARNING] Intersection too small ({len(inter)}), falling back to train_highvar overlap')
        inter = list(set(train_highvar) & set(train_x.columns) & set(test_x.columns))
        print(f'  Fallback intersect={len(inter)}')

    if len(inter) < 50:
        raise ValueError(f"Too few common genes ({len(inter)}) even after fallback. "
                         f"Check data alignment or relax variance_threshold.")

    train_x = train_x[inter]
    test_x = test_x[inter]

    # ---- log 变换（可选）----
    if log_transform:
        print('Applying log2(x+1) transformation...')
        train_x = np.log2(train_x + 1)
        test_x = np.log2(test_x + 1)
    else:
        print('Skipping log transformation (log_transform=False)...')

    # ---- scaling ----
    if scaler == 'mms':
        print(f"Using minmax scaler (axis='{scaler_axis}')...")
        if scaler_axis == 'sample':
            mms_train_x = MinMaxScaler().fit_transform(train_x.T).T
            mms_test_x = MinMaxScaler().fit_transform(test_x.T).T
        elif scaler_axis == 'gene':
            mms = MinMaxScaler()
            mms_train_x = mms.fit_transform(train_x.values)
            mms_test_x = mms.transform(test_x.values)
        else:
            raise ValueError("scaler_axis must be 'sample' or 'gene'.")
        return mms_train_x, mms_test_x, inter

    elif scaler == 'ss':
        print(f"Using standard scaler (axis='{scaler_axis}')...")
        if scaler_axis == 'sample':
            ss_train_x = StandardScaler().fit_transform(train_x.T).T
            ss_test_x = StandardScaler().fit_transform(test_x.T).T
        elif scaler_axis == 'gene':
            ss = StandardScaler()
            ss_train_x = ss.fit_transform(train_x.values)
            ss_test_x = ss.transform(test_x.values)
        else:
            raise ValueError("scaler_axis must be 'sample' or 'gene'.")
        return ss_train_x, ss_test_x, inter

    else:
        raise ValueError(f"Unknown scaler: {scaler}")


def trainTestSplit(X, Y, train_num, seed):
    """将数据集拆分为源域（train_num个样本）和预训练域（剩余样本）"""
    np.random.seed(seed)
    X_num = X.shape[0]
    pre_index = list(range(X_num))
    src_index = []
    for i in range(train_num):
        randomIndex = int(np.random.uniform(0, len(pre_index)))
        src_index.append(pre_index[randomIndex])
        del pre_index[randomIndex]
    src_data = X[src_index]
    src_label = Y[src_index]
    pre_data = X[pre_index]
    pre_label = Y[pre_index]
    return src_data, pre_data, src_label, pre_label

def split_full_source_for_scratch(X, Y, seed):
    """Scratch 变体使用全部 labeled pool，无需拆分"""
    return X, Y  # 直接返回全部数据作为源域

def h5adTodf(path):
    adata = sc.read_h5ad(path)
    sc_df = scv.DataFrame(adata.X) # index: cells, columns: genes.
    # sc_df = pd.DataFrame(adata.X.todense())

    genes = adata.var.index
    sc_df.columns = genes

    cells = adata.obs.index
    sc_df.index = cells

    sc_meta = adata.obs.loc[:,['cellID', 'cellType']]

    return sc_df, sc_meta




