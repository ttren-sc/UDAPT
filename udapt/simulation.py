"""
simulation_v2.py
================
Fixed version: proper celltype handling for DataFrame input.
No hard constraints, scenario-mix driven by real data.
"""

import numpy as np
import pandas as pd
import os
import time
import gc
from tqdm import tqdm
from numpy.random import choice
import anndata


# ===================== 场景自动生成（保持不变） =====================
def _auto_scenarios_from_data(celltype_names, baseline_props,
                              n_scenarios=7, random_state=None):
    """通用场景生成：所有扰动基于真实比例，无硬编码"""
    if random_state is not None:
        np.random.seed(random_state)

    n = len(celltype_names)
    baseline = np.array([baseline_props.get(ct, 1 / n) for ct in celltype_names])
    baseline = baseline / baseline.sum()

    sorted_idx = np.argsort(baseline)
    dominant_idx = sorted_idx[-min(3, n):]
    rare_idx = sorted_idx[:min(2, max(1, n - 1))]

    props_array = np.array(list(baseline_props.values()))
    prop_std = props_array.std() if len(props_array) > 1 else 0.05

    def _up_factor(idx):
        base = baseline[idx]
        return min(2.0, max(1.1, 1.0 + prop_std / (base + 0.01)))

    def _down_factor(idx):
        base = baseline[idx]
        return min(0.7, max(0.25, 0.7 - prop_std / (base + 0.01)))

    scenarios = {}

    # 1. Baseline
    scenarios['baseline'] = {'prior': baseline * 10, 'weight': 0.30}

    # 2. Dominant expansion
    for idx in dominant_idx[:2]:
        perturbed = baseline.copy()
        perturbed[idx] *= _up_factor(idx)
        perturbed = perturbed / perturbed.sum() * n
        scenarios[f'dominant_exp_{idx}'] = {
            'prior': np.maximum(perturbed * 8, 0.1), 'weight': 0.10
        }

    # 3. Depleted major
    target = dominant_idx[0]
    perturbed = baseline.copy()
    perturbed[target] *= _down_factor(target)
    perturbed = perturbed / perturbed.sum() * n
    scenarios['depleted_major'] = {
        'prior': np.maximum(perturbed * 8, 0.1), 'weight': 0.15
    }

    # 4. Dual shift
    if len(dominant_idx) >= 2:
        idx_up, idx_down = dominant_idx[0], dominant_idx[1]
        perturbed = baseline.copy()
        perturbed[idx_up] *= _up_factor(idx_up)
        perturbed[idx_down] *= _down_factor(idx_down)
        perturbed = perturbed / perturbed.sum() * n
        scenarios['dual_shift'] = {
            'prior': np.maximum(perturbed * 8, 0.1), 'weight': 0.15
        }

    # 5. Rare boost
    perturbed = baseline.copy()
    for idx in rare_idx:
        perturbed[idx] *= np.random.uniform(3.0, 6.0)
    for i in range(n):
        if i not in rare_idx:
            perturbed[i] *= 0.8
    perturbed = perturbed / perturbed.sum() * n
    scenarios['rare_boost'] = {
        'prior': np.maximum(perturbed * 8, 0.1), 'weight': 0.10
    }

    # 6. Flattened
    flat = np.ones(n) / n
    perturbed = 0.35 * flat + 0.65 * baseline
    scenarios['flattened'] = {
        'prior': np.maximum(perturbed * 10, 0.1), 'weight': 0.10
    }

    # 7. Extreme sparse
    perturbed = baseline.copy()
    zero_count = min(2, n // 3)
    zero_idx = np.random.choice(n, size=zero_count, replace=False)
    perturbed[zero_idx] = 0.001
    perturbed = perturbed / perturbed.sum() * n
    scenarios['extreme_sparse'] = {
        'prior': np.maximum(perturbed * 8, 0.1), 'weight': 0.10
    }

    return scenarios


# ===================== 主函数 =====================
def generate_simulated_data(sc_data, outname=None,
                            d_prior=None,
                            n=500, samplenum=5000,
                            random_state=None, sparse=True, sparse_prob=0.5,
                            rare=False, rare_percentage=0.4,
                            scenario_mode=True,
                            n_scenarios=None,
                            celltype_col='celltype'):
    """
    通用模拟数据生成器（无比例约束，纯数据驱动场景混合）

    Parameters
    ----------
    sc_data : str, DataFrame, or AnnData
        单细胞数据。
        - DataFrame: cells × genes，必须包含 celltype_col 列（或 index 为细胞类型）
        - h5ad: 自动从 obs 读取
    celltype_col : str
        DataFrame 中细胞类型列名（默认 'celltype'）
    """

    # ==================== 数据加载 ====================
    print('[INFO] Reading single-cell dataset...')

    if isinstance(sc_data, str):
        if '.h5ad' in sc_data:
            sc_data = anndata.read_h5ad(sc_data)
            # h5ad 模式：从 obs 取细胞类型
            if celltype_col not in sc_data.obs.columns:
                # 尝试常见列名
                for candidate in ['celltype', 'cell_type', 'CellType', 'celltype_major']:
                    if candidate in sc_data.obs.columns:
                        celltype_col = candidate
                        break
            sc_data.obs[celltype_col] = sc_data.obs[celltype_col].astype(str)
            # 构建 cells × genes DataFrame
            if not isinstance(sc_data.X, np.ndarray):
                expr = pd.DataFrame(
                    sc_data.X.toarray(),
                    index=sc_data.obs[celltype_col].values,
                    columns=sc_data.var.index
                )
            else:
                expr = pd.DataFrame(
                    sc_data.X,
                    index=sc_data.obs[celltype_col].values,
                    columns=sc_data.var.index
                )
            expr.index.name = 'celltype_temp'
            expr = expr.reset_index()
            # 此时 expr 有 celltype_temp 列 + 基因列
            sc_data = expr
        elif '.txt' in sc_data or '.csv' in sc_data:
            sc_data = pd.read_csv(sc_data, index_col=0, sep=None, engine='python')
            sc_data.dropna(inplace=True)
            if celltype_col not in sc_data.columns:
                sc_data[celltype_col] = sc_data.index.astype(str)
        else:
            raise Exception(f"Unsupported file format: {sc_data}")

    elif isinstance(sc_data, anndata.AnnData):
        if not isinstance(sc_data.X, np.ndarray):
            sc_data.X = sc_data.X.toarray()
        if celltype_col not in sc_data.obs.columns:
            for candidate in ['celltype', 'cell_type', 'CellType']:
                if candidate in sc_data.obs.columns:
                    celltype_col = candidate
                    break
        sc_data = pd.DataFrame(
            sc_data.X,
            index=sc_data.obs[celltype_col].values,
            columns=sc_data.var.index
        )
        sc_data.index.name = 'celltype_temp'
        sc_data = sc_data.reset_index()
        sc_data[celltype_col] = sc_data['celltype_temp']
        sc_data.drop(columns=['celltype_temp'], errors='ignore', inplace=True)

    elif isinstance(sc_data, pd.DataFrame):
        sc_data = sc_data.copy()
        sc_data.dropna(inplace=True)
        # ★★★ 关键修复：只在确实没有 celltype 列时才从 index 推断 ★★★
        if celltype_col in sc_data.columns:
            print(f'[INFO] Using existing column "{celltype_col}" as cell type annotation.')
            # 已经是正确格式，什么都不做
        else:
            print(f'[WARN] No "{celltype_col}" column found, using DataFrame index as cell type.')
            sc_data[celltype_col] = sc_data.index.astype(str)
        sc_data.index = range(len(sc_data))

    else:
        raise Exception("Please check the format of single-cell data!")

    print(f'[INFO] Data shape after loading: {sc_data.shape}')

    # ==================== 按细胞类型分组 ====================
    genename = [c for c in sc_data.columns if c != celltype_col]
    celltype_groups = sc_data.groupby(celltype_col).groups
    num_celltype = len(celltype_groups)

    print(f'\n{"=" * 60}')
    print(f'[INFO] Found {num_celltype} cell types:')
    for ct, indices in sorted(celltype_groups.items(), key=lambda x: -len(x[1])):
        print(f'  {ct:30s}: {len(indices):>5d} cells')
    print(f'{"=" * 60}\n')

    # 检查：如果细胞类型数 == 细胞总数（每个细胞一个类型），报错提醒
    total_cells_loaded = len(sc_data)
    if num_celltype == total_cells_loaded:
        print(f'[ERROR] Each cell has its own "cell type" ({num_celltype} types for {total_cells_loaded} cells).')
        print(f'[ERROR] This means celltype_col is NOT a proper cell type annotation.')
        print(f'[ERROR] Please check your sc_meta and pass the correct celltype_col name.')
        print(f'[ERROR] Available columns: {sc_data.columns.tolist()}')
        raise ValueError("celltype_col does not contain proper cell type annotations. "
                         "Each cell got its own type (likely barcode IDs).")

    # 提取纯表达矩阵（去掉 celltype 列）
    expr_matrix = sc_data[genename].values.astype(np.float32)
    celltype_names = list(celltype_groups.keys())
    for key in celltype_groups:
        celltype_groups[key] = np.array(celltype_groups[key])

    print(f'[INFO] Expression matrix: {expr_matrix.shape} (cells × genes)')

    if random_state is not None:
        np.random.seed(random_state)

    # ==================== 基线比例 ====================
    total_cells = sum(len(v) for v in celltype_groups.values())
    baseline_props = {ct: len(celltype_groups[ct]) / total_cells
                      for ct in celltype_names}

    print(f'\n{"=" * 50}')
    print(f'Baseline proportions (from scRNA-seq):')
    for ct, p in sorted(baseline_props.items(), key=lambda x: -x[1]):
        print(f'  {ct:25s}: {p:.4f} ({len(celltype_groups[ct])} cells)')
    print(f'{"=" * 50}\n')

    # ==================== 场景混合 ====================
    if scenario_mode and d_prior is None:
        print('[SCENARIO MODE] Generating structural scenarios...')
        scenarios = _auto_scenarios_from_data(
            celltype_names, baseline_props,
            n_scenarios=n_scenarios or 7,
            random_state=random_state
        )

        total_w = sum(s['weight'] for s in scenarios.values())
        for s in scenarios.values():
            s['weight'] /= total_w

        print(f'  {len(scenarios)} scenarios:')
        for name, info in scenarios.items():
            print(f'    {name:25s}: weight={info["weight"]:.2f}')

        scenario_names = list(scenarios.keys())
        weights = np.array([scenarios[n]['weight'] for n in scenario_names])
        counts = np.random.multinomial(samplenum, weights)

        all_prop = []
        for name, count in zip(scenario_names, counts):
            if count == 0:
                continue
            prior = scenarios[name]['prior']
            noisy = prior * np.random.uniform(0.9, 1.1, size=len(prior))
            noisy = np.maximum(noisy, 0.01)
            prop_i = np.random.dirichlet(noisy, count)
            prop_i = prop_i / prop_i.sum(axis=1).reshape(-1, 1)
            all_prop.append(prop_i)

        prop = np.vstack(all_prop)
        idx = np.random.permutation(len(prop))
        prop = prop[idx]
        print(f'  Total: {len(prop)} samples\n')

    elif d_prior is not None:
        print('Using provided d_prior (single mode)')
        assert len(d_prior) == num_celltype
        prop = np.random.dirichlet(d_prior, samplenum)
        prop = prop / np.sum(prop, axis=1).reshape(-1, 1)

    else:
        print('Random mode')
        prop = np.random.dirichlet(np.ones(num_celltype), samplenum)
        prop = prop / np.sum(prop, axis=1).reshape(-1, 1)

    # ==================== Sparse ====================
    if sparse:
        print(f'Sparse mode ON (prob={sparse_prob})')
        n_sparse = int(prop.shape[0] * sparse_prob)
        for i in range(n_sparse):
            n_zero = max(1, int(prop.shape[1] * sparse_prob))
            indices = np.random.choice(prop.shape[1], replace=False, size=n_zero)
            prop[i, indices] = 0
        prop = prop / np.sum(prop, axis=1).reshape(-1, 1)

    # ==================== Rare ====================
    if rare:
        print(f'Rare mode ON (percentage={rare_percentage})')
        np.random.seed(random_state if random_state else 0)
        n_rare = max(1, int(prop.shape[1] * rare_percentage))
        indices = np.random.choice(prop.shape[1], replace=False, size=n_rare)
        prop = prop / np.sum(prop, axis=1).reshape(-1, 1)
        n_rare_samples = int(0.5 * prop.shape[0]) + int(rare_percentage * 0.5 * prop.shape[0])
        for i in range(n_rare_samples):
            prop[i, indices] = np.random.uniform(0, 0.03, len(indices))
            buf = prop[i, indices].copy()
            prop[i, indices] = 0
            prop[i] = (1 - np.sum(buf)) * prop[i] / (np.sum(prop[i]) + 1e-8)
            prop[i, indices] = buf

    # ==================== 精确化 ====================
    cell_num = np.floor(n * prop)
    prop = cell_num / np.sum(cell_num, axis=1).reshape(-1, 1)

    # ==================== 采样 ====================
    sample = np.zeros((prop.shape[0], expr_matrix.shape[1]), dtype=np.float32)
    print('Sampling cells to compose pseudo-bulk data...')
    for i, sample_prop in enumerate(tqdm(cell_num)):
        for j, cellname in enumerate(celltype_names):
            size_j = int(sample_prop[j])
            if size_j > 0:
                select_index = choice(celltype_groups[cellname],
                                      size=size_j, replace=True)
                sample[i] += expr_matrix[select_index].sum(axis=0)

    prop_df = pd.DataFrame(prop, columns=celltype_names)
    simudata = anndata.AnnData(
        X=sample,
        obs=prop_df,
        var=pd.DataFrame(index=genename)
    )
    print('Sampling is done')

    if outname is not None:
        save_path = outname if outname.endswith('.h5ad') else outname + '.h5ad'
        simudata.write_h5ad(save_path)
        print(f'[INFO] Saved to {save_path}')

    return simudata


def generate_simulated_data_tape_style(
        sc_data, outname=None,
        n=500, samplenum=5000,
        random_state=None,
        celltype_col='celltype',
        use_d_prior=False,
        d_prior_scale=5.0,
        sparse=False,
        sparse_prob=0.3,
        # ★★★ 新增：改进的 rare 参数 ★★★
        rare=False,
        rare_percentage=0.4,  # 选多少比例的类型作为"稀有"
        rare_max_frac=0.03,  # 稀有类型的最大比例
        rare_sample_frac=0.5  # 多少比例的模拟样本受此影响
):
    if random_state is not None:
        np.random.seed(random_state)

    # ===== 数据加载 =====
    if isinstance(sc_data, pd.DataFrame):
        sc_df = sc_data.copy()
        sc_df.index = range(len(sc_df))
    else:
        raise ValueError("Pass DataFrame with celltype column")

    genename = [c for c in sc_df.columns if c != celltype_col]
    celltype_groups = sc_df.groupby(celltype_col).groups
    num_celltype = len(celltype_groups)

    for key in celltype_groups:
        celltype_groups[key] = np.array(celltype_groups[key])

    expr_matrix = sc_df[genename].values.astype(np.float32)
    celltype_names = list(celltype_groups.keys())

    # ===== 比例生成 =====
    if use_d_prior:
        total_cells = sum(len(v) for v in celltype_groups.values())
        baseline_props = np.array([
            len(celltype_groups[ct]) / total_cells
            for ct in celltype_names
        ])
        d_prior = baseline_props * d_prior_scale
        prop = np.random.dirichlet(d_prior, samplenum)
        print(f'[INFO] Using d_prior from scRNA-seq (scale={d_prior_scale})')
    else:
        prop = np.random.dirichlet(np.ones(num_celltype), samplenum)
        print(f'[INFO] Using uniform Dirichlet (no prior)')

    prop = prop / prop.sum(axis=1).reshape(-1, 1)

    # ===== 稀疏（可选）=====
    if sparse:
        n_sparse = int(prop.shape[0] * sparse_prob)
        for i in range(n_sparse):
            n_zero = max(1, int(prop.shape[1] * sparse_prob))
            indices = np.random.choice(prop.shape[1], replace=False, size=n_zero)
            prop[i, indices] = 0
        prop = prop / prop.sum(axis=1).reshape(-1, 1)

    # ===== ★★★ 改进版 rare ★★★ =====
    if rare:
        print(f'[INFO] Rare mode: forcing {int(rare_percentage * 100)}% of cell types '
              f'to ≤{rare_max_frac} in {int(rare_sample_frac * 100)}% of samples')

        # 选择要压制的细胞类型（按 scRNA-seq 中的真实频率排序，压低本来稀有的）
        total_cells = sum(len(v) for v in celltype_groups.values())
        type_freq = np.array([len(celltype_groups[ct]) / total_cells for ct in celltype_names])
        sorted_idx = np.argsort(type_freq)  # 频率从低到高

        n_rare = max(1, int(num_celltype * rare_percentage))
        rare_indices = sorted_idx[:n_rare]  # 选真实频率最低的类型

        print(f'  Rare types selected: {[celltype_names[i] for i in rare_indices]}')

        n_rare_samples = int(samplenum * rare_sample_frac)

        for i in range(n_rare_samples):
            # 把选中的类型压到 rare_max_frac 以下
            current_sum = prop[i, rare_indices].sum()
            if current_sum > rare_max_frac:
                # 按比例压缩
                prop[i, rare_indices] = prop[i, rare_indices] * (rare_max_frac / current_sum)

            # 补偿给其他类型
            remaining = 1.0 - prop[i].sum()
            non_rare_idx = [j for j in range(num_celltype) if j not in rare_indices]
            if len(non_rare_idx) > 0 and remaining > 0:
                prop[i, non_rare_idx] = prop[i, non_rare_idx] + remaining / len(non_rare_idx)

        prop = prop / prop.sum(axis=1).reshape(-1, 1)

    # ===== 细胞采样 =====
    cell_num = np.floor(n * prop)
    sample = np.zeros((prop.shape[0], expr_matrix.shape[1]), dtype=np.float32)

    for i in tqdm(range(prop.shape[0]), desc='Sampling'):
        for j, ct in enumerate(celltype_names):
            size_j = int(cell_num[i, j])
            if size_j > 0:
                idx = choice(celltype_groups[ct], size=size_j, replace=True)
                sample[i] += expr_matrix[idx].sum(axis=0)

    prop_df = pd.DataFrame(prop, columns=celltype_names)
    simudata = anndata.AnnData(
        X=sample,
        obs=prop_df,
        var=pd.DataFrame(index=genename)
    )

    if outname:
        simudata.write_h5ad(outname + '.h5ad')

    return simudata