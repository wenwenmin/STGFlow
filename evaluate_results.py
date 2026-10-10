"""
评估预测结果与原始数据的相似度
计算 PCC (皮尔逊相关系数) 和 SSIM (结构相似性指数)
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
from skimage.metrics import structural_similarity as ssim


def calculate_pcc_per_sample(pred, gt):
    """
    计算每个样本的 PCC

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)

    Returns:
        每个样本的 PCC 值
    """
    n_samples = pred.shape[0]
    pcc_per_sample = []

    for i in range(n_samples):
        # 确保至少有两个基因点才能计算相关系数
        if len(pred[i]) < 2 or len(gt[i]) < 2:
            pcc_per_sample.append(0.0)
        else:
            pcc, _ = pearsonr(pred[i], gt[i])
            pcc_per_sample.append(pcc)

    return np.array(pcc_per_sample)


def calculate_pcc_per_gene(pred, gt):
    """
    计算每个基因的 PCC

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)

    Returns:
        每个基因的 PCC 值
    """
    n_genes = pred.shape[1]
    pcc_per_gene = []

    for j in range(n_genes):
        # 确保至少有两个样本点才能计算相关系数
        if len(pred[:, j]) < 2 or len(gt[:, j]) < 2:
            pcc_per_gene.append(0.0)
        else:
            pcc, _ = pearsonr(pred[:, j], gt[:, j])
            pcc_per_gene.append(pcc)

    return np.array(pcc_per_gene)


def calculate_overall_pcc(pred, gt):
    """
    计算整体的 PCC（所有数据点拉平成一维）

    Args:
        pred: 预测数据
        gt: 原始数据

    Returns:
        整体的 PCC 值
    """
    pcc, _ = pearsonr(pred.flatten(), gt.flatten())
    return pcc


def calculate_rmse_per_sample(pred, gt):
    """
    计算每个样本的 RMSE

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)

    Returns:
        每个样本的 RMSE 值
    """
    n_samples = pred.shape[0]
    rmse_per_sample = []

    for i in range(n_samples):
        mse = np.mean((pred[i] - gt[i]) ** 2)
        rmse = np.sqrt(mse)
        rmse_per_sample.append(rmse)

    return np.array(rmse_per_sample)


def calculate_rmse_per_gene(pred, gt):
    """
    计算每个基因的 RMSE

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)

    Returns:
        每个基因的 RMSE 值
    """
    n_genes = pred.shape[1]
    rmse_per_gene = []

    for j in range(n_genes):
        mse = np.mean((pred[:, j] - gt[:, j]) ** 2)
        rmse = np.sqrt(mse)
        rmse_per_gene.append(rmse)

    return np.array(rmse_per_gene)


def calculate_overall_rmse(pred, gt):
    """
    计算整体的 RMSE（所有数据点拉平原一维）

    Args:
        pred: 预测数据
        gt: 原始数据

    Returns:
        整体的 RMSE 值
    """
    mse = np.mean((pred.flatten() - gt.flatten()) ** 2)
    return np.sqrt(mse)


def calculate_js_per_sample(pred, gt, base=2):
    """
    计算每个样本的 Jensen-Shannon 散度

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)
        base: 对数底数，2 为比特，e 为自然对数

    Returns:
        每个样本的 JS 散度值（越接近 0 越好）
    """
    n_samples = pred.shape[0]
    js_per_sample = []

    for i in range(n_samples):
        pred_row = pred[i]
        gt_row = gt[i]

        # 将数据转换为概率分布（归一化）
        # 使用 softmax 风格的归一化确保非负且和为 1
        pred_prob = np.abs(pred_row) / (np.abs(pred_row).sum() + 1e-10)
        gt_prob = np.abs(gt_row) / (np.abs(gt_row).sum() + 1e-10)

        # 计算 JS 散度
        js_dist = jensenshannon(pred_prob, gt_prob, base=base)
        js_per_sample.append(js_dist)

    return np.array(js_per_sample)


def calculate_js_per_gene(pred, gt, base=2):
    """
    计算每个基因的 Jensen-Shannon 散度

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)
        base: 对数底数，2 为比特，e 为自然对数

    Returns:
        每个基因的 JS 散度值（越接近 0 越好）
    """
    n_genes = pred.shape[1]
    js_per_gene = []

    for j in range(n_genes):
        pred_col = pred[:, j]
        gt_col = gt[:, j]

        # 将数据转换为概率分布（归一化）
        pred_prob = np.abs(pred_col) / (np.abs(pred_col).sum() + 1e-10)
        gt_prob = np.abs(gt_col) / (np.abs(gt_col).sum() + 1e-10)

        # 计算 JS 散度
        js_dist = jensenshannon(pred_prob, gt_prob, base=base)
        js_per_gene.append(js_dist)

    return np.array(js_per_gene)


def calculate_overall_js(pred, gt, base=2):
    """
    计算整体的 Jensen-Shannon 散度

    Args:
        pred: 预测数据
        gt: 原始数据
        base: 对数底数，2 为比特，e 为自然对数

    Returns:
        整体的 JS 散度值（越接近 0 越好）
    """
    # 将数据转换为概率分布
    pred_prob = np.abs(pred.flatten()) / (np.abs(pred.flatten()).sum() + 1e-10)
    gt_prob = np.abs(gt.flatten()) / (np.abs(gt.flatten()).sum() + 1e-10)

    js_dist = jensenshannon(pred_prob, gt_prob, base=base)
    return js_dist


def calculate_ssim_per_sample(pred, gt):
    """
    计算每个样本的 SSIM

    Args:
        pred: 预测数据 (n_samples, n_features)
        gt: 原始数据 (n_samples, n_features)

    Returns:
        每个样本的 SSIM 值
    """
    n_samples = pred.shape[0]
    ssim_per_sample = []

    for i in range(n_samples):
        pred_row = pred[i]
        gt_row = gt[i]

        # 计算数据范围
        vmin = min(pred_row.min(), gt_row.min())
        vmax = max(pred_row.max(), gt_row.max())
        data_range = vmax - vmin if vmax > vmin else 1.0

        n_features = len(pred_row)

        # 如果特征数大于等于7，直接使用1D SSIM
        if n_features >= 7:
            win_size = min(7, n_features if n_features % 2 == 1 else n_features - 1)
            ssim_val = ssim(pred_row, gt_row, data_range=data_range, win_size=win_size)
        else:
            # 特征数小于7时，使用2D reshape 或自定义计算
            # 将1D向量reshape为多行多列的2D形式
            cols = min(7, n_features)
            rows = (n_features + cols - 1) // cols
            # padding to make it at least 7x7
            if rows < 7 or cols < 7:
                rows = max(rows, 7)
                cols = max(cols, 7)

            # 创建2D数组（带padding）
            pred_2d = np.zeros((rows, cols))
            gt_2d = np.zeros((rows, cols))

            pred_2d[:n_features] = pred_row.reshape(1, -1)[:, :cols] if n_features >= cols else np.pad(pred_row, (0, cols - n_features))
            gt_2d[:n_features] = gt_row.reshape(1, -1)[:, :cols] if n_features >= cols else np.pad(gt_row, (0, cols - n_features))

            # 使用2D SSIM
            win_size = min(7, min(rows, cols))
            if win_size % 2 == 0:
                win_size -= 1
            win_size = max(3, win_size)

            ssim_val = ssim(pred_2d, gt_2d, data_range=data_range, win_size=win_size)

        ssim_per_sample.append(ssim_val)

    return np.array(ssim_per_sample)


def calculate_overall_ssim(pred, gt):
    """
    计算整体的 SSIM

    Args:
        pred: 预测数据
        gt: 原始数据

    Returns:
        整体的 SSIM 值
    """
    # 将整个矩阵转为 2D 图像形式
    # SSIM 要求 win_size >= 3 且为奇数
    min_side = min(pred.shape[0], pred.shape[1])
    
    # 根据图像大小动态选择窗口大小
    if min_side >= 7:
        win_size = 7
    elif min_side >= 5:
        win_size = 5
    elif min_side >= 3:
        win_size = 3
    else:
        win_size = min_side if min_side % 2 == 1 else min_side - 1
        if win_size < 3:
            # 太小无法计算，使用元素级比较作为替代
            return np.corrcoef(pred.flatten(), gt.flatten())[0, 1]
    
    data_range = pred.max() - pred.min() if pred.max() != pred.min() else 1.0
    return ssim(pred, gt, data_range=data_range, win_size=win_size)


def evaluate_predictions(pred_path, gt_path):
    """
    评估预测结果

    Args:
        pred_path: 预测结果 CSV 文件路径
        gt_path: 原始数据 CSV 文件路径

    Returns:
        评估指标字典
    """
    print("=" * 60)
    print("正在加载数据...")
    print(f"预测文件: {pred_path}")
    print(f"原始文件: {gt_path}")

    # 读取 CSV 文件
    pred_df = pd.read_csv(pred_path, index_col=0)
    gt_df = pd.read_csv(gt_path, index_col=0)

    print(f"预测数据形状: {pred_df.shape}")
    print(f"原始数据形状: {gt_df.shape}")

    # 转换为 numpy 数组
    pred = pred_df.values
    gt = gt_df.values

    print("\n" + "=" * 60)
    print("开始计算评估指标...")
    print("=" * 60)

    # 计算整体 PCC
    overall_pcc = calculate_overall_pcc(pred, gt)
    print(f"\n整体 PCC (所有数据点): {overall_pcc:.6f}")

    # 计算整体 RMSE
    overall_rmse = calculate_overall_rmse(pred, gt)
    print(f"整体 RMSE (所有数据点): {overall_rmse:.6f}")

    # 计算每个样本的 PCC
    pcc_per_sample = calculate_pcc_per_sample(pred, gt)
    print(f"样本级 PCC - 均值: {pcc_per_sample.mean():.6f}, 标准差: {pcc_per_sample.std():.6f}")
    print(f"样本级 PCC - 最小值: {pcc_per_sample.min():.6f}, 最大值: {pcc_per_sample.max():.6f}")

    # 计算每个基因的 PCC
    pcc_per_gene = calculate_pcc_per_gene(pred, gt)
    print(f"基因级 PCC - 均值: {pcc_per_gene.mean():.6f}, 标准差: {pcc_per_gene.std():.6f}")
    print(f"基因级 PCC - 最小值: {pcc_per_gene.min():.6f}, 最大值: {pcc_per_gene.max():.6f}")

    print("\n" + "-" * 60)

    # 计算每个样本的 RMSE
    rmse_per_sample = calculate_rmse_per_sample(pred, gt)
    print(f"样本级 RMSE - 均值: {rmse_per_sample.mean():.6f}, 标准差: {rmse_per_sample.std():.6f}")
    print(f"样本级 RMSE - 最小值: {rmse_per_sample.min():.6f}, 最大值: {rmse_per_sample.max():.6f}")

    # 计算每个基因的 RMSE
    rmse_per_gene = calculate_rmse_per_gene(pred, gt)
    print(f"基因级 RMSE - 均值: {rmse_per_gene.mean():.6f}, 标准差: {rmse_per_gene.std():.6f}")
    print(f"基因级 RMSE - 最小值: {rmse_per_gene.min():.6f}, 最大值: {rmse_per_gene.max():.6f}")

    print("\n" + "-" * 60)

    # 计算整体 JS
    overall_js = calculate_overall_js(pred, gt)
    print(f"\n整体 JS 散度 (所有数据点): {overall_js:.6f}")

    # 计算每个样本的 JS
    js_per_sample = calculate_js_per_sample(pred, gt)
    print(f"样本级 JS - 均值: {js_per_sample.mean():.6f}, 标准差: {js_per_sample.std():.6f}")
    print(f"样本级 JS - 最小值: {js_per_sample.min():.6f}, 最大值: {js_per_sample.max():.6f}")

    # 计算每个基因的 JS
    js_per_gene = calculate_js_per_gene(pred, gt)
    print(f"基因级 JS - 均值: {js_per_gene.mean():.6f}, 标准差: {js_per_gene.std():.6f}")
    print(f"基因级 JS - 最小值: {js_per_gene.min():.6f}, 最大值: {js_per_gene.max():.6f}")

    print("\n" + "-" * 60)

    # 计算整体 SSIM（无论数据大小都计算）
    overall_ssim = calculate_overall_ssim(pred, gt)
    print(f"\n整体 SSIM: {overall_ssim:.6f}")

    # 计算每个样本的 SSIM
    ssim_per_sample = calculate_ssim_per_sample(pred, gt)
    print(f"样本级 SSIM - 均值: {ssim_per_sample.mean():.6f}, 标准差: {ssim_per_sample.std():.6f}")
    print(f"样本级 SSIM - 最小值: {ssim_per_sample.min():.6f}, 最大值: {ssim_per_sample.max():.6f}")

    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)

    # 返回结果字典
    results = {
        'overall_pcc': overall_pcc,
        'overall_rmse': overall_rmse,
        'pcc_per_sample_mean': pcc_per_sample.mean(),
        'pcc_per_sample_std': pcc_per_sample.std(),
        'pcc_per_sample_min': pcc_per_sample.min(),
        'pcc_per_sample_max': pcc_per_sample.max(),
        'pcc_per_gene_mean': pcc_per_gene.mean(),
        'pcc_per_gene_std': pcc_per_gene.std(),
        'pcc_per_gene_min': pcc_per_gene.min(),
        'pcc_per_gene_max': pcc_per_gene.max(),
        'rmse_per_sample_mean': rmse_per_sample.mean(),
        'rmse_per_sample_std': rmse_per_sample.std(),
        'rmse_per_sample_min': rmse_per_sample.min(),
        'rmse_per_sample_max': rmse_per_sample.max(),
        'rmse_per_gene_mean': rmse_per_gene.mean(),
        'rmse_per_gene_std': rmse_per_gene.std(),
        'rmse_per_gene_min': rmse_per_gene.min(),
        'rmse_per_gene_max': rmse_per_gene.max(),
        'overall_js': overall_js,
        'js_per_sample_mean': js_per_sample.mean(),
        'js_per_sample_std': js_per_sample.std(),
        'js_per_sample_min': js_per_sample.min(),
        'js_per_sample_max': js_per_sample.max(),
        'js_per_gene_mean': js_per_gene.mean(),
        'js_per_gene_std': js_per_gene.std(),
        'js_per_gene_min': js_per_gene.min(),
        'js_per_gene_max': js_per_gene.max(),
        'overall_ssim': overall_ssim,
        'ssim_per_sample_mean': ssim_per_sample.mean(),
        'ssim_per_sample_std': ssim_per_sample.std(),
        'ssim_per_sample_min': ssim_per_sample.min(),
        'ssim_per_sample_max': ssim_per_sample.max(),
    }

    return results


if __name__ == "__main__":
    import os

    # 设置数据路径
    data_name = "dataset-15"  # 可以修改为其他数据集名称
    pred_path = f"result/{data_name}/STGFlow_prediction.csv"
    gt_path = f"result/{data_name}/original.csv"

    # 检查文件是否存在
    if not os.path.exists(pred_path):
        print(f"错误: 预测文件不存在 - {pred_path}")
    elif not os.path.exists(gt_path):
        print(f"错误: 原始文件不存在 - {gt_path}")
    else:
        # 运行评估
        results = evaluate_predictions(pred_path, gt_path)
