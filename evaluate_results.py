

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
from skimage.metrics import structural_similarity as ssim


def calculate_pcc_per_sample(pred, gt):

    n_samples = pred.shape[0]
    pcc_per_sample = []

    for i in range(n_samples):

        if len(pred[i]) < 2 or len(gt[i]) < 2:
            pcc_per_sample.append(0.0)
        else:
            pcc, _ = pearsonr(pred[i], gt[i])
            pcc_per_sample.append(pcc)

    return np.array(pcc_per_sample)


def calculate_pcc_per_gene(pred, gt):

    n_genes = pred.shape[1]
    pcc_per_gene = []

    for j in range(n_genes):

        if len(pred[:, j]) < 2 or len(gt[:, j]) < 2:
            pcc_per_gene.append(0.0)
        else:
            pcc, _ = pearsonr(pred[:, j], gt[:, j])
            pcc_per_gene.append(pcc)

    return np.array(pcc_per_gene)


def calculate_overall_pcc(pred, gt):

    pcc, _ = pearsonr(pred.flatten(), gt.flatten())
    return pcc


def calculate_rmse_per_sample(pred, gt):

    n_samples = pred.shape[0]
    rmse_per_sample = []

    for i in range(n_samples):
        mse = np.mean((pred[i] - gt[i]) ** 2)
        rmse = np.sqrt(mse)
        rmse_per_sample.append(rmse)

    return np.array(rmse_per_sample)


def calculate_rmse_per_gene(pred, gt):

    n_genes = pred.shape[1]
    rmse_per_gene = []

    for j in range(n_genes):
        mse = np.mean((pred[:, j] - gt[:, j]) ** 2)
        rmse = np.sqrt(mse)
        rmse_per_gene.append(rmse)

    return np.array(rmse_per_gene)


def calculate_overall_rmse(pred, gt):

    mse = np.mean((pred.flatten() - gt.flatten()) ** 2)
    return np.sqrt(mse)


def calculate_js_per_sample(pred, gt, base=2):

    n_samples = pred.shape[0]
    js_per_sample = []

    for i in range(n_samples):
        pred_row = pred[i]
        gt_row = gt[i]


        pred_prob = np.abs(pred_row) / (np.abs(pred_row).sum() + 1e-10)
        gt_prob = np.abs(gt_row) / (np.abs(gt_row).sum() + 1e-10)
        js_dist = jensenshannon(pred_prob, gt_prob, base=base)
        js_per_sample.append(js_dist)

    return np.array(js_per_sample)


def calculate_js_per_gene(pred, gt, base=2):

    n_genes = pred.shape[1]
    js_per_gene = []

    for j in range(n_genes):
        pred_col = pred[:, j]
        gt_col = gt[:, j]


        pred_prob = np.abs(pred_col) / (np.abs(pred_col).sum() + 1e-10)
        gt_prob = np.abs(gt_col) / (np.abs(gt_col).sum() + 1e-10)

        js_dist = jensenshannon(pred_prob, gt_prob, base=base)
        js_per_gene.append(js_dist)

    return np.array(js_per_gene)


def calculate_overall_js(pred, gt, base=2):

    pred_prob = np.abs(pred.flatten()) / (np.abs(pred.flatten()).sum() + 1e-10)
    gt_prob = np.abs(gt.flatten()) / (np.abs(gt.flatten()).sum() + 1e-10)

    js_dist = jensenshannon(pred_prob, gt_prob, base=base)
    return js_dist


def calculate_ssim_per_sample(pred, gt):

    n_samples = pred.shape[0]
    ssim_per_sample = []

    for i in range(n_samples):
        pred_row = pred[i]
        gt_row = gt[i]


        vmin = min(pred_row.min(), gt_row.min())
        vmax = max(pred_row.max(), gt_row.max())
        data_range = vmax - vmin if vmax > vmin else 1.0

        n_features = len(pred_row)

        if n_features >= 7:
            win_size = min(7, n_features if n_features % 2 == 1 else n_features - 1)
            ssim_val = ssim(pred_row, gt_row, data_range=data_range, win_size=win_size)
        else:

            cols = min(7, n_features)
            rows = (n_features + cols - 1) // cols

            if rows < 7 or cols < 7:
                rows = max(rows, 7)
                cols = max(cols, 7)

            pred_2d = np.zeros((rows, cols))
            gt_2d = np.zeros((rows, cols))

            pred_2d[:n_features] = pred_row.reshape(1, -1)[:, :cols] if n_features >= cols else np.pad(pred_row, (0, cols - n_features))
            gt_2d[:n_features] = gt_row.reshape(1, -1)[:, :cols] if n_features >= cols else np.pad(gt_row, (0, cols - n_features))


            win_size = min(7, min(rows, cols))
            if win_size % 2 == 0:
                win_size -= 1
            win_size = max(3, win_size)

            ssim_val = ssim(pred_2d, gt_2d, data_range=data_range, win_size=win_size)

        ssim_per_sample.append(ssim_val)

    return np.array(ssim_per_sample)


def calculate_overall_ssim(pred, gt):

    min_side = min(pred.shape[0], pred.shape[1])
    

    if min_side >= 7:
        win_size = 7
    elif min_side >= 5:
        win_size = 5
    elif min_side >= 3:
        win_size = 3
    else:
        win_size = min_side if min_side % 2 == 1 else min_side - 1
        if win_size < 3:

            return np.corrcoef(pred.flatten(), gt.flatten())[0, 1]
    
    data_range = pred.max() - pred.min() if pred.max() != pred.min() else 1.0
    return ssim(pred, gt, data_range=data_range, win_size=win_size)


