

import numpy as np
import pandas as pd
import os
import pickle
import torch
import argparse
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import KFold
import yaml

from model.diff_model import DiT_diff
from model.diff_scheduler import NoiseScheduler
from model.sample import sample_diff
from preprocess.utils import seed_everything
from preprocess.data import ConditionalDiffusionDataset, MaskedDataset, collate_with_condition
from torch.utils.data import DataLoader
from evaluate_results import calculate_overall_pcc, calculate_overall_rmse


def calculate_ssim(gt, pred):
    gt = np.nan_to_num(gt)
    pred = np.nan_to_num(pred)
    mean_gt = np.mean(gt)
    mean_pred = np.mean(pred)
    var_gt = np.var(gt)
    var_pred = np.var(pred)
    cova = np.cov(gt.flatten(), pred.flatten())[0][1]
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2
    ssim_val = (2 * mean_gt * mean_pred + C1) * (2 * cova + C2) / (
        (mean_gt**2 + mean_pred**2 + C1) * (var_gt + var_pred + C2)
    )
    return ssim_val


def calculate_js_divergence(pred, gt):
    js_scores = []
    for i in range(gt.shape[1]):
        g = gt[:, i]
        p = pred[:, i]
        g_norm = g / (g.sum() + 1e-8)
        p_norm = p / (p.sum() + 1e-8)
        js = jensenshannon(g_norm, p_norm)
        js_scores.append(js)
    return np.mean(js_scores)


def build_model_args_from_yaml(yaml_path):

    with open(yaml_path, 'r') as f:
        hyper = yaml.safe_load(f)


    model_kwargs = {
        'st_input_size': hyper.get('st_input_size'),
        'condi_input_size': hyper.get('condi_input_size'),
        'hidden_size': hyper.get('hidden_size', 256),
        'depth': hyper.get('depth', 12),
        'num_heads': hyper.get('head', 16),
        'classes': 6,
        'mlp_ratio': 4.0,
        'pca_dim': hyper.get('pca_dim', 200),
        'dit_type': hyper.get('dit_type', 'dit'),
        'gene_num': hyper.get('gene_num'),
    }
    eval_kwargs = {
        'device': hyper.get('device', 'cuda:0'),
        'batch_size': hyper.get('batch_size', 128),
        'diffusion_step': hyper.get('diffusion_step', 10),
        'gene_mask_ratio': hyper.get('gene_mask_ratio', 0.3),
        'early_stop_pcc': hyper.get('early_stop_pcc', False),
        'patience': hyper.get('patience', 5),
        'pcc_threshold': hyper.get('pcc_threshold'),
        'omega': 0.9,
    }
    return model_kwargs, eval_kwargs


def evaluate_single_fold(model, test_dataset, sc_data, device, batch_size,
                         diffusion_step, early_stop_pcc, patience, pcc_threshold, omega):

    test_dataloader = DataLoader(test_dataset, batch_size=batch_size,
                                 shuffle=False, collate_fn=collate_with_condition)

    noise_scheduler = NoiseScheduler(num_timesteps=diffusion_step, beta_schedule='cosine')
    model.eval()

    with torch.no_grad():
        test_gt = torch.stack([item[0] for item in test_dataset])
        test_sc = sc_data.float()

        prediction = sample_diff(
            model,
            device=device,
            dataloader=test_dataloader,
            noise_scheduler=noise_scheduler,
            gt=test_gt,
            sc=test_sc,
            num_step=diffusion_step,
            sample_shape=(test_gt.shape[0], test_gt.shape[1]),
            is_condi=True,
            sample_intermediate=diffusion_step,
            model_pred_type='x_pred',
            is_classifier_guidance=False,
            omega=omega,
            early_stop_pcc=early_stop_pcc,
            patience=patience,
            pcc_threshold=pcc_threshold,
        )

    prediction = prediction.T   # (n_genes, n_spots) -> (n_spots, n_genes)
    ground_truth = test_gt.numpy().T
    return prediction, ground_truth


def compute_fold_metrics(prediction, ground_truth):

    pred_clip = np.clip(prediction, a_min=1e-8, a_max=None)
    gt_clip   = np.clip(ground_truth, a_min=1e-8, a_max=None)

    fold_pcc  = calculate_overall_pcc(pred_clip, gt_clip)
    fold_rmse = calculate_overall_rmse(pred_clip, gt_clip)
    fold_ssim = calculate_ssim(pred_clip, gt_clip)

    js_scores = []
    for i in range(gt_clip.shape[1]):
        g = gt_clip[:, i]
        p = pred_clip[:, i]
        g_norm = g / (g.sum() + 1e-8)
        p_norm = p / (p.sum() + 1e-8)
        js = jensenshannon(g_norm, p_norm)
        js_scores.append(js)
    fold_js = np.mean(js_scores)

    return {
        'PCC': fold_pcc,
        'RMSE': fold_rmse,
        'SSIM': fold_ssim,
        'JS': fold_js,
    }



parser = argparse.ArgumentParser(description='evaluate_10fold.py')
parser.add_argument("--sc_data", type=str, default='_sc.h5ad')
parser.add_argument("--st_data", type=str, default='_st.h5ad')
parser.add_argument("--document", type=str, default='dataset-FISH')
parser.add_argument("--device", type=str, default='cuda:0')
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--hidden_size", type=int, default=256)
parser.add_argument("--epoch", type=int, default=2000)
parser.add_argument("--diffusion_step", type=int, default=10)
parser.add_argument("--learning_rate", type=float, default=1e-3)
parser.add_argument("--depth", type=int, default=12)
parser.add_argument("--noise_std", type=float, default=1.0)
parser.add_argument("--pca_dim", type=int, default=200)
parser.add_argument("--head", type=int, default=16)
parser.add_argument("--dit_type", type=str, default='dit', choices=['dit', 'cross_dit'])
parser.add_argument("--gene_mask_ratio", type=float, default=0.3)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--warmup_epochs", type=int, default=5)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--early_stop_pcc", action='store_true')
parser.add_argument("--patience", type=int, default=5)
parser.add_argument("--pcc_threshold", type=float, default=None)
parser.add_argument("--use_10fold_cv", action='store_false')
parser.add_argument("--n_folds", type=int, default=10)
parser.add_argument("--pos_encoder_type", type=str, default='gaussian_kernel',
                    choices=['mlp', 'gaussian_kernel', 'sinusoidal'])
parser.add_argument("--pos_num_kernels", type=int, default=32)
args = parser.parse_args()

print(os.getcwd())
print(torch.cuda.get_device_name(torch.cuda.current_device()))



Data = args.document
outdir = 'result/' + Data + '/'
if not os.path.exists(outdir):
    os.makedirs(outdir)

ckpt_dir = 'D:/STGFlow/' + Data + '_ckpt/' + Data + '_scdiff'
hyper_dir = 'D:/STGFlow/' + Data + '_ckpt/' + Data + '_hyper/'
hyper_yaml = os.path.join(hyper_dir, Data + '_hyperameters.yaml')


if os.path.exists(hyper_yaml):
    model_kwargs_yaml, eval_kwargs_yaml = build_model_args_from_yaml(hyper_yaml)

    for k, v in model_kwargs_yaml.items():
        if v is not None:
            setattr(args, k, v)
    for k, v in eval_kwargs_yaml.items():
        if v is not None and k not in ['omega']:
            setattr(args, k, v)



if args.use_10fold_cv:
    foldsplit_path = os.path.join(ckpt_dir, 'foldsplit.pkl')
    if not os.path.exists(foldsplit_path):
        raise FileNotFoundError(
            f"foldsplit.\n  {foldsplit_path}"
        )

    with open(foldsplit_path, 'rb') as f:
        fold_info = pickle.load(f)

    kfold_splits     = fold_info['kfold_splits']
    fold_checkpoints = fold_info['fold_checkpoints']
    gene_names       = fold_info['gene_names']
    sc_data_tensor   = fold_info['sc_data']
    st_data_tensor   = fold_info['st_data']
    cell_num         = fold_info['cell_num']
    spot_num         = fold_info['spot_num']
    gene_num         = fold_info['gene_num']
    seed             = fold_info['seed']


    fold_predictions = []
    fold_ground_truths = []
    fold_metrics = []

    for fold_idx, ((train_val_idx, test_idx), ckpt_path) in enumerate(
            zip(kfold_splits, fold_checkpoints)):

        print(f"\n{'=' * 60}")
        print(f"Fold {fold_idx + 1}/{args.n_folds}")
        print(f"{'=' * 60}")

        if not os.path.exists(ckpt_path):
            continue

        from preprocess.data import ConditionalDiffusionDataset as _CDD
        st_path = 'datasets/' + args.document + '/st/' + args.document + args.st_data
        sc_path = 'datasets/' + args.document + '/sc/' + args.document + args.sc_data
        gene_path = 'datasets/' + args.document + '/gene/'

        _dataset = _CDD(sc_path, st_path, gene_path,
                        train_ratio=0.8, val_ratio=0.2,
                        test_ratio=0.0, random_state=seed)

        test_mask = torch.zeros(gene_num, dtype=torch.bool)
        test_mask[test_idx] = True
        test_dataset = MaskedDataset(_dataset, test_mask)
        test_gene_names = [gene_names[i] for i in test_idx]


        model = DiT_diff(
            st_input_size=spot_num,
            condi_input_size=cell_num,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.head,
            classes=6,
            mlp_ratio=4.0,
            pca_dim=args.pca_dim,
            dit_type=args.dit_type,
            gene_num=gene_num,
            pos_encoder_type=getattr(args, 'pos_encoder_type', 'mlp'),
            pos_num_kernels=getattr(args, 'pos_num_kernels', 32),
        )
        model.to(args.device)
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict_compat(ckpt)


        prediction, ground_truth = evaluate_single_fold(
            model, test_dataset, sc_data_tensor, args.device,
            args.batch_size, args.diffusion_step,
            args.early_stop_pcc, args.patience, args.pcc_threshold, omega=0.9
        )


        spot_ids = [f'spot_{i}' for i in range(prediction.shape[0])]
        pred_df = pd.DataFrame(prediction, index=spot_ids, columns=test_gene_names)
        gt_df   = pd.DataFrame(ground_truth, index=spot_ids, columns=test_gene_names)
        pred_df.to_csv(os.path.join(outdir, f'STGFlow_prediction_fold{fold_idx}.csv'))
        gt_df.to_csv(os.path.join(outdir, f'original_fold{fold_idx}.csv'))


        metrics = compute_fold_metrics(prediction, ground_truth)
        metrics['fold'] = fold_idx

        print(f"  Fold {fold_idx + 1} Test Metrics:")
        print(f"    PCC:  {metrics['PCC']:.6f}")
        print(f"    RMSE: {metrics['RMSE']:.6f}")
        print(f"    SSIM: {metrics['SSIM']:.6f}")
        print(f"    JS:   {metrics['JS']:.6f}")
        print(f"  Saved: STGFlow_prediction_fold{fold_idx}.csv / original_fold{fold_idx}.csv")

        fold_predictions.append(prediction)
        fold_ground_truths.append(ground_truth)
        fold_metrics.append(metrics)

        del model
        torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print("10-Fold Cross Validation — Final Summary")
    print(f"{'=' * 60}")

    pccs  = [m['PCC']  for m in fold_metrics]
    rmses = [m['RMSE'] for m in fold_metrics]
    ssims = [m['SSIM'] for m in fold_metrics]
    jss   = [m['JS']   for m in fold_metrics]

    print(f"  PCC  : {np.mean(pccs):.6f} ± {np.std(pccs):.6f}")
    print(f"  RMSE : {np.mean(rmses):.6f} ± {np.std(rmses):.6f}")
    print(f"  SSIM : {np.mean(ssims):.6f} ± {np.std(ssims):.6f}")
    print(f"  JS   : {np.mean(jss):.6f} ± {np.std(jss):.6f}")

    metrics_df = pd.DataFrame(fold_metrics)
    metrics_df.to_csv(os.path.join(outdir, "fold_metrics.csv"), index=False)

    summary_df = pd.DataFrame({
        "Metric": ["PCC", "RMSE", "SSIM", "JS"],
        "Mean":   [np.mean(pccs), np.mean(rmses), np.mean(ssims), np.mean(jss)],
        "Standard Deviation": [np.std(pccs),  np.std(rmses),  np.std(ssims),  np.std(jss)],
        "Minimum": [np.min(pccs),  np.min(rmses),  np.min(ssims),  np.min(jss)],
        "Maximum": [np.max(pccs),  np.max(rmses),  np.max(ssims),  np.max(jss)],
    })
    summary_df.to_csv(os.path.join(outdir, "fold_summary.csv"), index=False)


    all_pred_dfs = []
    all_gt_dfs = []

    for fold_idx in range(args.n_folds):
        pred_path = os.path.join(outdir, f'STGFlow_prediction_fold{fold_idx}.csv')
        gt_path   = os.path.join(outdir, f'original_fold{fold_idx}.csv')
        if os.path.exists(pred_path):
            all_pred_dfs.append(pd.read_csv(pred_path, index_col=0))
            all_gt_dfs.append(pd.read_csv(gt_path, index_col=0))

    if all_pred_dfs:
        all_pred = pd.concat(all_pred_dfs, axis=1)
        all_gt   = pd.concat(all_gt_dfs, axis=1)
        all_pred.to_csv(os.path.join(outdir, 'STGFlow_prediction_all_folds.csv'))
        all_gt.to_csv(os.path.join(outdir, 'original_all_folds.csv'))

