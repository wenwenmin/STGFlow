import anndata as ad
import numpy as np
import pandas as pd
import sys
import pickle
import os
import datetime
import time as tm
from functools import partial
import scipy.stats as st
from scipy.stats import wasserstein_distance
import scipy.stats
import copy
from sklearn.model_selection import KFold
import pandas as pd
import multiprocessing
import matplotlib as mpl
import matplotlib.pyplot as plt
import scanpy as sc
import warnings
from scipy.stats import spearmanr, pearsonr
from scipy.spatial import distance_matrix
from sklearn.metrics import matthews_corrcoef
from scipy import stats
import seaborn as sns
import torch
from scipy.spatial.distance import cdist
import h5py
import time
import sys
import tangram as tg
import pickle
import yaml
import argparse
from os.path import join
from IPython.display import display
from model.diff_model import DiT_diff
from model.diff_scheduler import NoiseScheduler
from model.diff_train import normal_train_diff
from model.sample import sample_diff
from preprocess.utils import *
from preprocess.data import *
import warnings
warnings.filterwarnings("ignore")


parser = argparse.ArgumentParser(description='manual to this script')
parser.add_argument("--sc_data", type=str, default='_sc.h5ad')
parser.add_argument("--st_data", type=str, default='_st.h5ad')

parser.add_argument("--document", type=str, default='dataset-ML')
parser.add_argument("--device", type=str, default='cuda:0')
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--hidden_size", type=int, default=256)
parser.add_argument("--epoch", type=int, default=2000)
parser.add_argument("--diffusion_step", type=int, default=20)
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
args, _ = parser.parse_known_args()

print(os.getcwd())
print(torch.cuda.get_device_name(torch.cuda.current_device()))

def train_10fold_cv():
    seed_everything(args.seed)
    st_path = 'datasets/' + args.document + '/st/' + args.document + args.st_data
    sc_path = 'datasets/' + args.document + '/sc/' + args.document + args.sc_data
    gene_path = 'datasets/' + args.document + '/gene/'

    directory = 'D:/STGFlow/' + args.document + '_ckpt/' + args.document + '_scdiff'
    if not os.path.exists(directory):
        os.makedirs(directory)

    dataset = ConditionalDiffusionDataset(sc_path, st_path, gene_path,
                                          train_ratio=0.8, val_ratio=0.2,
                                          test_ratio=0.0, random_state=args.seed)

    cell_num = dataset.sc_data.shape[0]
    spot_num = dataset.st_data.shape[0]
    gene_num = len(dataset.gene_names)

    kf = KFold(n_splits=args.n_folds, shuffle=False)
    all_gene_indices = list(range(gene_num))
    kfold_splits = list(kf.split(all_gene_indices))

    fold_checkpoints = []

    for fold_idx, (train_val_idx, test_idx) in enumerate(kfold_splits):
        print(f"\n{'=' * 60}")
        print(f"Fold {fold_idx + 1}/{args.n_folds}")
        print(f"{'=' * 60}")

        train_val_genes = np.array(train_val_idx)
        np.random.seed(args.seed + 100 + fold_idx)
        train_val_shuffled = train_val_genes.copy()
        np.random.shuffle(train_val_shuffled)
        n_train_inner = int(len(train_val_genes) * 0.8)
        train_genes = train_val_shuffled[:n_train_inner]
        val_genes = train_val_shuffled[n_train_inner:]

        train_mask = torch.zeros(gene_num, dtype=torch.bool)
        train_mask[train_genes] = True
        val_mask = torch.zeros(gene_num, dtype=torch.bool)
        val_mask[val_genes] = True

        train_dataset = MaskedDataset(dataset, train_mask)
        valid_dataset = MaskedDataset(dataset, val_mask)

        train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                      shuffle=True, collate_fn=collate_with_condition)
        valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size,
                                      shuffle=True, collate_fn=collate_with_condition)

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
            pos_encoder_type = 'gaussian_kernel',
            pos_num_kernels = 32,
        )

        model.to(args.device)

        save_path = os.path.join(directory, f'{args.document}_fold{fold_idx}.pt')
        diffusion_step = args.diffusion_step

        model.train()

        if not os.path.isfile(save_path):
            normal_train_diff(model,
                              dataloader=train_dataloader,
                              lr=args.learning_rate,
                              num_epoch=args.epoch,
                              diffusion_step=diffusion_step,
                              device=args.device,
                              pred_type='x_pred',
                              warmup_epochs=args.warmup_epochs,
                              min_lr_ratio=0.01,
                              gene_mask_ratio=args.gene_mask_ratio,
                              valid_dataloader=valid_dataloader,
                              valid_interval=10)
            torch.save(model.state_dict(), save_path)
        else:
            ckpt = torch.load(save_path, map_location=args.device, weights_only=False)
            model.load_state_dict_compat(ckpt)

        del model
        torch.cuda.empty_cache()

        fold_checkpoints.append(save_path)

    foldsplit_path = os.path.join(directory, 'foldsplit.pkl')
    foldsplit_info = {
        'kfold_splits': kfold_splits,
        'fold_checkpoints': fold_checkpoints,
        'gene_names': dataset.gene_names,
        'sc_data': dataset.get_sc_data(),
        'st_data': dataset.st_data,
        'cell_num': cell_num,
        'spot_num': spot_num,
        'gene_num': gene_num,
        'seed': args.seed,
    }
    with open(foldsplit_path, 'wb') as f:
        pickle.dump(foldsplit_info, f)

    return foldsplit_path


Data = args.document
directory = 'D:/STGFlow/' + Data + '_ckpt/' + Data + '_scdiff'
if not os.path.exists(directory):
    os.makedirs(directory)

hyper_directory = 'D:/STGFlow/' + Data + '_ckpt/' + Data + '_hyper/'
hyper_file = Data + '_hyperameters.yaml'
hyper_full_path = os.path.join(hyper_directory, hyper_file)
if not os.path.exists(hyper_directory):
    os.makedirs(hyper_directory)
args_dict = vars(args)
with open(hyper_full_path, 'w') as yaml_file:
    yaml.dump(args_dict, yaml_file)

if args.use_10fold_cv:
    foldsplit_path = train_10fold_cv()
