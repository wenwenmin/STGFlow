import scipy
import anndata as ad
import scanpy as sc
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader, Dataset
from scipy.sparse import issparse, csr
from anndata import AnnData
from sklearn.preprocessing import maxabs_scale, MaxAbsScaler
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
CHUNK_SIZE = 20000

# class ConditionalDiffusionDataset(Dataset):
#     def __init__(self, sc_path, st_path, transform=None):
#         # 读取数据
#         self.sc_data = sc.read_h5ad(sc_path)
#         self.st_data = sc.read_h5ad(st_path)
#         self.transform = transform
#
#         self.max_len = max(len(self.sc_data), len(self.st_data))
#         sc_df = self.sc_data.to_df()
#         st_df = self.st_data.to_df()
#
#         if len(sc_df) < self.max_len:
#             sc_df = sc_df.sample(n=self.max_len, replace=True)
#         if len(st_df) < self.max_len:
#             st_df = st_df.sample(n=self.max_len, replace=True)
#
#         sc_df = sc_df.iloc[:self.max_len]
#         st_df = st_df.iloc[:self.max_len]
#
#         self.sc_data = sc_df
#         self.st_data = st_df
#
#     def __len__(self):
#         return self.max_len
#
#     def __getitem__(self, idx):
#         sc_sample = self.sc_data.iloc[idx]
#         st_sample = self.st_data.iloc[idx]
#         if self.transform:
#             sc_sample, st_sample = self.transform(sc_sample, st_sample)
#         sc_sample = torch.tensor(sc_sample.values, dtype=torch.float32)
#         st_sample = torch.tensor(st_sample.values, dtype=torch.float32)
#
#         return st_sample, sc_sample

from sklearn.model_selection import KFold


class ConditionalDiffusionDataset(Dataset):
    def __init__(self, sc_path, st_path, gene_path,
                 train_ratio=0.7, val_ratio=0.2, test_ratio=0.1,
                 random_state=42,
                 n_folds=None,
                 fold_index=None,
                 outer_kfold=False):
        """初始化数据集

        Args:
            sc_path: SC数据路径
            st_path: ST数据路径
            gene_path: 基因列表路径
            train_ratio: 训练集比例（当 n_folds=None 时生效）
            val_ratio: 验证集比例（当 n_folds=None 时生效）
            test_ratio: 测试集比例（当 n_folds=None 时生效）
            random_state: 随机种子
            n_folds: K折数（当使用K折交叉验证时设置，如10）
            fold_index: 当前折索引（0到n_folds-1）
            outer_kfold: 是否使用外层K折划分（外层测试集，内层8:2划分）
                         True: 所有共有基因按 n_folds 折划分 → 外层测试 + 内层8:2训练/验证
                         False: 默认单次划分
        """
        self.random_state = random_state
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.n_folds = n_folds
        self.fold_index = fold_index
        self.outer_kfold = outer_kfold

        common_genes_df = pd.read_csv(gene_path + 'common_genes.csv')
        self.common_genes = common_genes_df['genes'].tolist()

        sc_adata = sc.read_h5ad(sc_path)
        st_adata = sc.read_h5ad(st_path)


        common_genes_in_sc = [g for g in self.common_genes if g in sc_adata.var_names]
        common_genes_in_st = [g for g in self.common_genes if g in st_adata.var_names]

        final_common_genes = list(set(common_genes_in_sc) & set(common_genes_in_st))

        sc_df = sc_adata[:, final_common_genes].to_df()
        st_df = st_adata[:, final_common_genes].to_df()


        self.gene_names = final_common_genes

        st_df_T = st_df.T
        sc_df_T = sc_df.T

        self.st_data = torch.tensor(st_df.values, dtype=torch.float32)

        self.st_sample = torch.tensor(st_df_T.values, dtype=torch.float32)
        self.sc_sample = torch.tensor(sc_df_T.values, dtype=torch.float32)
        self.sc_data = torch.tensor(sc_df.values, dtype=torch.float32)

        if 'spatial' in st_adata.obsm:
            spatial_coords = st_adata.obsm['spatial']
            coords_min = spatial_coords.min(axis=0)
            coords_max = spatial_coords.max(axis=0)
            coords_range = coords_max - coords_min
            coords_range[coords_range == 0] = 1
            self.spatial_coords = (spatial_coords - coords_min) / coords_range
        else:

            n_spots = st_df.shape[0]
            self.spatial_coords = np.linspace(0, 1, n_spots).reshape(-1, 1)
            if self.spatial_coords.shape[1] == 1:
                self.spatial_coords = np.repeat(self.spatial_coords, 2, axis=1)

        if 'spot_id' in st_adata.obs.columns:
            self._spot_ids = st_adata.obs['spot_id'].tolist()
        elif 'barcode' in st_adata.obs.columns:
            self._spot_ids = st_adata.obs['barcode'].tolist()
        else:
            self._spot_ids = st_adata.obs_names.tolist()

        np.random.seed(random_state)
        all_gene_indices = list(range(len(self.gene_names)))
        np.random.shuffle(all_gene_indices)

        if outer_kfold and n_folds is not None:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            self.kfold_splits = list(kf.split(all_gene_indices))
            gene_indices = np.array(all_gene_indices)

            if fold_index is not None:
                train_val_idx, test_idx = self.kfold_splits[fold_index]
            else:
                train_val_idx, test_idx = self.kfold_splits[0]

            train_val_genes = gene_indices[train_val_idx]
            test_genes = gene_indices[test_idx]

            n_train_val = len(train_val_genes)
            n_train_inner = int(n_train_val * 0.8)
            np.random.seed(random_state + 100)
            train_val_shuffled = train_val_genes.copy()
            np.random.shuffle(train_val_shuffled)
            train_genes = train_val_shuffled[:n_train_inner]
            val_genes = train_val_shuffled[n_train_inner:]

            self.train_gene_indices = train_genes.tolist()
            self.val_gene_indices = val_genes.tolist()
            self.test_gene_indices = test_genes.tolist()

            self.all_gene_indices = all_gene_indices
            self.n_folds = n_folds
            self.fold_index = fold_index

        else:

            n_genes = len(all_gene_indices)
            n_train = int(n_genes * train_ratio)
            n_val = int(n_genes * val_ratio)

            self.train_gene_indices = all_gene_indices[:n_train]
            self.val_gene_indices = all_gene_indices[n_train:n_train + n_val]
            self.test_gene_indices = all_gene_indices[n_train + n_val:]

    def __len__(self):

        return len(self.gene_names)
    
    def __getitem__(self, idx):

        st_gene = self.st_sample[idx]
        sc_gene = self.sc_sample[idx]
        return st_gene, sc_gene, self.sc_data, torch.tensor(self.spatial_coords, dtype=torch.float32)
    
    def get_spatial_coords(self):
        return self.spatial_coords

    def get_spot_ids(self):
        return self._spot_ids

    def get_sc_data(self):
        return self.sc_data
    
    def get_gene_names(self):
        return self.gene_names
    
    def get_train_gene_indices(self):
        return self.train_gene_indices
    
    def get_val_gene_indices(self):
        return self.val_gene_indices
    
    def get_test_gene_indices(self):
        return self.test_gene_indices

    def get_kfold_splits(self):
        if not hasattr(self, 'kfold_splits'):
            raise ValueError("K-fold splits not available. Initialize with n_folds and outer_kfold=True.")
        return self.kfold_splits

    def get_spatial_coords(self):
        return self.spatial_coords


class MaskedDataset(Dataset):
    def __init__(self, base_dataset, gene_mask):
        self.base_dataset = base_dataset
        self.gene_mask = gene_mask  # torch.bool tensor, shape = (n_genes,)
        self.n_genes = gene_mask.sum().item()

    def __len__(self):
        return self.n_genes

    def __getitem__(self, idx):

        masked_indices = torch.where(self.gene_mask)[0]
        gene_idx = masked_indices[idx]

        st_gene, sc_gene, sc_data, spatial_coords = self.base_dataset[gene_idx.item()]
        return st_gene, sc_gene, sc_data, spatial_coords


def collate_with_condition(batch):

    st_samples = []
    sc_samples = []
    sc_conditions = []
    coords_list = []
    
    for st, sc, sc_cond, coords in batch:
        st_samples.append(st)
        sc_samples.append(sc)
        sc_conditions.append(sc_cond)
        coords_list.append(coords)
    
    x = torch.stack(st_samples, 0)
    x_hat = torch.stack(sc_samples, 0)
    y = sc_conditions[0]
    coords = coords_list[0]
    
    return x, x_hat, y, coords


def reindex(adata, genes, chunk_size=CHUNK_SIZE):
    """
    Reindex AnnData with gene list

    Parameters
    ----------
    adata
        AnnData
    genes
        gene list for indexing
    chunk_size
        chunk large data into small chunks

    Return
    ------
    AnnData
    """
    idx = [i for i, g in enumerate(genes) if g in adata.var_names]
    print('There are {} gene in selected genes'.format(len(idx)))
    if len(idx) == len(genes):
        adata = adata[:, genes]
    else:
        new_X = scipy.sparse.lil_matrix((adata.shape[0], len(genes)))
        for i in range(new_X.shape[0] // chunk_size + 1):
            new_X[i * chunk_size:(i + 1) * chunk_size, idx] = adata[i * chunk_size:(i + 1) * chunk_size, genes[idx]].X
        adata = AnnData(new_X.tocsr(), obs=adata.obs, var={'var_names': genes})
    return adata


def plot_hvg_umap(hvg_adata, color=['celltype'], save_filename=None):
    sc.set_figure_params(dpi=80, figsize=(3, 3))  # type: ignore
    hvg_adata = hvg_adata.copy()
    if save_filename:
        sc.settings.figdir = save_filename
        save = '.pdf'
    else:
        save = None
    # ideal gas equation

    sc.pp.scale(hvg_adata, max_value=10)
    sc.tl.pca(hvg_adata)
    sc.pp.neighbors(hvg_adata, n_pcs=30, n_neighbors=30)
    sc.tl.umap(hvg_adata, min_dist=0.1)
    sc.pl.umap(hvg_adata, color=color, legend_fontsize=10, ncols=2, show=None, save=save, wspace=1)
    return hvg_adata


def get_data_loader(data_ary: np.ndarray,
                    cell_type: np.ndarray,
                    batch_size: int = 512,
                    is_shuffle: bool = True,
                    ):
    data_tensor = torch.from_numpy(data_ary.astype(np.float32))
    cell_type_tensor = torch.from_numpy(cell_type.astype(np.float32))
    dataset = TensorDataset(data_tensor, cell_type_tensor)
    generator = torch.Generator(device='cuda')
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=is_shuffle, drop_last=False,
        generator=generator)  # , generator=torch.Generator(device = 'cuda')


def scale(adata):
    scaler = MaxAbsScaler()
    normalized_data = scaler.fit_transform(adata.X.T).T
    adata.X = normalized_data
    return adata


def data_augment(adata: AnnData, fixed: bool, noise_std):

    noise_stddev = noise_std
    augmented_adata = adata.copy()
    gene_expression = adata.X

    if fixed:
        augmented_adata.X = augmented_adata.X + np.full(gene_expression.shape, noise_stddev)
    else:

        augmented_adata.X = augmented_adata.X + np.abs(np.random.normal(0, noise_stddev, gene_expression.shape))

    merge_adata = adata.concatenate(augmented_adata, join='outer')

    return merge_adata




