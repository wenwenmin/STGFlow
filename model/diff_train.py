import torch
import numpy as np
import os
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
import math

from .diff_scheduler import NoiseScheduler
from preprocess.utils import mask_tensor_with_masks


class ReconstructionLoss(nn.Module):

    def __init__(self, vel_weight=0.5, nonzero_weight=2.0, zero_weight=0.1):
        super(ReconstructionLoss, self).__init__()
        self.vel_weight = vel_weight
        self.nonzero_weight = nonzero_weight
        self.zero_weight = zero_weight

    def forward(self, v_pred, v_true, x_pred, x_true):

        vel_loss = ((v_pred - v_true) ** 2).mean()


        recon_loss = ((x_pred - x_true) ** 2).mean()


        loss = self.vel_weight * vel_loss + (1 - self.vel_weight) * recon_loss

        return loss, vel_loss, recon_loss


class SparseWeightedLoss(nn.Module):

    def __init__(self, target_weight=1.0):
        super(SparseWeightedLoss, self).__init__()
        self.target_weight = target_weight
        self.mse = nn.MSELoss()

    def recon_loss(self, pred, target):
        return self.mse(pred, target)


def normal_train_diff(model,
                 dataloader,
                 lr: float = 1e-3,
                 num_epoch: int = 100,
                 pred_type: str = 'x_pred',
                 diffusion_step: int = 100,
                 device=torch.device('cuda:0'),
                 is_tqdm: bool = True,
                 is_tune: bool = False,
                 warmup_epochs: int = 5,
                 min_lr_ratio: float = 0.01,
                 gene_mask_ratio: float = 0.5,
                 valid_dataloader=None,
                 valid_interval: int = 10):

    criterion = SparseWeightedLoss(target_weight=1.0)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epoch - warmup_epochs, eta_min=lr * 0.01
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
    )

    if is_tqdm:
        t_epoch = tqdm(range(num_epoch), ncols=100)
    else:
        t_epoch = range(num_epoch)

    model.train()

    for epoch in t_epoch:
        epoch_loss = 0.
        for i, (x, x_hat, x_cond, coords) in enumerate(dataloader):
            x, x_hat, x_cond = x.float().to(device), x_hat.float().to(device), x_cond.float().to(device)
            coords = coords.float().to(device) if coords is not None else None

            batch_size, num_genes = x.shape[0], x.shape[1]
            num_target_genes = int(num_genes * gene_mask_ratio)
            

            gene_mask = torch.ones(batch_size, num_genes, device=device)

            torch.manual_seed(42 + epoch * 10000 + i)
            for b in range(batch_size):
                target_indices = torch.randperm(num_genes)[:num_target_genes]
                gene_mask[b, target_indices] = 0
            

            x_masked = x * gene_mask
            target_mask = (gene_mask == 0).float()
            

            x_noise = torch.randn(x.shape).to(device)

            timesteps = torch.rand(x.shape[0]).to(device) * 0.6 + 0.2
            t_normalized = timesteps


            z = t_normalized.unsqueeze(1) * x_masked + (1 - t_normalized).unsqueeze(1) * x_noise
            z_hat = x_hat


            x_pred = model(z, z_hat, t=timesteps, y=x_cond, coords=coords)


            loss = criterion.recon_loss(x_pred * target_mask, x * target_mask)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
            

            if i % 100 == 0 and epoch == 0:
                print(f"\n[Debug Epoch {epoch}, Batch {i}]")
                print(f"  x_masked mean: {x_masked.mean():.4f}, std: {x_masked.std():.4f}")
                print(f"  x (target) mean: {x.mean():.4f}, std: {x.std():.4f}")
                print(f"  x_pred mean: {x_pred.mean():.4f}, std: {x_pred.std():.4f}")
                print(f"  loss: {loss.item():.4f}")

        scheduler.step()
        epoch_loss = epoch_loss / (i + 1)

        current_lr = optimizer.param_groups[0]['lr']


        if valid_dataloader is not None and (epoch + 1) % valid_interval == 0:
            val_loss = evaluate_on_validation(model, valid_dataloader, device, criterion, gene_mask_ratio)
            if is_tqdm:
                t_epoch.set_postfix_str(f'loss:{epoch_loss:.5f}, val_loss:{val_loss:.5f}, lr:{current_lr:.2e}')
        else:
            if is_tqdm:
                t_epoch.set_postfix_str(f'loss:{epoch_loss:.5f}, lr:{current_lr:.2e}')

        if is_tune:
            from ray.air import session
            session.report({'loss': epoch_loss})


def evaluate_on_validation(model, dataloader, device, criterion, gene_mask_ratio):

    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for i, (x, x_hat, x_cond, coords) in enumerate(dataloader):
            x, x_hat, x_cond = x.float().to(device), x_hat.float().to(device), x_cond.float().to(device)
            coords = coords.float().to(device) if coords is not None else None
            batch_size, num_genes = x.shape[0], x.shape[1]
            

            num_target_genes = int(num_genes * gene_mask_ratio)
            gene_mask = torch.ones(batch_size, num_genes, device=device)
            torch.manual_seed(9999 + i)
            for b in range(batch_size):
                target_indices = torch.randperm(num_genes)[:num_target_genes]
                gene_mask[b, target_indices] = 0
            
            x_masked = x * gene_mask
            target_mask = (gene_mask == 0).float()
            

            x_noise = torch.randn(x.shape).to(device)

            timesteps = torch.rand(x.shape[0]).to(device) * 0.6 + 0.2
            t_normalized = timesteps
            

            z = t_normalized.unsqueeze(1) * x_masked + (1 - t_normalized).unsqueeze(1) * x_noise
            z_hat = x_hat
            

            x_pred = model(z, z_hat, t=timesteps, y=x_cond, coords=coords)
            

            loss = criterion.recon_loss(
                x_pred * target_mask, x * target_mask
            )
            
            total_loss += loss.item() * batch_size
            total_samples += batch_size
    
    model.train()
    avg_loss = total_loss / total_samples
    return avg_loss
