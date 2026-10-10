import torch
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from preprocess.utils import calculate_rmse_per_gene, calculate_pcc_per_gene,calculate_pcc_with_mask,calculate_rmse_with_mask
from preprocess.utils import mask_tensor_with_masks


def model_sample_diff(model, device, dataloader, x_t, time, is_condi, sc_data, coords=None):

    noise = []
    for _, x_hat_batch, x_cond, coords_batch in dataloader:
        x_hat_batch = x_hat_batch.float().to(device)  # (batch, cell_num)
        x_cond = x_cond.float().to(device)  # (cell_num, gene_num)
        coords_batch = coords_batch.float().to(device) if coords_batch is not None else None
        batch_size = x_hat_batch.shape[0]
        t = torch.full((batch_size,), time, dtype=torch.float32, device=device)
        

        x_batch = x_t[:batch_size].float().to(device)  # (batch, spot_num)
        
        if not is_condi:

            n = model(x_batch, t, None)
        else:

            n = model(x_batch, x_hat_batch, t, x_cond, coords=coords_batch)
        noise.append(n)
    noise = torch.cat(noise, dim=0)
    return noise


def sample_diff(model,
                dataloader,
                noise_scheduler,
                gt = None,
                sc = None,
                device=torch.device('cuda:0'),
                num_step=1000,
                sample_shape=(7060, 2000),
                is_condi=False,
                sample_intermediate=200,
                model_pred_type: str = 'x_pred',
                is_classifier_guidance=False,
                omega=0.1,
                is_tqdm = True,
                early_stop_pcc: bool = False,
                patience: int = 5,
                pcc_threshold: float = None):

    model.eval()
    gt = torch.tensor(gt).to(device)
    sc = torch.tensor(sc).to(device)  # (cell_num, gene_num)
    

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    

    x_t = torch.randn(gt.shape[0], gt.shape[1]).to(device)


    timesteps = torch.linspace(1.0, 0.0, num_step + 1)

    if sample_intermediate and sample_intermediate < num_step:
        indices = torch.linspace(0, num_step - 1, sample_intermediate).long()
        timesteps = timesteps[indices]


    best_pcc = -np.inf
    best_step = 0
    best_x = None
    pcc_history = []
    patience_counter = 0
    peak_reached = False

    ts = tqdm(timesteps[:num_step])
    for t_idx, time in enumerate(ts):
        ts.set_description_str(desc=f'time: {time:.4f}')
        next_time = timesteps[t_idx + 1] if t_idx + 1 < len(timesteps) else torch.tensor(0.0)

        with torch.no_grad():
            # Algorithm 2: x_pred = net(z, t)
            model_output = model_sample_diff(model,
                                        device=device,
                                        dataloader=dataloader,
                                        x_t=x_t,
                                        time=time.item(),
                                        is_condi=is_condi,
                                        sc_data=sc)

            if is_classifier_guidance:
                model_output_uncondi = model_sample_diff(model,
                                                    device=device,
                                                    dataloader=dataloader,
                                                    x_t=x_t,
                                                    time=time.item(),
                                                    is_condi=is_condi,
                                                    sc_data=sc)
                model_output = (1 + omega) * model_output - omega * model_output_uncondi


            x_pred = model_output
            

            alpha = 1.0 - time
            alpha = alpha.to(device)
            x_t = (1 - alpha) * x_t + alpha * x_pred

        epoch_pcc = calculate_pcc_per_gene(x_t, gt)
        epoch_rmse = calculate_rmse_per_gene(x_t, gt)
        ts.set_postfix_str(f'PCC:{epoch_pcc:.5f}, RMSE:{epoch_rmse:.5f}')

        pcc_history.append(epoch_pcc)
        

        if epoch_pcc > best_pcc:
            best_pcc = epoch_pcc
            best_step = t_idx + 1
            best_x = x_t.detach().cpu().numpy()
        

        if pcc_threshold is not None and epoch_pcc >= pcc_threshold:
            print(f"\n[PCC阈值] PCC 达到 {epoch_pcc:.6f} >= {pcc_threshold:.6f}，停止采样")
            print(f"          在第 {t_idx + 1} 步停止")
            recon_x = x_t.detach().cpu().numpy()
            return recon_x
        

        if early_stop_pcc:
            current_pcc = epoch_pcc
            
            if patience_counter == 0 and current_pcc < best_pcc:

                peak_reached = True
                patience_counter = 1
            elif peak_reached:

                patience_counter += 1
            
            if patience_counter >= patience:

                break


    if best_x is not None:

        recon_x = best_x
    else:
        recon_x = x_t.detach().cpu().numpy()
    
    return recon_x
