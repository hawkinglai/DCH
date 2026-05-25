import torch
import numpy as np
import torch.nn.functional as F


def build_sample_memory_cache_logits(
    f_q: np.array, f_m: np.array, y_m: np.array, gammas: torch.Tensor = None, k=None, block_size=512, memory_batch_size=None, leave_one_out=False, 
    device = 'cpu', dtype = torch.float32, if_probs=False,
):
    """Build sample-memory cache logits as a torch Tensor.

    This mirrors ``cache_logits.build_sample_memory_cache_logits``:

    S = F_q @ F_m.T
    A = exp(-gamma * (1 - S))
    Z = A @ one_hot(y_m)
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device)

    if gammas is None:
        raise ValueError("gammas must be provided")
    else:
        gammas = gammas.reshape(-1).to(device=device, dtype=dtype)

    f_q, f_m = F.normalize(f_q, p=2, dim=-1, eps=1e-12), F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    # safty for subset of classes
    k = int(k or (int(y_m.max().item()) + 1))

    # a tensor with shape ``[num_gammas, num_query, num_classes]``
    z = torch.zeros((gammas.numel(), f_q.shape[0], k), device=device, dtype=dtype)
    mem_batch = int(memory_batch_size or f_m.shape[0])
    same_aligned = bool(leave_one_out and f_q.shape[0] == f_m.shape[0])


    with torch.no_grad():
        for q_start in range(0, f_q.shape[0], int(block_size)):
            q_end = min(q_start + block_size, f_q.shape[0])
            # a tensor with shape ``[num_gammas, num_query, num_classes]``
            z_block = torch.zeros((gammas.numel(), q_end - q_start, k), device=device, dtype=dtype)
            q_block = f_q[q_start:q_end]
            for m_start in range(0, f_m.shape[0], mem_batch):
                m_end = min(m_start + mem_batch, f_m.shape[0])
                sim = q_block @ f_m[m_start:m_end].T
                affinity = torch.exp(-gammas.view(-1, 1, 1) * (1.0 - sim).unsqueeze(0)).to(dtype)
                if same_aligned:
                    lo = max(q_start, m_start)
                    hi = min(q_end, m_end)
                    if lo < hi:
                        rows = torch.arange(lo, hi, device=device) - q_start
                        cols = torch.arange(lo, hi, device=device) - m_start
                        affinity[:, rows, cols] = 0.0
                labels = y_m[m_start:m_end].view(1, 1, -1).expand(gammas.numel(), q_end - q_start, -1)
                z_block.scatter_add_(2, labels, affinity)
            z[:, q_start:q_end] = z_block
    
    if if_probs:  z = z / torch.clamp(z.sum(dim=2, keepdim=True), min=float(1e-12))
    return z

def build_prototype_cache_logits(
    f_q: np.array, f_m: np.array, y_m: np.array, gamma: torch.Tensor = None, k=None, leave_one_out=False, 
    device = 'cpu', dtype = torch.float32,
):
    """Build prototype-memory cache logits as a torch Tensor.

    This mirrors ``cache_logits.build_prototye_cache_logits``:

    S = F_q @ F_m.T
    A = exp(-gamma * (1 - S))
    Z = A @ one_hot(y_m)
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device)

    # We don't search gamma here, the gamma is equal to the best gamma searched in the sample-memory cache logits, which is a single value.
    if gamma is None:
        raise ValueError("gamma must be provided")
    
    f_q, f_m = F.normalize(f_q, p=2, dim=-1, eps=1e-12), F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    # safty for subset of classes
    k = int(k or (int(y_m.max().item()) + 1))

    counts = torch.bincount(y_m, minlength=k).to(dtype)
    sums = torch.zeros((k, f_m.shape[1]), device=device, dtype=dtype)
    sums.scatter_add_(0, y_m.view(-1, 1).expand(-1, f_m.shape[1]), f_m.to(dtype))
    z_sum = f_q.to(dtype) @ sums.T
    z = z_sum / torch.clamp(counts.view(1, -1), eps=1e-12)

    if leave_one_out and f_q.shape[0] == f_m.shape[0]:
        own = y_m
        denom = counts[own] - 1.0
        ok = denom > 0
        row = torch.arange(f_q.shape[0], device=device)
        z[row[ok], own[ok]] = (z_sum[row[ok], own[ok]] - 1.0) / denom[ok]
        z[row[~ok], own[~ok]] = 0.0

    return torch.exp(-float(gamma) * (1.0 - z)).to(dtype)