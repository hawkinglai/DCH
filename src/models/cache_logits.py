import torch
import numpy as np
import torch.nn.functional as F


def build_sample_memory_cache_logits(
    f_q: np.array,
    f_m: np.array,
    y_m: np.array,
    gamma: float,
    k=None,
    block_size=512,
    memory_batch_size=None,
    fallback_memory_batch_size=65536,
    leave_one_out=False,
    device="cpu",
    dtype=torch.float32,
):
    """Build sample-memory cache logits as a torch Tensor.

    S = F_q @ F_m.T
    A = exp(-gamma * (1 - S))
    Z[..., c] = sum_{memory label == c} A
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device, dtype=torch.long).reshape(-1)
    gamma = float(torch.as_tensor(gamma).reshape(-1)[0].item())

    if f_q.ndim != 2 or f_m.ndim != 2:
        raise ValueError("f_q and f_m must be 2D arrays")
    if f_m.shape[0] != y_m.shape[0]:
        raise ValueError("f_m and y_m must have the same number of rows")
    if f_q.shape[1] != f_m.shape[1]:
        raise ValueError("f_q and f_m must have the same feature dimension")

    f_q = F.normalize(f_q, p=2, dim=-1, eps=1e-12)
    f_m = F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    k = int(k or (int(y_m.max().item()) + 1))

    try:
        logits = torch.zeros((f_q.shape[0], k), device=device, dtype=dtype)
        logits_on_cpu = False
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logits = torch.zeros((f_q.shape[0], k), device="cpu", dtype=dtype)
        logits_on_cpu = True
    same_aligned = bool(leave_one_out and f_q.shape[0] == f_m.shape[0])

    def build_q_block(q_block, q_start, q_end, mem_batch):
        block_logits = torch.zeros((q_end - q_start, k), device=device, dtype=dtype)
        for m_start in range(0, f_m.shape[0], int(mem_batch)):
            m_end = min(m_start + int(mem_batch), f_m.shape[0])
            sim = q_block @ f_m[m_start:m_end].T
            affinity = torch.exp(-gamma * (1.0 - sim)).to(dtype)
            if same_aligned:
                lo = max(q_start, m_start)
                hi = min(q_end, m_end)
                if lo < hi:
                    rows = torch.arange(lo, hi, device=device) - q_start
                    cols = torch.arange(lo, hi, device=device) - m_start
                    affinity[rows, cols] = 0.0
            labels = y_m[m_start:m_end].view(1, -1).expand(q_end - q_start, -1)
            block_logits.scatter_add_(1, labels, affinity)
        return block_logits

    def build_q_block_with_oom_fallback(q_block, q_start, q_end, mem_batch):
        mem_batch = int(mem_batch)
        while True:
            try:
                return build_q_block(q_block, q_start, q_end, mem_batch)
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if mem_batch <= 1:
                    raise
                mem_batch = max(1, mem_batch // 2)

    with torch.no_grad():
        for q_start in range(0, f_q.shape[0], int(block_size)):
            q_end = min(q_start + int(block_size), f_q.shape[0])
            q_block = f_q[q_start:q_end]
            if memory_batch_size is not None:
                block_logits = build_q_block_with_oom_fallback(q_block, q_start, q_end, int(memory_batch_size))
            else:
                try:
                    block_logits = build_q_block(q_block, q_start, q_end, f_m.shape[0])
                except torch.cuda.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    block_logits = build_q_block_with_oom_fallback(
                        q_block, q_start, q_end, int(fallback_memory_batch_size)
                    )
            logits[q_start:q_end] = block_logits.cpu() if logits_on_cpu else block_logits

    return logits


def normalize_cache_logits(logits: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return logits / torch.clamp(logits.sum(dim=dim, keepdim=True), min=float(eps))


def build_sample_memory_cache_probs(*args, **kwargs):
    logits = build_sample_memory_cache_logits(*args, **kwargs)
    return normalize_cache_logits(logits, dim=1)


def build_sample_memory_cache_probs_gamma_grid(
    f_q: np.array,
    f_m: np.array,
    y_m: np.array,
    gammas,
    k=None,
    block_size=512,
    memory_batch_size=65536,
    leave_one_out=False,
    device="cpu",
    dtype=torch.float32,
):
    """Build exact cache probabilities for several gammas while reusing similarities.

    Query features stay on CPU and are streamed by block. This keeps full-data
    audits feasible while computing the expensive query-memory similarities
    only once for the entire gamma grid.
    """
    gammas = tuple(float(gamma) for gamma in gammas)
    if not gammas or len(set(gammas)) != len(gammas):
        raise ValueError("gammas must be a non-empty sequence of unique values")

    f_q_np = np.asarray(f_q)
    f_m_tensor = F.normalize(
        torch.from_numpy(np.asarray(f_m)).to(device=device, dtype=dtype),
        p=2,
        dim=-1,
        eps=1e-12,
    )
    y_m_tensor = torch.from_numpy(np.asarray(y_m)).to(device=device, dtype=torch.long).reshape(-1)
    if f_q_np.ndim != 2 or f_m_tensor.ndim != 2:
        raise ValueError("f_q and f_m must be 2D arrays")
    if f_m_tensor.shape[0] != y_m_tensor.shape[0]:
        raise ValueError("f_m and y_m must have the same number of rows")
    if f_q_np.shape[1] != f_m_tensor.shape[1]:
        raise ValueError("f_q and f_m must have the same feature dimension")

    k = int(k or (int(y_m_tensor.max().item()) + 1))
    outputs = {
        gamma: torch.empty((f_q_np.shape[0], k), device="cpu", dtype=torch.float32)
        for gamma in gammas
    }
    same_aligned = bool(leave_one_out and f_q_np.shape[0] == f_m_tensor.shape[0])

    with torch.no_grad():
        for q_start in range(0, f_q_np.shape[0], int(block_size)):
            q_end = min(q_start + int(block_size), f_q_np.shape[0])
            q_block = F.normalize(
                torch.from_numpy(np.asarray(f_q_np[q_start:q_end])).to(device=device, dtype=dtype),
                p=2,
                dim=-1,
                eps=1e-12,
            )
            block_logits = {
                gamma: torch.zeros((q_end - q_start, k), device=device, dtype=dtype)
                for gamma in gammas
            }
            for m_start in range(0, f_m_tensor.shape[0], int(memory_batch_size)):
                m_end = min(m_start + int(memory_batch_size), f_m_tensor.shape[0])
                sim = q_block @ f_m_tensor[m_start:m_end].T
                labels = y_m_tensor[m_start:m_end].view(1, -1).expand(q_end - q_start, -1)
                for gamma in gammas:
                    affinity = torch.exp(-gamma * (1.0 - sim))
                    if same_aligned:
                        lo = max(q_start, m_start)
                        hi = min(q_end, m_end)
                        if lo < hi:
                            rows = torch.arange(lo, hi, device=device) - q_start
                            cols = torch.arange(lo, hi, device=device) - m_start
                            affinity[rows, cols] = 0.0
                    block_logits[gamma].scatter_add_(1, labels, affinity)
            for gamma in gammas:
                probs = normalize_cache_logits(block_logits[gamma], dim=1)
                outputs[gamma][q_start:q_end] = probs.to(device="cpu", dtype=torch.float32)
    return outputs


def build_prototype_cache_logits(
    f_q: np.array,
    f_m: np.array,
    y_m: np.array,
    gamma: torch.Tensor = None,
    k=None,
    leave_one_out=False,
    device="cpu",
    dtype=torch.float32,
):
    """Build prototype-memory cache logits as a torch Tensor.

    Each class prototype is the mean feature of that class, then the same
    heat-kernel form is applied to query-prototype similarities.
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device, dtype=torch.long).reshape(-1)

    if gamma is None:
        raise ValueError("gamma must be provided")
    gamma = float(torch.as_tensor(gamma).reshape(-1)[0].item())
    if f_q.ndim != 2 or f_m.ndim != 2:
        raise ValueError("f_q and f_m must be 2D arrays")
    if f_m.shape[0] != y_m.shape[0]:
        raise ValueError("f_m and y_m must have the same number of rows")
    if f_q.shape[1] != f_m.shape[1]:
        raise ValueError("f_q and f_m must have the same feature dimension")

    f_q = F.normalize(f_q, p=2, dim=-1, eps=1e-12)
    f_m = F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    k = int(k or (int(y_m.max().item()) + 1))

    counts = torch.bincount(y_m, minlength=k).to(dtype)
    sums = torch.zeros((k, f_m.shape[1]), device=device, dtype=dtype)
    sums.scatter_add_(0, y_m.view(-1, 1).expand(-1, f_m.shape[1]), f_m.to(dtype))
    proto_sim_sum = f_q.to(dtype) @ sums.T
    proto_sim = proto_sim_sum / torch.clamp(counts.view(1, -1), min=1e-12)

    if leave_one_out and f_q.shape[0] == f_m.shape[0]:
        own = y_m
        denom = counts[own] - 1.0
        ok = denom > 0
        row = torch.arange(f_q.shape[0], device=device)
        proto_sim[row[ok], own[ok]] = (proto_sim_sum[row[ok], own[ok]] - 1.0) / denom[ok]
        proto_sim[row[~ok], own[~ok]] = 0.0

    return torch.exp(-gamma * (1.0 - proto_sim)).to(dtype)


def build_prototype_cache_probs(*args, **kwargs):
    logits = build_prototype_cache_logits(*args, **kwargs)
    return normalize_cache_logits(logits, dim=1)
