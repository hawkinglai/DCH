import torch
import numpy as np
import torch.nn.functional as F
import argparse


def build_sample_memory_cache_logits(
    f_q: np.array,
    f_m: np.array,
    y_m: np.array,
    gammas: torch.Tensor = None,
    k=None,
    block_size=512,
    memory_batch_size=None,
    fallback_memory_batch_size=65536,
    leave_one_out=False,
    device="cpu",
    dtype=torch.float32,
    if_probs=False,
):
    """Build sample-memory cache logits as a torch Tensor.

    S = F_q @ F_m.T
    A = exp(-gamma * (1 - S))
    Z[..., c] = sum_{memory label == c} A
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device, dtype=torch.long).reshape(-1)

    if gammas is None:
        raise ValueError("gammas must be provided")
    gammas = torch.as_tensor(gammas, device=device, dtype=dtype).reshape(-1)
    if gammas.numel() == 0:
        raise ValueError("gammas must be nonempty")
    if f_q.ndim != 2 or f_m.ndim != 2:
        raise ValueError("f_q and f_m must be 2D arrays")
    if f_m.shape[0] != y_m.shape[0]:
        raise ValueError("f_m and y_m must have the same number of rows")
    if f_q.shape[1] != f_m.shape[1]:
        raise ValueError("f_q and f_m must have the same feature dimension")

    f_q = F.normalize(f_q, p=2, dim=-1, eps=1e-12)
    f_m = F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    # safty for subset of classes
    k = int(k or (int(y_m.max().item()) + 1))

    # a tensor with shape ``[num_gammas, num_query, num_classes]``
    try:
        z = torch.zeros((gammas.numel(), f_q.shape[0], k), device=device, dtype=dtype)
        z_on_cpu = False
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        z = torch.zeros((gammas.numel(), f_q.shape[0], k), device="cpu", dtype=dtype)
        z_on_cpu = True
    same_aligned = bool(leave_one_out and f_q.shape[0] == f_m.shape[0])

    def build_q_block(q_block, q_start, q_end, mem_batch):
        z_block = torch.zeros((gammas.numel(), q_end - q_start, k), device=device, dtype=dtype)
        for m_start in range(0, f_m.shape[0], int(mem_batch)):
            m_end = min(m_start + int(mem_batch), f_m.shape[0])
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
        return z_block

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
            q_end = min(q_start + block_size, f_q.shape[0])
            q_block = f_q[q_start:q_end]
            if memory_batch_size is not None:
                z_block = build_q_block_with_oom_fallback(q_block, q_start, q_end, int(memory_batch_size))
            else:
                try:
                    z_block = build_q_block(q_block, q_start, q_end, f_m.shape[0])
                except torch.cuda.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    z_block = build_q_block_with_oom_fallback(
                        q_block, q_start, q_end, int(fallback_memory_batch_size)
                    )
            z[:, q_start:q_end] = z_block.cpu() if z_on_cpu else z_block
    
    if if_probs:  z = z / torch.clamp(z.sum(dim=2, keepdim=True), min=float(1e-12))
    return z

def build_prototype_cache_logits(
    f_q: np.array,
    f_m: np.array,
    y_m: np.array,
    gamma: torch.Tensor = None,
    k=None,
    leave_one_out=False,
    device="cpu",
    dtype=torch.float32,
    if_probs=False,
):
    """Build prototype-memory cache logits as a torch Tensor.

    Each class prototype is the mean feature of that class, then the same
    heat-kernel form is applied to query-prototype similarities.
    """
    f_q = torch.from_numpy(f_q).to(device=device, dtype=dtype)
    f_m = torch.from_numpy(f_m).to(device=device, dtype=dtype)
    y_m = torch.from_numpy(y_m).to(device=device, dtype=torch.long).reshape(-1)

    # We don't search gamma here, the gamma is equal to the best gamma searched in the sample-memory cache logits, which is a single value.
    if gamma is None:
        raise ValueError("gamma must be provided")
    gamma = float(torch.as_tensor(gamma).reshape(-1)[0].item())
    if f_q.ndim != 2 or f_m.ndim != 2:
        raise ValueError("f_q and f_m must be 2D arrays")
    if f_m.shape[0] != y_m.shape[0]:
        raise ValueError("f_m and y_m must have the same number of rows")
    if f_q.shape[1] != f_m.shape[1]:
        raise ValueError("f_q and f_m must have the same feature dimension")
    
    f_q, f_m = F.normalize(f_q, p=2, dim=-1, eps=1e-12), F.normalize(f_m, p=2, dim=-1, eps=1e-12)
    # safty for subset of classes
    k = int(k or (int(y_m.max().item()) + 1))

    counts = torch.bincount(y_m, minlength=k).to(dtype)
    sums = torch.zeros((k, f_m.shape[1]), device=device, dtype=dtype)
    sums.scatter_add_(0, y_m.view(-1, 1).expand(-1, f_m.shape[1]), f_m.to(dtype))
    z_sum = f_q.to(dtype) @ sums.T
    z = z_sum / torch.clamp(counts.view(1, -1), min=1e-12)

    if leave_one_out and f_q.shape[0] == f_m.shape[0]:
        own = y_m
        denom = counts[own] - 1.0
        ok = denom > 0
        row = torch.arange(f_q.shape[0], device=device)
        z[row[ok], own[ok]] = (z_sum[row[ok], own[ok]] - 1.0) / denom[ok]
        z[row[~ok], own[~ok]] = 0.0

    z = torch.exp(-gamma * (1.0 - z)).to(dtype)
    if if_probs:
        z = z / torch.clamp(z.sum(dim=1, keepdim=True), min=float(1e-12))
    return z



def _dummy_oom_test():
    parser = argparse.ArgumentParser(description="Dummy CUDA OOM fallback test for cache logits.")
    parser.add_argument("--memory", type=int, default=2_700_000)
    parser.add_argument("--query", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--classes", type=int, default=1103)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--fallback-memory-batch-size", type=int, default=65_536)
    parser.add_argument("--gammas", type=float, nargs="+", default=[2.0, 5.0])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; run this dummy on the GPU server.")

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    torch.manual_seed(args.seed)
    print(
        "dummy config:",
        {
            "memory": args.memory,
            "query": args.query,
            "dim": args.dim,
            "classes": args.classes,
            "block_size": args.block_size,
            "fallback_memory_batch_size": args.fallback_memory_batch_size,
            "gammas": args.gammas,
            "device": args.device,
            "dtype": args.dtype,
        },
    )

    # Keep feature generation on CPU, then let the function move arrays to GPU.
    # This matches the np.array input contract used by the experiment pipeline.
    f_m = torch.rand(args.memory, args.dim, dtype=torch.float32).numpy()
    f_q = torch.rand(args.query, args.dim, dtype=torch.float32).numpy()
    y_m = torch.randint(0, args.classes, (args.memory,), dtype=torch.long).numpy()
    gammas = torch.tensor(args.gammas, dtype=torch.float32)

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    z = build_sample_memory_cache_logits(
        f_q,
        f_m,
        y_m,
        gammas=gammas,
        k=args.classes,
        block_size=args.block_size,
        memory_batch_size=None,
        fallback_memory_batch_size=args.fallback_memory_batch_size,
        leave_one_out=False,
        device=args.device,
        dtype=dtype,
        if_probs=False,
    )

    print("output:", tuple(z.shape), z.device, z.dtype, "finite:", bool(torch.isfinite(z).all().item()))
    if args.device.startswith("cuda"):
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        reserved_gib = torch.cuda.max_memory_reserved() / 1024**3
        print(f"cuda peak allocated GiB: {peak_gib:.2f}")
        print(f"cuda peak reserved GiB: {reserved_gib:.2f}")


if __name__ == "__main__":
    _dummy_oom_test()
