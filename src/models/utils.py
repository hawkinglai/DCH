import torch

def average_response_torch(p_a: torch.Tensor, p_b: torch.Tensor, eps=1e-12):
    """Average two cache probability tensors and normalize over classes.

    Supports both ``[num_query, num_classes]`` and
    ``[num_gammas, num_query, num_classes]`` tensors.
    """
    if p_a.shape != p_b.shape:
        raise ValueError(f"p_a and p_b must have the same shape, got {tuple(p_a.shape)} and {tuple(p_b.shape)}")
    out = 0.5 * p_a + 0.5 * p_b
    return out / torch.clamp(out.sum(dim=-1, keepdim=True), min=float(eps))

def directed_reassign_matrix(p: torch.Tensor):
    n, k = p.shape
    dtype, device = p.dtype, p.device
    hard_assignments = torch.argmax(p, dim=-1)
    q_row = p.clone()
    q_row[torch.arange(n), hard_assignments] = 0.0
    # normalize
    q_row = q_row / torch.clamp(q_row.sum(dim=-1, keepdim=True), min=float(1e-12))
    q = torch.zeros((k, k), device=device, dtype=dtype)
    q.scatter_add_(0, hard_assignments.view(-1, 1).expand(-1, k), q_row)

    counts = torch.bincount(hard_assignments, minlength=k).to(device=device, dtype=dtype)
    q = q / torch.clamp(counts.view(-1, 1), min=1.0)
    q.fill_diagonal_(0.0)
    return q

def debias_subtractive(q: torch.Tensor, p: torch.Tensor):
    """
    Subtract the average response of each class from the corresponding column of q, then normalize each row to [0, 1].
    """
    pi = torch.mean(p, dim=0)
    out = torch.clamp(q - pi.view(1, -1), min=0.0)
    out.fill_diagonal_(0.0)

    row_max = torch.clamp(out.max(dim=-1, keepdim=True).values, min=1e-12)
    out = out / row_max
    out.fill_diagonal_(0.0)
    return out