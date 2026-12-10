"""Self-contained t-FCW features (see NOTICE.md, CONFIG.json). No labels, no learned parameters, no cross-sample statistics."""
import torch
from pointnet2_ops import pointnet2_utils
def _idx(p, i): b = torch.arange(p.shape[0], device=p.device).view(-1, *[1] * (i.dim() - 1)).expand_as(i); return p[b, i]
def _sqd(a, b): return -2 * a @ b.transpose(1, 2) + (a ** 2).sum(-1, keepdim=True) + (b ** 2).sum(-1).unsqueeze(1)
def geobp(x):  # x: B,N,3 -> B,N,14 ; second neighbour index 2 (index 0 is the point itself)
    nn = _sqd(x, x).topk(3, dim=-1, largest=False)[1]; n = _idx(x, nn); e1, e2 = n[:, :, 1] - x, n[:, :, 2] - x; return torch.cat([x, torch.cross(e1, e2, dim=-1), e1.norm(dim=-1, keepdim=True), e2.norm(dim=-1, keepdim=True), e1, e2], -1)
def group(xyz, m, k, surface):
    new = _idx(xyz, pointnet2_utils.furthest_point_sample(xyz.contiguous(), m).long()); src, q = (xyz, new) if surface == "knnxyz" else (geobp(xyz), geobp(new)); g = _idx(src, _sqd(q, src).topk(k, dim=-1, largest=False, sorted=False)[1]); c = q.unsqueeze(2); std = torch.std(g - c, dim=[1, 2, 3], keepdim=True)
    return new, torch.cat([(g - c) / (std + 1e-5), q.unsqueeze(2).expand(-1, -1, k, -1), torch.cdist(g, c, p=2)], -1)
def fcw(x, rescale, metric=2):
    x = x / (torch.std(x, dim=-2, keepdim=True) + 1e-5); d = torch.cdist(x, x, p=metric); i = torch.arange(d.shape[1] - 1, device=d.device); d[:, i, i + 1] *= rescale; return d
pool = lambda x: x.max(-1)[0] + x.mean(-1)
@torch.no_grad()
def features(xyz, pts=(1024, 512, 256, 128), ks=(66, 66, 66, 66), rescale=0.8, metric=2, surface="knnxyz"):
    out = []
    for p, k in zip(pts, ks):
        xyz, g = group(xyz, p // 2, k, surface); b, n, _, d = g.shape; out.append(fcw(pool(g.permute(0, 3, 1, 2)), rescale, metric).flatten(1)); l = fcw(g.permute(0, 1, 3, 2).reshape(-1, d, k), rescale, metric); out.append(pool(l.flatten(1).reshape(b, n, -1).permute(0, 2, 1)))
    f = torch.cat(out, -1); return f / f.norm(dim=-1, keepdim=True)
