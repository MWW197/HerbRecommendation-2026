from mixup_data import args
from torch.nn import functional as F
import graph_fusion as m
import numpy as np
import torch

def examples(pack, mask, mix):
    q, n, t, a, u = pack
    q = m.queries_on(q, 'cuda')
    mass = n + mask * a
    ids = (mass[:, 0] > 0).nonzero().flatten().cuda()
    s = q.symptom_sets[ids]
    e = q.evidence[ids]
    j = q.item_ids[ids]
    y = ((t + mask * u) / mass.clamp_min(1e-06)).cuda()[ids] - e[:, :, 0]
    w = mass.cuda()[ids] * (1 + 2 * (-e[:, :, m.gnn.FEATURE_NAMES.index('log_kernel_rank')]).exp())
    z = F.normalize(s, dim=1)
    val, other = (z @ z.T).fill_diagonal_(0).max(1)
    lookup = torch.full((len(s), 805), -1, device='cuda', dtype=torch.long)
    lookup.scatter_(1, j, torch.arange(j.shape[1], device='cuda').expand_as(j))
    col = lookup[other].gather(1, j)
    valid = (col >= 0) & (val[:, None] > 0)
    col = col.clamp_min(0)
    return (q.graph, s, j, e, y, w, other, col, valid)

def fit(vec, packs, pools):
    specs = {'mix2': (0, 0.45, [16])}
    result = {}
    for name, (mask, mix, epochs) in specs.items():
        torch.manual_seed(2026)
        rng = np.random.default_rng(2026)
        model = m.gnn.HerbGraphRanker(*vec, 64).cuda()
        train = [examples(pack, mask, mix) for pack in packs]
        flat = torch.cat([f[3].flatten(0, 1) for f in train])
        model.evidence_mean.copy_(flat.mean(0))
        model.evidence_scale.copy_(flat.std(0, correction=0).clamp_min(0.001))
        del flat
        opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.02, fused=True)
        for epoch in range(1, max(epochs) + 1):
            model.train()
            for i in rng.permutation(4):
                graph, s, j, e, y, w, other, col, valid = train[i]
                for r in torch.as_tensor(rng.permutation(len(s)), device='cuda').split(256):
                    opt.zero_grad(set_to_none=True)
                    enc = model.encode_graph(graph)
                    pred = model(enc, s[r], j[r], e[r])
                    loss = ((pred - y[r]).square() * w[r]).sum() / w[r].sum()
                    if mix:
                        o = other[r]
                        q = torch.rand(len(r), 1, device='cuda') * 0.4 + 0.1
                        mixed = F.normalize(s[r], p=1, dim=1) * (1 - q) + F.normalize(s[o], p=1, dim=1) * q
                        paired = e[o[:, None], col[r]]
                        evidence = e[r] * (1 - q[:, :, None]) + paired * q[:, :, None]
                        target = y[r] * (1 - q) + y[o[:, None], col[r]] * q
                        weight = valid[r] * torch.minimum(w[r], w[o[:, None], col[r]])
                        pred2 = model(enc, mixed, j[r], evidence)
                        loss = loss + mix * ((pred2 - target).square() * weight).sum() / weight.sum().clamp_min(1)
                    loss.backward()
                    opt.step()
            if epoch in epochs:
                key = f'{name}_{epoch}'
                result[key] = m.score_graph(model, pools, args)
    return result['mix2_16']
