from torch.nn import functional as F
import torch
import torch.nn as nn

def inputs(d):

    def feature(x):
        return torch.cat([F.normalize(x), 0.7 * F.normalize(x @ d.emb)], 1)
    x = feature(d.x)
    q = feature(d.q)
    y = d.y
    z = F.normalize(y / (y.mean(0) + 0.02) ** 0.25)
    gen = torch.Generator(device='cuda').manual_seed(78)
    c = z[torch.randperm(len(z), generator=gen, device='cuda')[:48]]
    for _ in range(10):
        cls = (z @ c.T).argmax(1)
        c = F.normalize(F.one_hot(cls, 48).float().T @ z)
    length = torch.bucketize(y.sum(1), y.new_tensor([2, 4, 6, 9, 13]))
    return (x, q, cls, length)

class Net(nn.Module):

    def __init__(self, width, k, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU())
        self.head = nn.Linear(192, 805)
        self.aux = nn.Linear(192, 54)
        self.adv = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Linear(64, k))

def fitnet(d, inputs_, spec, epochs, seed):
    kind, k, scale, drop = spec
    torch.manual_seed(seed)
    x, q, cls, length = inputs_
    model = Net(x.size(1), k, drop).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
    idx = d.index
    y = d.labels
    prior = (y.mean(0) + 0.0001).log()
    with torch.no_grad():
        model.head.bias.copy_(prior)
    out = {}
    for ep in range(1, max(epochs) + 1):
        model.train()
        h = model.net(x)
        logp = model.head(h).log_softmax(1)
        per = -(logp[idx] * y).sum(1) / y.sum(1)
        loss = per.mean()
        if kind in ('multitask', 'dg_aux'):
            aux = model.aux(h)[idx]
            weight = scale if kind == 'multitask' else 0.15
            loss = loss + weight * (F.cross_entropy(aux[:, :48], cls) + F.cross_entropy(aux[:, 48:], length))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if ep in epochs:
            model.eval()
            with torch.no_grad():
                h = model.net(q)
                scores = model.head(h).softmax(1)
                if kind in ('multitask', 'dg_aux'):
                    scores *= model.aux(h)[:, 48:].softmax(1) @ x.new_tensor([0.48, 0.83, 1.04, 1.22, 1.38, 1.55])[:, None]
                out[ep] = scores
    return out

def neural(d, inp, spec, epochs):
    sums = {}
    for seed in [101, 303]:
        for ep, p in fitnet(d, inp, spec, epochs, seed).items():
            sums[ep] = sums.get(ep, 0) + p / 2
    return {ep: (p - d.b).float() for ep, p in sums.items()}
