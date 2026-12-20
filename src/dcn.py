from torch.nn import functional as F
import local_ridge as ls
import torch
import torch.nn as nn

class Model(nn.Module):

    def __init__(self, width, arch, depth, drop):
        super().__init__()
        self.arch = arch
        self.emb = nn.Parameter(torch.randn(390, 128) * 0.09)
        self.linear = nn.Linear(390, 805, bias=False)
        self.deep = nn.Sequential(nn.Linear(128 + width - 390, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(drop), nn.Linear(224, 128), nn.LayerNorm(128), nn.GELU())
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(128, 48, bias=False), nn.Linear(48, 128)) for _ in range(depth)])
        self.norm = nn.LayerNorm(128)
        self.out = nn.Linear(256, 805)

    def forward(self, x):
        a = F.normalize((x[:, :390] > 0).float())
        f = a @ self.emb
        h = self.deep(torch.cat([f, x[:, 390:]], 1))
        start = self.norm(f)
        z = start
        for layer in self.layers:
            z = z + start * layer(z)
        return self.linear(a) + self.out(torch.cat([h, z], 1))

def fit(d, spec, epochs):
    arch, depth, drop, alpha, balance = spec
    x, q = (d['x'], d['q'])
    y = d['labels']
    idx = d['index']
    n = torch.bincount(idx).float()
    agg = x.new_zeros(len(x), 805).index_add_(0, idx, y)
    w = n.pow(-balance)
    w /= w @ n
    teacher = F.normalize(d['base'].float().clamp_min(0), p=1, dim=1)
    mass = d['base'].sum(1, keepdim=True).float().clamp(0.4, 1.6)
    result = {}
    for seed in (127, 311):
        torch.manual_seed(seed)
        net = Model(x.shape[1], arch, depth, drop).cuda()
        with torch.no_grad():
            net.out.bias.copy_((agg.sum(0) + 0.02).log())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.035)
        for e in range(1, max(epochs) + 1):
            net.train()
            pred = net(x)
            loss = -((pred.log_softmax(1) * agg).sum(1) * w).sum()
            if alpha:
                loss -= alpha * (net(q).log_softmax(1) * teacher).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            if e in epochs:
                net.eval()
                with torch.no_grad():
                    result[e] = result.get(e, 0) + 0.5 * net(q).softmax(1) * mass
    return result

class Context:

    def __init__(self, d):
        self.d = d
        self.base = d['base']
        self.m = ls.masks(d)
        self.m['three'] = (d['q'][:, :390] > 0).sum(1) >= 3
        self.m['multi_new'] = self.m['multi'] & self.m['new']
        self.m['multi_seen'] = self.m['multi'] & self.m['seen']
        self.ids = self.base.argsort(dim=1, descending=True, stable=True)[:, :20]
        self.b = self.base.gather(1, self.ids)
        self.anchor = self.b[:, :2]
        y = (d['labels'] > 0).float()
        self.co = y.T @ y
        self.count = y.sum(0)
        self.N = len(y)
        self.cache = {}

    def score(self, p, key, rate, level):
        v = self.b if p is None else self.b.lerp(p.gather(1, self.ids).double(), rate)
        if level:
            v = v.clone()
            v[:, 2:] += level * self.b[:, 4:5].clamp_min(0) * self.assoc(key)[:, 2:]
            v[:, 2:] = torch.minimum(v[:, 2:], v[:, :2].amin(1, keepdim=True) - 1e-10)
        return v

    def output(self, p, opt):
        spec, ep, key, m, w, level = opt
        z = self.score(p, key, w, level)
        v = self.base.clone()
        mask = self.m[m]
        local = torch.full_like(v, -torch.inf).scatter_(1, self.ids, z)
        v[mask] = local[mask]
        return v
