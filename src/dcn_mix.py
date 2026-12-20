from torch.nn import functional as F
import dcn as old
import torch
import torch.nn as nn

def counts(x):
    return (x[:, :390] > 0).sum(1).clamp_max(4)

class Cross(nn.Module):

    def __init__(self, k, r, temp):
        super().__init__()
        self.k = k
        self.temp = temp
        self.gate = nn.Linear(128, k)
        self.down = nn.Linear(128, k * r, bias=False)
        self.inner = nn.Parameter(torch.randn(k, r, r) / r ** 0.5)
        self.up = nn.Parameter(torch.randn(k, r, 128) * (0.55 / r ** 0.5))
        self.bias = nn.Parameter(torch.zeros(128))

    def forward(self, x, z):
        gate = (self.gate(z) / self.temp).softmax(-1)
        v = self.down(z).reshape(len(z), self.k, -1).transpose(0, 1).tanh()
        u = torch.bmm(torch.bmm(v, self.inner).tanh(), self.up).transpose(0, 1)
        return z + x * (self.bias + (gate[:, :, None] * u).sum(1))

class Mix(old.Model):

    def __init__(self, width, depth, drop, k, r, temp):
        super().__init__(width, 'mix', 0, drop)
        self.layers = nn.ModuleList([Cross(k, r, temp) for _ in range(depth)])

    def forward(self, x):
        a = F.normalize((x[:, :390] > 0).float())
        f = a @ self.emb
        h = self.deep(torch.cat([f, x[:, 390:]], 1))
        z = start = self.norm(f)
        for layer in self.layers:
            z = layer(start, z)
        return self.linear(a) + self.out(torch.cat([h, z], 1))

def fit(d, spec, epochs):
    kind, depth, k, rank, temp, drop, alpha, balance = spec
    x, q, idx = (d['x'], d['q'], d['index'])
    n = torch.bincount(idx).float()
    agg = x.new_zeros(len(x), 805).index_add_(0, idx, d['labels'])
    teacher = F.normalize(d['soft'], p=1, dim=1)
    mass = d['soft'].sum(1, keepdim=True).clamp(0.4, 1.6)
    xc, qc = (counts(x), counts(q))
    result = {e: torch.zeros_like(agg[:1]).expand(len(q), -1).clone() for e in epochs}
    seeds = (41, 233, 587, 809) if kind == 'hetero' else (41, 233)
    groups = [2, 3, 4] if kind == 'adapt' else [0]
    for group in groups:
        train = xc == group if group else xc > 0
        test = qc == group if group else qc > 0
        assert train.any() and test.any()
        for j, seed in enumerate(seeds):
            torch.manual_seed(seed + group * 1000)
            if kind == 'hetero':
                net = old.Model(x.shape[1], 'dcn', max(1, depth + [-1, 0, 1, 0][j]), drop + [0, -0.06, 0, 0.06][j]).cuda()
            else:
                net = Mix(x.shape[1], depth, drop, k, rank, temp).cuda()
            with torch.no_grad():
                net.out.bias.copy_((agg.sum(0) + 0.02).log())
            phases = [(train, test, max(epochs), 0.0026, True)]
            if kind == 'adapt':
                phases = [(xc > 0, qc > 0, 24, 0.0026, False), (train, test, max(epochs), 0.00075, True)]
            for tx, tq, end, lr, last in phases:
                inputs = torch.cat([x[tx], q[tq]]) if alpha else x[tx]
                target, nt = (agg[tx], n[tx])
                w = nt.pow(-balance)
                w /= w @ nt
                target = target * w[:, None]
                if alpha:
                    target = torch.cat([target, teacher[tq] * (alpha / len(q[tq]))])
                opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.035)
                for e in range(1, end + 1):
                    net.train()
                    loss = -(net(inputs).log_softmax(1) * target).sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2)
                    opt.step()
                    if last and e in epochs:
                        net.eval()
                        with torch.no_grad():
                            result[e][test] += net(q[test]).softmax(1) * mass[test] / len(seeds)
    return result

class Context(old.Context):

    def __init__(self, d):
        super().__init__(d)
        qc = counts(d['q'])
        self.m.update(two=qc == 2, three=qc == 3, four=qc == 4)
        assert self.b.isfinite().all()
        self.local = {}

    def assoc(self, key):
        power, smooth, k = key
        if tuple(key) in self.cache:
            return self.cache[tuple(key)]
        if power not in self.local:
            d = self.d
            y = (d['labels'] > 0).float()
            x = F.normalize((d['x'][:, :390] > 0).float())
            q = F.normalize((d['q'][:, :390] > 0).float())
            scores = (q @ x.T).clamp(0, 1).pow(power)
            parts = []
            for sl in range(0, len(q), 48):
                ids = self.ids[sl:sl + 48]
                w = scores[sl:sl + 48, d['index']]
                a = y.T[ids]
                c = torch.bmm(a[:, :6] * w[:, None, :], a.transpose(1, 2))
                parts.append((c, (a @ w[:, :, None]).squeeze(2), w.sum(1)))
            self.local[power] = tuple((torch.cat(z) for z in zip(*parts)))
        joint, marginal, total = self.local[power]
        ix = self.ids
        anchor = ix[:, :k]
        prior = self.co[anchor[:, :, None], ix[:, None, :]] / self.count[anchor][:, :, None].clamp_min(1)
        cond = (joint[:, :k] + smooth * prior) / (marginal[:, :k, None] + smooth)
        marginal = (marginal + smooth * self.count[ix] / self.N) / (total[:, None] + smooth)
        effect = (cond - marginal[:, None, :]).masked_fill(anchor[:, :, None] == ix[:, None, :], 0)
        weight = F.normalize(self.b[:, :k].float().clamp_min(0), p=1, dim=1)
        z = (effect * weight[:, :, None]).sum(1) / (1 - F.pad(weight, (0, 20 - k))).clamp_min(0.15)
        r = z[:, 2:]
        z = ((z - r.mean(1, keepdim=True)) / r.std(1, keepdim=True).clamp_min(0.005)).clamp(-2.5, 2.5)
        self.cache[tuple(key)] = z.double()
        return self.cache[tuple(key)]
