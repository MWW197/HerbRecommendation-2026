from torch.nn import functional as F
import torch
import torch.nn as nn

class Experts(nn.Module):

    def __init__(self, n, arch, drop):
        super().__init__()
        self.arch = arch
        self.stem = nn.Sequential(nn.Linear(n, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(drop))
        self.block = nn.Linear(192, 6 * 96)
        self.gates = nn.Linear(192, 24 if arch == 'mmoe' else 18)
        if arch == 'ple':
            self.private = nn.Parameter(torch.randn(4, 96, 96) * 0.1)
            self.shared = nn.Linear(96, 192)
            self.last = nn.Linear(96, 3)
        self.heads = nn.ModuleList([nn.Linear(96, n) for n in [805, 805, 48, 6]])
        self.norm = nn.LayerNorm(96)

    def forward(self, x):
        h = self.stem(x)
        a = F.gelu(self.block(h).view(-1, 6, 96))
        gates = self.gates(h)
        if self.arch == 'mmoe':
            v = gates.view(-1, 4, 6).softmax(2) @ a
        else:

            def mix(g, shared, own):
                p = g.view(-1, 4, 3).softmax(2)
                return p[:, :, :2] @ shared + p[:, :, 2:] * own
            task = mix(gates[:, :12], a[:, :2], a[:, 2:])
            common = (gates[:, 12:].softmax(1)[:, None, :] @ a).squeeze(1)
            shared = F.gelu(self.shared(common).view(-1, 2, 96))
            own = F.gelu(torch.einsum('btd,tdh->bth', task, self.private))
            v = mix(self.last(task), shared, own)
        v = self.norm(v)
        return [head(v[:, i]) for i, head in enumerate(self.heads)]

def targets(d, bal):
    idx = d['index']
    n = len(d['x'])
    y = d['labels']
    a = d['solo'][idx]
    w = torch.ones_like(idx, dtype=torch.float)
    if bal:
        env = d['source'] * bal // d['end']
        combo = idx * bal + env
        w = (1 + torch.bincount(combo)[combo].float()).rsqrt()
        denom = w.new_zeros(n).index_add_(0, idx, w)
        w *= torch.bincount(idx)[idx] / denom[idx]

    def agg(v, weight):
        return v.new_zeros(n, v.size(1)).index_add_(0, idx, v * weight[:, None]) / weight.sum()
    return [agg(y, w), agg(y, w * a), agg(F.one_hot(d['cls'], 48).float(), w), agg(F.one_hot(d['length'], 6).float(), w)]

def fit(d, spec, epochs, seed):
    arch, mode, bal, drop = spec
    torch.manual_seed(seed)
    x = d['x']
    net = Experts(x.shape[1], arch, drop).cuda()
    ts = targets(d, bal)
    with torch.no_grad():
        for h, t in zip(net.heads, ts):
            h.bias.copy_((t.sum(0) + 1e-05).log())
    logvar = nn.Parameter(x.new_zeros(4))
    opt = torch.optim.AdamW([*net.parameters(), logvar], lr=0.003, weight_decay=0.02)
    coef = x.new_tensor([1.0, 0.65, 0.2, 0.2])
    wt = coef.clone()
    out = {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        logits = net(x)
        losses = torch.stack([-(t * v.log_softmax(1)).sum() for t, v in zip(ts, logits)])
        loss = wt @ losses
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        if epoch in epochs:
            net.eval()
            with torch.no_grad():
                a, b, _, l = net(d['q'])
                mass = l.softmax(1) @ x.new_tensor([0.48, 0.83, 1.04, 1.22, 1.38, 1.55])[:, None]
                out[epoch] = torch.stack([a.softmax(1) * mass, b.softmax(1) * mass])
    return out

def train(d, spec, epochs, seeds=(127, 311)):
    out = {}
    for seed in seeds:
        for ep, v in fit(d, spec, epochs, seed).items():
            out[ep] = out.get(ep, 0) + v / len(seeds)
    return out

def factor(n, mode):
    if mode == 'tail':
        return (n < 50).float()
    return torch.ones_like(n)

def shift(base, n, p, ratio, mode, rate):
    val = p[0].lerp(p[1], ratio)
    return (val.double() - base) * (factor(n, mode) * rate)[:, None]
