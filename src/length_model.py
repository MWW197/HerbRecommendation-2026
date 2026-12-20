from torch.nn import functional as F
import torch
import torch.nn as nn

def binning(d, k):
    edges = {4: [3, 6, 10], 7: [2, 3, 5, 7, 10, 14], 12: list(range(1, 11)) + [14]}[k]
    return torch.bucketize(d['len'], d['len'].new_tensor(edges))

def features(d):
    x = (d['x'][:, :390] > 0).float()
    counts = torch.bincount(d['index']).float()
    profile = x.T @ (x * counts[:, None])
    profile.fill_diagonal_(0)
    vec = F.normalize(profile.log1p())

    def enc(v):
        a = (v[:, :390] > 0).float()
        pairs = ((a @ vec).square() - a @ vec.square()).clamp_min(0)
        return torch.cat([v, 0.4 * F.normalize(pairs), 0.3 * F.one_hot(a.sum(1).long().clamp_max(6), 7)], 1)
    return (enc(d['x']), enc(d['q']))

class Joint(nn.Module):

    def __init__(self, width, k, drop):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 160), nn.LayerNorm(160), nn.GELU())
        self.direct = nn.Linear(160, 805)
        self.count = nn.Linear(160, k)
        self.context = nn.Linear(160, 48)
        self.modify = nn.Parameter(torch.randn(k, 48) * 0.2)
        self.shift = nn.Linear(48, 805, bias=False)
        self.bias = nn.Parameter(torch.zeros(k, 805))
        self.cls = nn.Linear(160, 48)

    def forward(self, x):
        z = self.enc(x)
        a = self.direct(z)
        conditional = a[:, None] + self.bias + self.shift(self.context(z)[:, None] * self.modify)
        return (a, self.count(z), conditional, self.cls(z))

def expectation(v, scale):
    a, count, cond, _ = v
    w = count.softmax(1) * scale
    return ((cond.softmax(2) * w[:, :, None]).sum(1), a.softmax(1) * w.sum(1, keepdim=True))

def train_joint(d, spec, epochs, seeds_=(127, 311)):
    k, drop, distill, aux = spec
    x, q = features(d)
    idx = d['index']
    b = binning(d, k)
    y = d['labels']
    n = len(y)
    z = F.one_hot(b, k).float()
    mass = z.T @ y
    scale = mass.sum(1) / z.sum(0).clamp_min(1)
    count = x.new_zeros(len(x), k).index_add_(0, idx, z)
    agg = x.new_zeros(len(x) * k, 805).index_add_(0, idx * k + b, y).view(len(x), k, 805)
    cls = x.new_zeros(len(x), 48).index_add_(0, idx, F.one_hot(d['cls'], 48).float())
    keys, groups = torch.where(count > 0)
    herb = agg[keys, groups]
    direct = agg.sum(1)
    teacher = F.normalize(d['base'].float().clamp_min(0), p=1, dim=1)
    result = {}
    for seed in seeds_:
        torch.manual_seed(seed)
        net = Joint(x.shape[1], k, drop).cuda()
        with torch.no_grad():
            prior = (mass.sum(0) + 0.01) / mass.sum()
            net.direct.bias.copy_(prior.log())
            net.count.bias.copy_((z.mean(0) + 0.0001).log())
            net.bias.copy_(((mass + 80 * prior) / (mass.sum(1, keepdim=True) + 80) / prior).log().clamp(-2, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
        for ep in range(1, max(epochs) + 1):
            net.train()
            a, c, p, h = net(x)
            loss = -((herb * p[keys, groups].log_softmax(1)).sum() + 0.4 * (direct * a.log_softmax(1)).sum() + aux * (count * c.log_softmax(1)).sum() + 0.1 * (cls * h.log_softmax(1)).sum()) / n
            if distill:
                v1 = expectation(net(q), scale)[0]
                v2 = expectation(net(q), scale)[0]
                l1 = F.normalize(v1, p=1, dim=1).clamp_min(1e-10).log()
                l2 = F.normalize(v2, p=1, dim=1).clamp_min(1e-10).log()
                soft = -0.5 * ((l1 + l2) * teacher).sum(1).mean()
                consistency = 0.5 * ((l1.exp() - l2.exp()) * (l1 - l2)).sum(1).mean()
                loss += distill * (soft + 0.3 * consistency)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if ep in epochs:
                net.eval()
                with torch.no_grad():
                    v = net(q)
                    scores = torch.stack(expectation(v, scale))
                    result[ep] = result.get(ep, 0) + scores / len(seeds_)
    return result
