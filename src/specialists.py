from base_scores import Bank
from torch.nn import functional as F
import graph_fusion as m
import tree_features as cat
import torch

class Data:

    def __init__(self, root, components):
        f, l, test, h, s = cat.load_data(root / 'data')
        ref = cat.unique_prescriptions(f, l, range(len(l)))
        vec = cat.load_name_vectors(root / 'features/symptom_bge.npz', s, 'symptom_ids', 'symptom_names')
        pools, t, g, mix = components
        self.gp = gp = Bank(root, (pools, t, g, {'mix': mix}))
        b = gp.b
        score = b.kernel + 1.1 * ((1 - gp.w) * b.cat_weight * b.trees[0] + gp.w * b.graph_weight * (0.75 * b.graphs['mix'] + 0.25 * b.graphs['base']))
        self.base = score.new_full((len(b.keys), 805), -torch.inf)
        self.base.scatter_reduce_(1, b.items.long(), score.masked_fill(b.repeated, -torch.inf), 'amax')
        assert torch.equal(self.base.argsort(dim=1, descending=True, stable=True)[:, :5], b.items.gather(1, gp.rank('mix', 0.75)))
        self.keys = keys = sorted({cat.symptom_key(f[i]) for i in ref})
        keymap = {k: i for i, k in enumerate(keys)}
        self.index = torch.tensor([keymap[cat.symptom_key(f[i])] for i in ref], device='cuda')
        self.y = m.gnn.make_labels(ref, l, len(h), 'cuda')
        self.n, self.t = [a.cuda() for a in cat.group_targets(f, l, ref, keys, len(h))]
        self.x = cat.symptom_matrix(keys, len(s)).cuda()
        self.q = cat.symptom_matrix(b.keys, len(s)).cuda()
        self.source = torch.tensor(ref, device='cuda')
        self.vec = F.normalize(vec.cuda(), dim=1)
        self.syms = s
        self.rows = list(gp.rows.values())
        self.ids = list(gp.rows)
        self.emb = F.normalize(self.vec - self.vec.mean(0))
        joint = self.x.T @ (self.n[:, None] * self.x / self.x.sum(1, keepdim=True))
        joint.fill_diagonal_(0)
        self.emb = F.normalize(self.emb + 0.35 * F.normalize(joint.log1p(), p=1, dim=1) @ self.emb)
        self.route_train = F.normalize(self.x @ self.emb)
        self.route_test = F.normalize(self.q @ self.emb)

    def pred(self, v):
        top = v.argsort(dim=1, descending=True, stable=True)[:, :5].tolist()
        return {i: top[j] for i, j in self.gp.rows.items()}

def route(d, k):
    x = d.route_train
    wt = d.n.sqrt()
    best = -1e+20
    for seed in range(4):
        gen = torch.Generator(device='cuda').manual_seed(100 * k + seed)
        c = [x[torch.multinomial(wt, 1, generator=gen).item()]]
        for _ in range(1, k):
            dist = (1 - (x @ torch.stack(c).T).amax(1)).clamp_min(0)
            c.append(x[torch.multinomial(wt * dist.square(), 1, generator=gen).item()])
        c = torch.stack(c)
        for _ in range(25):
            lab = (x @ c.T).argmax(1)
            c = F.normalize((F.one_hot(lab, k).float() * wt[:, None]).T @ x)
        v, lab = (x @ c.T).max(1)
        quality = float((v * wt).mean())
        if quality > best:
            best = quality
            choice = (c, lab)
    return choice

def encode(x, vec, idf):
    a = F.normalize(x * idf)
    return F.normalize(torch.cat([a, 0.7 * F.normalize(a @ vec)], 1))

def train_local(d, indices, ridges):
    x = d.x[indices]
    n = d.n[indices]
    t = d.t[indices]
    y = d.y[torch.isin(d.index, indices)]
    assert len(y) == int(n.sum())
    freq = y.sum(0)
    pool = freq.argsort(descending=True, stable=True)[:min(int((freq > 0).sum()), 420)]
    y = y[:, pool]
    graph = (y / y.sum(1, keepdim=True).clamp_min(1)).T @ y
    graph.fill_diagonal_(0)
    graph = graph.log1p() / (1 + freq[pool]) ** 0.4
    vals, ix = graph.topk(min(24, len(pool)), 1)
    graph = F.normalize(torch.zeros_like(graph).scatter_(1, ix, vals), p=1, dim=1)
    idf = (1 + n.sum() / (1 + n @ x)).log().pow(0.3)
    z = encode(x, d.vec, idf)
    gram = (z @ z.T).square()
    prior = t[:, pool].sum(0) / n.sum()
    residual = t[:, pool] / n[:, None] - prior
    coeff = {}
    for ridge in ridges:
        K = gram + torch.diag(1 + ridge / n)
        coeff[ridge] = torch.cholesky_solve(residual, torch.linalg.cholesky(K))
    return dict(indices=indices, n=int(n.sum()), pool=pool, graph=graph, idf=idf, z=z, prior=prior, coeff=coeff)

def apply_local(d, net, ridge):
    q = encode(d.q, d.vec, net['idf'])
    mat = (q @ net['z'].T).square()
    overlap = d.q @ d.x[net['indices']].T
    mat += ((overlap == d.q.sum(1, keepdim=True)) & (overlap == d.x[net['indices']].sum(1))).float()
    p = (mat @ net['coeff'][ridge] + net['prior']).clamp_min(0)
    sm = p @ net['graph']
    return (p, sm)

def fit_all(d, k, ridges):
    c, lab = route(d, k)
    nets = [train_local(d, torch.where(lab == i)[0], ridges) for i in range(k)]
    assert sum((t['n'] for t in nets)) == len(d.index)
    return (c, nets)

def signals(d, model, ridge, width, graph_share):
    centers, nets = model
    v, which = (d.route_test @ centers.T).topk(2, dim=1)
    conf = (v[:, 0] - v[:, 1]).clamp_min(0)
    top = (v * 8).softmax(1)
    single = torch.zeros_like(d.base)
    consult = torch.zeros_like(d.base)
    for i, net in enumerate(nets):
        p, sm = apply_local(d, net, ridge)
        val = p.lerp(sm, graph_share)[:, :width].double()
        pool = net['pool'][:width]
        one = (which[:, 0] == i)[:, None]
        two = (top * (which == i)).sum(1, keepdim=True)
        single[:, pool] += val * one
        consult[:, pool] += val * two
    return (conf, single, consult, which)

def combine(d, sig, mode, threshold, weight):
    conf, single, consult, which = sig
    local = single if mode == 'single' else consult
    fallback = conf < threshold
    merged = d.base.masked_fill(~d.base.isfinite(), 0.0).lerp(local, weight)
    return torch.where(fallback[:, None], d.base, merged)
