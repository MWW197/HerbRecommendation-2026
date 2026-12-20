from length_model import features
from torch.nn import functional as F
import torch

def state(d):
    x, q = features(d)
    x, q = (F.normalize(x), F.normalize(q))
    idx = d['index']
    freq = torch.bincount(idx).float()
    y = d['labels']
    t = x.new_zeros(len(x), 805).index_add_(0, idx, y)
    sim = (q @ x.T).clamp(0, 1)
    return (x, q, freq, t, sim)

def local(d, s, key):
    x, q, n, t, sim = s
    kind, nb, power, r = key
    score, ix = sim.topk(nb, dim=1)
    if kind == 'ridge':
        prior = t.sum(0) / n.sum()
        z = (x @ x.T).clamp_min(0).pow(power)
        gram = z[ix[:, :, None], ix[:, None, :]] + torch.diag_embed(r / n[ix] + 0.1)
        coef = torch.linalg.solve(gram, score.pow(power)[:, :, None]).squeeze(2)
        W = torch.zeros_like(sim).scatter_(1, ix, coef)
        return (prior + W @ (t / n[:, None] - prior)).clamp_min(0)

def masks(d):
    return dict(all=torch.ones_like(d['single']), high=d['high'], low=d['single'] & ~d['high'], multi=~d['single'], new=d['support'] == 0, seen=d['support'] > 0)
