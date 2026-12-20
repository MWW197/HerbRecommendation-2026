from torch.nn import functional as F
import torch

class BankFit:

    def __init__(self, d):
        self.d = d
        self.base = d['base']
        self.b = self.base.float()
        self.x = x = (d['x'][:, :390] > 0).float()
        self.q = q = (d['q'][:, :390] > 0).float()
        self.y = y = d['labels'].float()
        self.n = n = torch.bincount(d['index']).float()[:, None]
        assert (x.sum(1) > 0).all() and (q.sum(1) > 0).all()
        self.t = t = x.new_zeros(len(x), 805).index_add_(0, d['index'], y)
        self.global_mean = t.sum(0) / n.sum()
        self.ridge = {}

    def residual(self, r, sh):
        if (r, sh) in self.ridge:
            return self.ridge[r, sh]
        x, q, n, t = (self.x, self.q, self.n, self.t)
        z = F.normalize(x)
        u = F.normalize(q)
        prior = self.global_mean
        coef = torch.linalg.solve(z.T @ (n * z) + sh * torch.eye(z.shape[1], device=z.device), z.T @ (t - n * prior))
        keep = x.sum(1) > 1
        a = x[keep]
        N = n[keep]
        residual = t[keep] / N - prior - z[keep] @ coef

        def kernel(b):
            c = b @ a.T
            return c * (c - 1) / ((b.sum(1) * (b.sum(1) - 1)).clamp_min(1).sqrt()[:, None] * (a.sum(1) * (a.sum(1) - 1)).sqrt()[None, :])
        gram = kernel(a) + torch.diag(r / N.flatten())
        fit = torch.cholesky_solve(residual, torch.linalg.cholesky(gram))
        delta = kernel(q) @ fit
        self.ridge[r, sh] = delta
        return delta
