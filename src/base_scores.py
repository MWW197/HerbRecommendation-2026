from collections import Counter
import graph_fusion as m
import tree_features as cat
import torch

class Bank:

    def __init__(self, root, components):
        f, l, test, h, s = cat.load_data(root / 'data')
        ref = cat.unique_prescriptions(f, l, range(len(l)))
        ids = sorted(test)
        pools, t, g, graphs = components
        graphs['base'] = g
        keys = pools.trees.candidates.keys
        b = self.b = m.ScoreBank(pools, {0: t}, graphs)
        freq = Counter((j for u in ref for j in f[u]))
        low = torch.tensor([min((freq[j] for j in k)) < 30 for k in keys], device='cuda')[:, None]
        self.w = b.kernel.new_tensor([0.1, 0.3, 0.375])[b.bins, None] + 0.15 * low
        pos = {k: i for i, k in enumerate(keys)}
        self.rows = {i: pos[cat.symptom_key(f[i])] for i in ids}
        self.single = {i: len(f[i]) == 1 for i in ids}

    def rank(self, key, weight):
        b = self.b
        graph = weight * b.graphs[key] + (1 - weight) * b.graphs['base']
        score = b.kernel + 1.1 * ((1 - self.w) * b.cat_weight * b.trees[0] + self.w * b.graph_weight * graph)
        return score.masked_fill(b.repeated, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :5]
