from types import SimpleNamespace
import graph_fusion as m
import tree_features as cat
import numpy as np
import torch

args = SimpleNamespace(seed=2026, batch_size=256, threads=6)

def run(root):
    stage = 'mixup'
    print(torch.cuda.get_device_name(), stage)
    f, l, test, h, s = cat.load_data(root / 'data')
    ctx = cat.feature_context(root / 'features', h, s)
    vec = (cat.load_name_vectors(root / 'features/symptom_bge.npz', s, 'symptom_ids', 'symptom_names'), cat.load_name_vectors(root / 'features/herb_bge.npz', h, 'item_ids', 'herb_names'))
    ids = sorted(test)
    ref = cat.unique_prescriptions(f, l, l)
    print(len(l), len(ref), len(ids))
    rng = np.random.default_rng(2026)
    packs = []
    for hist, held in m.gnn.training_partitions(ref, 2026):
        f2 = dict(f)
        l2 = {i: l[i] for i in held}
        for i in held:
            if len(f[i]) < 2:
                continue
            k = int(rng.integers(len(f[i])))
            f2[-i - 1] = [j for a, j in enumerate(f[i]) if a != k]
            l2[-i - 1] = l[i]
        q = m.baseline_queries(f2, l, hist, list(l2), len(h), ctx.name_affinity, ctx.config)

        def group(ids):
            n, t = cat.group_targets(f2, l2, ids, q.candidates.keys, len(h))
            return (n[:, None], t.gather(1, q.item_ids))
        packs.append((q, *group(held), *group([i for i in l2 if i < 0])))
        print(stage, len(held), len(l2) - len(held), flush=True)
    return (vec, packs)
