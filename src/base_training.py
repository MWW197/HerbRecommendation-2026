from types import SimpleNamespace
import graph_fusion as m
import tree_features as cat
import torch

args = SimpleNamespace(seed=2026, batch_size=256, threads=6)

def run(root):
    stage = 'base'
    print(torch.cuda.get_device_name(), stage)
    f, l, test, h, s = cat.load_data(root / 'data')
    ctx = cat.feature_context(root / 'features', h, s)
    vec = (cat.load_name_vectors(root / 'features/symptom_bge.npz', s, 'symptom_ids', 'symptom_names'), cat.load_name_vectors(root / 'features/herb_bge.npz', h, 'item_ids', 'herb_names'))
    ids = sorted(test)
    ref = cat.unique_prescriptions(f, l, l)
    print(len(l), len(ref), len(ids))
    folds = cat.training_folds(f, l, ref, ctx, expanded=True)
    training = cat.regression_data(folds, m.CAT_METHOD)
    del folds
    tree = m.fit_tree(training, 'cuda_depth6', 512, 6)
    print('CatBoost fitted', flush=True)
    del training
    folds = m.gnn.training_folds(f, l, ref, ctx.num_items, ctx.name_affinity, ctx.config, args.seed, query_builder=m.baseline_queries)
    _, model = next(m.fit_graph(folds, vec, 'cuda_width64', [20], args))
    print('GNN fitted', flush=True)
    del folds
    pools = m.prepare_pools(f, l, ref, ids, ctx)
    trees = m.score_tree(tree, pools, 512, 6)
    graph = m.score_graph(model, pools, args)
    return (pools, trees, graph)
