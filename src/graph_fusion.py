from dataclasses import dataclass
from dataclasses import replace
from retrieval import baseline_queries

CAT_METHOD = 'retrieval_features'

import tree_features as cat
import heterogeneous_gnn as gnn
import numpy as np
import torch

TREE_SPECS = {'cuda_depth6': (6, .04, 18)}

GRAPH_SPECS = {'cuda_width64': (64, .0012, .02)}

SUPPORT_COLUMN = cat.FEATURE_NAMES.index('exact_support')

@dataclass
class CandidatePools:
    trees: gnn.GraphQueries
    graph: gnn.GraphQueries
    tree_evidence: np.ndarray
    cat_only: np.ndarray
    graph_only: np.ndarray
    repeated: np.ndarray

    def union(self, cat_values, graph_values):
        return np.concatenate((cat_values, graph_values), axis=1)

def prepare_pools(features, labels, reference, ids, context):
    trees = cat.make_queries(features, labels, reference, ids, context)
    graph = baseline_queries(features, labels, reference, ids, context.num_items, context.name_affinity, context.config)
    if trees.candidates.keys != graph.candidates.keys:
        raise ValueError('Candidate pools must describe the same queries')
    matches = trees.candidates.items[:, :, None] == graph.candidates.items[:, None, :]
    shared = matches.any(axis=2)
    repeated = matches.any(axis=1)
    signals = cat.retrieval_channels(features, labels, reference, graph.symptom_sets, graph.graph)
    graph_features = torch.stack([score.gather(1, graph.item_ids) for score in signals], dim=-1).numpy()
    fields = cat.FEATURE_COUNTS[CAT_METHOD]
    evidence = np.concatenate((trees.candidates.evidence[:, :, :fields], np.concatenate((graph.candidates.evidence, graph_features), axis=-1)), axis=1)
    if not np.array_equal(trees.candidates.items[:, :cat.CANDIDATE_LIMIT], graph.candidates.items[:, :cat.CANDIDATE_LIMIT]):
        raise ValueError('The first 50 candidates must agree with the control')
    return CandidatePools(trees, graph, evidence, ~shared, ~repeated, repeated)

def score_tree(model, pools, iterations, threads):
    evidence = cat.model_evidence(pools.tree_evidence, CAT_METHOD)
    prediction = model.predict(evidence, ntree_end=iterations, thread_count=threads)
    return prediction.reshape(pools.tree_evidence.shape[:2])

def fit_tree(training, name, iterations, threads):
    depth, rate, regularization = TREE_SPECS[name]
    model = cat.catboost.CatBoostRegressor(task_type='GPU', devices='0', gpu_ram_part=0.45, depth=depth, learning_rate=rate, iterations=iterations, l2_leaf_reg=regularization, border_count=128, loss_function='RMSE', thread_count=threads, random_seed=cat.TRAIN_SEED, allow_writing_files=False, verbose=False)
    evidence, targets, weights = training
    model.fit(evidence, targets, sample_weight=weights)
    return model

def queries_on(queries, device):
    graph = replace(queries.graph, **{name: value.to(device) for name, value in vars(queries.graph).items()})
    return replace(queries, graph=graph, symptom_sets=queries.symptom_sets.to(device), item_ids=queries.item_ids.to(device), evidence=queries.evidence.to(device))

def score_graph(model, pools, args):
    device = next(model.parameters()).device
    trees = replace(pools.trees, evidence=pools.trees.evidence[:, :, :len(cat.FEATURE_NAMES)].contiguous())
    return pools.union(gnn.predict_adjustment(model, queries_on(trees, device), args.batch_size), gnn.predict_adjustment(model, queries_on(pools.graph, device), args.batch_size))

def fit_graph(folds, vectors, name, epochs, args):
    hidden, rate, decay = GRAPH_SPECS[name]
    device = torch.device('cuda:0')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = gnn.HerbGraphRanker(*vectors, hidden).to(device)
    flat = torch.cat([fold.queries.evidence.flatten(0, 1) for fold in folds]).to(device)
    model.evidence_mean.copy_(flat.mean(dim=0))
    model.evidence_scale.copy_(flat.std(dim=0, correction=0).clamp_min(0.001))
    del flat
    training = [(queries_on(fold.queries, device), fold.residuals.to(device), fold.weights.to(device)) for fold in folds]
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay, fused=True)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for index in rng.permutation(len(training)):
            queries, residuals, weights = training[index]
            order = torch.as_tensor(rng.permutation(len(queries.item_ids)), device=device)
            for rows in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                encoded = model.encode_graph(queries.graph)
                correction = model(encoded, queries.symptom_sets[rows], queries.item_ids[rows], queries.evidence[rows])
                loss = ((correction - residuals[rows]).square() * weights[rows]).sum() / weights[rows].sum()
                loss.backward()
                optimizer.step()
        if epoch in epochs:
            if not torch.isfinite(loss).item():
                raise ValueError(f'{name} training diverged at epoch {epoch}')
            yield (epoch, model)

class ScoreBank:

    def __init__(self, pools, trees, graphs):
        device = torch.device('cuda:0')
        self.keys = pools.trees.candidates.keys
        items = pools.union(pools.trees.candidates.items, pools.graph.candidates.items)
        order = np.argsort(items, axis=1, kind='stable')

        def sorted_tensor(values):
            return torch.as_tensor(np.take_along_axis(values, order, axis=1), device=device)
        self.items = sorted_tensor(items)
        kernel = pools.tree_evidence[:, :, 0]
        self.kernel = sorted_tensor(kernel).to(torch.float64)
        left = np.zeros_like(pools.cat_only)
        right = np.zeros_like(pools.graph_only)
        self.cat_only = sorted_tensor(pools.union(pools.cat_only, right))
        self.graph_only = sorted_tensor(pools.union(left, pools.graph_only))
        self.repeated = sorted_tensor(pools.union(left, pools.repeated))
        support = pools.trees.candidates.evidence[:, 0, SUPPORT_COLUMN]
        self.bins = torch.as_tensor(np.digitize(support, (1, 10)), device=device)
        self.cat_weight = torch.as_tensor(np.where(support >= 10, 0.75, 1.0), device=device)[:, None]
        self.graph_weight = torch.as_tensor(np.where(support >= 10, 0.5, 1.0), device=device)[:, None]
        self.trees = {name: sorted_tensor(scores) for name, scores in trees.items()}
        self.graphs = {name: sorted_tensor(scores) for name, scores in graphs.items()}
