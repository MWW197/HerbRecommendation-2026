from catboost_rerank import CANDIDATE_LIMIT
from catboost_rerank import select_candidates
from dataclasses import replace
from torch.nn import functional as F
import heterogeneous_gnn as gnn
import numpy as np
import torch

BASELINE = 'legacy50'

CHALLENGERS = ('kernel100', 'graph100')

EXPANDED_LIMIT = 100

GRAPH_WEIGHTS = (0.5, 0.25, 0.25)

def extra_items(order, retained, count):
    available = torch.ones_like(order, dtype=torch.bool).scatter_(1, retained, False)
    remaining = order[available.gather(1, order)].reshape(order.shape[0], order.shape[1] - retained.shape[1])
    return remaining[:, :count]

def graph_scores(graph, symptom_sets):
    direct, via_symptom, via_herb = GRAPH_WEIGHTS
    cross = graph.herbs_for_symptoms
    paths = direct * cross + via_symptom * (graph.symptom_neighbors @ cross)
    paths = paths + via_herb * (cross @ graph.herb_neighbors)
    return F.normalize(symptom_sets, p=1, dim=1) @ paths

def candidate_blocks(base_order, neighbor, symptom_mean, specialty, scores):
    baseline = select_candidates(base_order, neighbor, symptom_mean, specialty)
    extra_count = min(EXPANDED_LIMIT, base_order.shape[1]) - baseline.shape[1]
    graph_rank = scores.gather(1, base_order).argsort(dim=1, descending=True, stable=True)
    graph_order = base_order.gather(1, graph_rank)
    return torch.cat((baseline, extra_items(base_order, baseline, extra_count), extra_items(graph_order, baseline, extra_count)), dim=1)

def prepare_pools(features, labels, reference_ids, query_ids, num_items, affinity, config):
    keys = gnn.case_keys(features, query_ids)
    symptoms = gnn.symptom_matrix(keys, len(affinity))
    graph = gnn.cooccurrence_graph(features, labels, reference_ids, len(affinity), num_items)
    graph_relevance = graph_scores(graph, symptoms)

    def select(base_order, neighbor, symptom_mean, specialty, start):
        batch_scores = graph_relevance[start:start + len(base_order)]
        return candidate_blocks(base_order, neighbor, symptom_mean, specialty, batch_scores)
    candidates = gnn.make_statistical_candidates(features, labels, reference_ids, keys, num_items, affinity, config, candidate_selector=select)
    return gnn.GraphQueries(graph, candidates, symptoms, torch.from_numpy(candidates.items), torch.from_numpy(candidates.evidence))

def pool_columns(queries, pool):
    packed_width = queries.item_ids.shape[1]
    original_width = min(CANDIDATE_LIMIT, packed_width)
    extra_width = (packed_width - original_width) // 2
    prefix = np.arange(original_width)
    if pool == BASELINE:
        return prefix
    start = original_width + CHALLENGERS.index(pool) * extra_width
    return np.concatenate((prefix, np.arange(start, start + extra_width)))

def select_pool(queries, columns):
    candidates = replace(queries.candidates, items=np.ascontiguousarray(queries.candidates.items[:, columns]), evidence=np.ascontiguousarray(queries.candidates.evidence[:, columns]))
    return replace(queries, candidates=candidates, item_ids=torch.from_numpy(candidates.items), evidence=torch.from_numpy(candidates.evidence))
