from heterogeneous_gnn_retrieval import graph_scores
from heterogeneous_gnn_retrieval import pool_columns
from heterogeneous_gnn_retrieval import prepare_pools
from heterogeneous_gnn_retrieval import select_pool

GRAPH_POOL = 'graph100'

from torch.nn import functional as F
import heterogeneous_gnn as gnn
import torch

ADDED_FEATURES = ('bm25_neighbor', 'low_rank_association', 'manifold_diffusion')

def manifold_matrix(neighbors):
    affinity = (neighbors + neighbors.T) * 0.5
    inverse_root = affinity.sum(dim=1).clamp_min(1e-08).rsqrt()
    return inverse_root[:, None] * affinity * inverse_root

@torch.inference_mode()
def retrieval_channels(features, labels, reference, symptoms, graph):
    keys = gnn.case_keys(features, reference)
    history = gnn.symptom_matrix(keys, symptoms.shape[1])
    counts, totals = gnn.group_targets(features, labels, reference, keys, graph.herb_neighbors.shape[0])
    lengths = history.sum(dim=1)
    total_records = counts.sum()
    document_frequency = counts @ history
    idf = ((total_records + 1) / (document_frequency + 0.5)).log()
    length_norm = 1 + 1.2 * (0.25 + 0.75 * lengths / (counts @ lengths / total_records))
    prior = totals.sum(dim=0) / total_records
    query_weights = F.normalize(symptoms * idf, p=1, dim=1)
    rates = totals / counts[:, None]
    bm25 = []
    for batch in query_weights.split(256):
        weights = (batch @ history.T / length_norm).pow(4) * counts.sqrt()
        bm25.append((weights @ rates + 0.025 * prior) / (weights.sum(dim=1, keepdim=True) + 0.025))
    direct = graph.herbs_for_symptoms
    left, singular, right = torch.linalg.svd(direct, full_matrices=False)
    width = min(32, len(singular))
    latent = query_weights @ left[:, :width] * singular[:width] @ right[:width]
    seed = graph_scores(graph, symptoms)
    transition = manifold_matrix(graph.herb_neighbors)
    diffusion = seed
    for _ in range(5):
        diffusion = 0.35 * seed + 0.65 * (diffusion @ transition)
    return (torch.cat(bm25), latent, diffusion)

def baseline_queries(*args):
    packed = prepare_pools(*args)
    return select_pool(packed, pool_columns(packed, GRAPH_POOL))
