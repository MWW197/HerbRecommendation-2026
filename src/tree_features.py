from catboost_dedup_rerank import NAME_WEIGHT
from catboost_dedup_rerank import unique_prescriptions
from catboost_rerank import CANDIDATE_LIMIT
from catboost_rerank import FOLDS
from catboost_rerank import case_keys
from catboost_rerank import group_targets
from catboost_rerank import select_candidates
from catboost_stat_rerank import FEATURE_NAMES
from catboost_stat_rerank import make_statistical_candidates
from data import load_data
from data import load_name_vectors
from dataclasses import dataclass
from dataclasses import replace
from heterogeneous_gnn import GraphQueries
from heterogeneous_gnn import cooccurrence_graph
from heterogeneous_gnn import training_partitions
from retrieval import ADDED_FEATURES
from retrieval import retrieval_channels
from symptom_kernel_ridge import KernelConfig
from symptom_kernel_ridge import TRAIN_SEED
from symptom_kernel_ridge import symptom_key
from symptom_kernel_ridge import symptom_matrix
from torch.nn import functional as F
import catboost
import numpy as np
import torch

WIDTH = 75

FEATURE_COUNTS = {'retrieval_features': len(FEATURE_NAMES) + len(ADDED_FEATURES)}

@dataclass(frozen=True)
class FeatureContext:
    name_affinity: torch.Tensor
    config: KernelConfig
    num_items: int

@dataclass(frozen=True)
class Fold:
    evidence: np.ndarray
    target: np.ndarray
    counts: np.ndarray

def feature_context(features_dir, herbs, symptoms):
    preferred = F.normalize(load_name_vectors(features_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names'), dim=1)
    config = replace(KernelConfig(), semantic_weight=NAME_WEIGHT, set_degree=2)
    affinity = (preferred @ preferred.T).pow(config.semantic_degree).fill_diagonal_(1.0)
    return FeatureContext(affinity, config, len(herbs))

@torch.inference_mode()
def make_queries(features, labels, reference, query_ids, context, *, expanded=True):
    keys = case_keys(features, query_ids)
    symptom_sets = symptom_matrix(keys, len(context.name_affinity))
    graph = cooccurrence_graph(features, labels, reference, symptom_sets.shape[1], context.num_items)
    options = {}
    if expanded:
        signals = retrieval_channels(features, labels, reference, symptom_sets, graph)
        width = min(WIDTH, context.num_items)
        ranks = [score.argsort(dim=1, descending=True, stable=True)[:, :width].tolist() for score in signals]

        def select(base, neighbor, mean, specialty, start):
            prefix = select_candidates(base, neighbor, mean, specialty).tolist()
            alternatives = (rank[start:start + len(base)] for rank in ranks)
            merged = []
            for original, *other in zip(prefix, *alternatives, strict=True):
                added = [item for triplet in zip(*other, strict=True) for item in triplet]
                merged.append(list(dict.fromkeys(original + added))[:width])
            return torch.tensor(merged, dtype=torch.long)
        options['candidate_selector'] = select
    candidates = make_statistical_candidates(features, labels, reference, keys, context.num_items, context.name_affinity, context.config, **options)
    items = torch.from_numpy(candidates.items)
    if expanded:
        retrieval = torch.stack([score.gather(1, items) for score in signals], dim=-1).numpy()
        evidence = np.concatenate((candidates.evidence, retrieval), axis=-1)
        if not np.isfinite(evidence).all():
            raise ValueError('Expanded candidate features contain nonfinite values')
        candidates = replace(candidates, evidence=evidence)
    return GraphQueries(graph, candidates, symptom_sets, items, torch.from_numpy(candidates.evidence))

def training_folds(features, labels, reference, context, *, expanded):
    folds = []
    for i, (history, heldout) in enumerate(training_partitions(reference, TRAIN_SEED), 1):
        queries = make_queries(features, labels, history, heldout, context, expanded=expanded)
        counts, totals = group_targets(features, labels, heldout, queries.candidates.keys, context.num_items)
        mean = totals.gather(1, queries.item_ids) / counts[:, None]
        folds.append(Fold(queries.candidates.evidence, mean.numpy(), counts.numpy()))
        print(f'  折外特征 {i}/{FOLDS}，监督处方 {len(heldout)} 条', flush=True)
    return folds

def model_evidence(evidence, model_name):
    fields = FEATURE_COUNTS[model_name]
    return np.ascontiguousarray(evidence[:, :, :fields]).reshape(-1, fields)

def regression_data(folds, model_name):
    matrices, targets, weights = ([], [], [])
    for fold in folds:
        width = fold.target.shape[1]
        evidence = fold.evidence[:, :width]
        target = fold.target[:, :width]
        kernel = evidence[:, :, 0]
        log_rank = evidence[:, :, FEATURE_NAMES.index('log_kernel_rank')]
        weight = fold.counts[:, None] * (1 + 2 * np.exp(-log_rank))
        matrices.append(model_evidence(evidence, model_name))
        targets.append((target - kernel).ravel())
        weights.append(weight.ravel())
    return (np.concatenate(matrices), np.concatenate(targets), np.concatenate(weights))
