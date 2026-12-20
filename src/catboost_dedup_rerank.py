from catboost_rerank import case_keys
from catboost_rerank import group_targets
from catboost_rerank import make_candidates
from symptom_kernel_ridge import symptom_key
from symptom_kernel_ridge import symptom_matrix
from torch.nn.functional import normalize
import torch

NAME_WEIGHT = 0.25

HISTORY_WEIGHT = 0.2

def unique_prescriptions(features, labels, user_ids):
    representatives = {}
    for uid in sorted(user_ids):
        signature = (symptom_key(features[uid]), tuple(sorted(labels[uid])))
        representatives.setdefault(signature, uid)
    return sorted(representatives.values())

@torch.inference_mode()
def make_supervised_candidates(features, labels, reference_ids, keys, num_items, name_affinity, config, *, specialty_scores=None, candidate_selector=None):
    support = case_keys(features, reference_ids)
    matrix = symptom_matrix(support, len(name_affinity))
    counts, totals = group_targets(features, labels, reference_ids, support, num_items)
    frequency = counts @ matrix
    prior = totals.sum(dim=0) / counts.sum()
    profiles = (matrix.T @ totals - frequency[:, None] * prior) / (frequency[:, None] + 15)
    profiles = profiles / (prior + 0.004).sqrt()
    reliability = (frequency / (frequency + 18)).sqrt()
    profiles = normalize(profiles, dim=1) * reliability[:, None]
    history_affinity = profiles @ profiles.T
    history_affinity.fill_diagonal_(1.0)
    kernel = (1 - NAME_WEIGHT - HISTORY_WEIGHT) * torch.eye(len(name_affinity)) + NAME_WEIGHT * name_affinity + HISTORY_WEIGHT * history_affinity
    return make_candidates(features, labels, reference_ids, keys, num_items, kernel, config, specialty_scores=specialty_scores, candidate_selector=candidate_selector)
