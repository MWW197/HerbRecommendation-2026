from catboost_dedup_rerank import make_supervised_candidates
from catboost_rerank import FEATURES
from catboost_rerank import case_keys
from catboost_rerank import group_targets
from dataclasses import replace
from symptom_kernel_ridge import symptom_matrix
import numpy as np
import torch

STATISTICS = ('herb_prevalence', 'herb_generality', 'symptom_mean_log_lift', 'symptom_max_log_lift', 'symptom_max_log_support', 'positive_symptom_fraction', 'symptom_set_log_lift', 'generality_penalty', 'specificity_bonus')

FEATURE_NAMES = FEATURES + STATISTICS

PRIOR_STRENGTH = 12

def occurrence_statistics(features, labels, reference, query_keys, num_items, num_symptoms):
    history_keys = case_keys(features, reference)
    counts, occurrences = group_targets(features, labels, reference, history_keys, num_items, weight_hits_by_f1=False)
    matrix = symptom_matrix(history_keys, num_symptoms)
    herb_counts = occurrences.sum(dim=0)
    prevalence = herb_counts / counts.sum()
    symptom_counts = counts @ matrix
    joint_counts = matrix.T @ occurrences
    posterior = (joint_counts + PRIOR_STRENGTH * prevalence) / (symptom_counts[:, None] + PRIOR_STRENGTH)
    log_prevalence = prevalence.clamp_min(1e-08).log()
    lift = posterior.clamp_min(1e-08).log() - log_prevalence
    reliability = (joint_counts / (joint_counts + 4)).sqrt()
    supported_excess = (posterior - prevalence).clamp_min(0) * reliability
    normalized = matrix / matrix.sum(dim=1, keepdim=True)
    context_prior = counts @ normalized / counts.sum()
    herb_context = (normalized.T @ occurrences + 16 * context_prior[:, None]) / (herb_counts + 16)
    log_density_ratio = herb_context.clamp_min(1e-08).log() - context_prior[:, None].clamp_min(1e-08).log()
    divergence = (herb_context * log_density_ratio).sum(dim=0).clamp_min(0)
    generality = (-divergence).exp()
    query = symptom_matrix(query_keys, num_symptoms)
    lengths = query.sum(dim=1, keepdim=True)
    members = [list(key) for key in query_keys]
    mean_lift = query @ lift / lengths
    max_lift = torch.stack([lift[ids].amax(dim=0) for ids in members])
    max_support = torch.stack([joint_counts[ids].amax(dim=0) for ids in members])
    positive_fraction = query @ ((lift > 0) & (joint_counts >= 3)).float() / lengths
    mean_excess = query @ supported_excess / lengths
    max_excess = torch.stack([supported_excess[ids].amax(dim=0) for ids in members])
    index = {key: i for i, key in enumerate(history_keys)}
    match = torch.tensor([index.get(key, -1) for key in query_keys])
    seen = match.ge(0)
    exact_hits = occurrences[match.clamp_min(0)] * seen[:, None]
    exact_counts = counts[match.clamp_min(0)] * seen
    exact_probability = (exact_hits + PRIOR_STRENGTH * prevalence) / (exact_counts[:, None] + PRIOR_STRENGTH)
    exact_lift = exact_probability.clamp_min(1e-08).log() - log_prevalence
    exact_excess = (exact_probability - prevalence).clamp_min(0) * (exact_hits / (exact_hits + 4)).sqrt()
    context_support = torch.stack([symptom_counts[ids].amax() for ids in members])[:, None]
    context_confidence = context_support / (context_support + PRIOR_STRENGTH)
    best_lift = torch.maximum(mean_lift, exact_lift)
    lack_of_lift = (1 - best_lift / np.log(1.8)).clamp(0, 1)
    penalty = prevalence * generality * context_confidence * lack_of_lift
    bonus = torch.maximum((mean_excess + max_excess) * 0.5, exact_excess) * (1 - 0.5 * generality)
    return {'herb_prevalence': prevalence.expand_as(bonus), 'herb_generality': generality.expand_as(bonus), 'symptom_mean_log_lift': mean_lift, 'symptom_max_log_lift': max_lift, 'symptom_max_log_support': max_support.log1p(), 'positive_symptom_fraction': positive_fraction, 'symptom_set_log_lift': exact_lift, 'generality_penalty': penalty, 'specificity_bonus': bonus}

@torch.inference_mode()
def make_statistical_candidates(features, labels, reference, keys, num_items, name_affinity, config, *, candidate_selector=None):
    stats = occurrence_statistics(features, labels, reference, keys, num_items, len(name_affinity))
    candidates = make_supervised_candidates(features, labels, reference, keys, num_items, name_affinity, config, specialty_scores=stats['specificity_bonus'], candidate_selector=candidate_selector)
    items = torch.from_numpy(candidates.items)
    extra = torch.stack([stats[name].gather(1, items) for name in STATISTICS], dim=-1).numpy()
    if not np.isfinite(extra).all():
        raise ValueError('统计特征含 NaN 或 Inf')
    return replace(candidates, evidence=np.concatenate((candidates.evidence, extra), axis=-1))
