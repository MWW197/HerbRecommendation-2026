from dataclasses import dataclass
from symptom_kernel_ridge import TOP_K
from symptom_kernel_ridge import encode_sets
from symptom_kernel_ridge import fit
from symptom_kernel_ridge import set_kernel
from symptom_kernel_ridge import symptom_key
from symptom_kernel_ridge import symptom_matrix
from torch.nn.functional import normalize
import numpy as np
import torch

FOLDS = 4

BASE_CANDIDATES = 40

CANDIDATE_LIMIT = 50

WELL_SUPPORTED = 10

FEATURES = ('kernel_score', 'log_kernel_rank', 'kernel_margin_to_top5', 'exact_score', 'neighbor_score', 'symptom_mean', 'symptom_max', 'symptom_min', 'singleton_mean', 'size_prior', 'global_prior', 'symptom_count', 'exact_support', 'smallest_symptom_support', 'neighbor_similarity', 'neighbor_mass')

@dataclass
class Candidates:
    keys: list[tuple[int, ...]]
    items: np.ndarray
    evidence: np.ndarray

    @property
    def kernel_scores(self):
        return self.evidence[:, :, 0]

    @property
    def well_supported(self):
        return self.evidence[:, 0, FEATURES.index('exact_support')] >= WELL_SUPPORTED

def case_keys(features, user_ids):
    return sorted({symptom_key(features[uid]) for uid in user_ids})

def group_targets(features, labels, user_ids, keys, num_items, *, weight_hits_by_f1=True):
    groups = {key: i for i, key in enumerate(keys)}
    counts = torch.zeros(len(keys))
    totals = torch.zeros((len(keys), num_items))
    for uid in user_ids:
        row = groups[symptom_key(features[uid])]
        items = sorted(labels[uid])
        counts[row] += 1
        hit_value = 2.0 / (TOP_K + len(items)) if weight_hits_by_f1 else 1.0
        totals[row, items] += hit_value
    return (counts, totals)

def select_candidates(base_order, neighbor, symptom_mean, specialty_scores=None):
    width = min(CANDIDATE_LIMIT, base_order.shape[1])
    sources = [neighbor, symptom_mean]
    if specialty_scores is not None:
        sources.append(specialty_scores)
    alternate_orders = [scores.argsort(dim=1, descending=True, stable=True)[:, :width].tolist() for scores in sources]
    selected = []
    for base, *alternates in zip(base_order.tolist(), *alternate_orders):
        extra = [item for ranks in zip(*alternates) for item in ranks]
        ordered = dict.fromkeys(base[:BASE_CANDIDATES] + extra + base[BASE_CANDIDATES:])
        selected.append(list(ordered)[:width])
    return torch.tensor(selected, dtype=torch.long)

@torch.inference_mode()
def make_candidates(features, labels, reference_ids, keys, num_items, symptom_kernel, kernel_config, *, specialty_scores=None, candidate_selector=None):
    model = fit(features, labels, reference_ids, num_items, symptom_kernel, kernel_config)
    support_lookup = {key: row for row, key in enumerate(model.support_keys)}
    support_binary = symptom_matrix(model.support_keys, len(symptom_kernel))
    counts, totals = group_targets(features, labels, reference_ids, model.support_keys, num_items)
    group_mean = totals / counts[:, None]
    prior = model.prior
    symptom_counts = counts @ support_binary
    symptom_mean = (support_binary.T @ totals + 8 * prior) / (symptom_counts[:, None] + 8)
    singleton = support_binary.sum(dim=1).eq(1)
    singleton_count = counts[singleton] @ support_binary[singleton]
    singleton_mean = (support_binary[singleton].T @ totals[singleton] + 8 * symptom_mean) / (singleton_count[:, None] + 8)
    size_class = support_binary.sum(dim=1).long().clamp(max=6) - 1
    by_size = torch.nn.functional.one_hot(size_class, num_classes=6).float()
    size_prior = (by_size.T @ totals + 20 * prior) / ((counts @ by_size)[:, None] + 20)
    support_overlap = normalize(support_binary * model.symptom_weights, dim=1)
    item_batches, feature_batches = ([], [])
    for start in range(0, len(keys), 256):
        batch = keys[start:start + 256]
        binary = symptom_matrix(batch, len(symptom_kernel))
        query = encode_sets(binary, model.symptom_weights, symptom_kernel)
        similarity = query @ symptom_kernel @ model.support_embeddings.T
        kernel = set_kernel(similarity, kernel_config)
        match = torch.tensor([support_lookup.get(key, -1) for key in batch])
        seen = match.ge(0)
        kernel[seen.nonzero().flatten(), match[seen]] += kernel_config.exact_weight
        base = kernel @ model.coefficients + prior
        base_order = base.argsort(dim=1, descending=True, stable=True)
        base_rank = base_order.argsort(dim=1)
        overlap = normalize(binary * model.symptom_weights, dim=1) @ support_overlap.T
        overlap[seen.nonzero().flatten(), match[seen]] = 0
        weights = overlap.pow(4) * counts.sqrt()
        mass = weights.sum(dim=1, keepdim=True)
        neighbor = (weights @ group_mean + 0.05 * prior) / (mass + 0.05)
        exact_support = counts[match.clamp_min(0)] * seen
        exact = group_mean[match.clamp_min(0)] * seen[:, None]
        n_symptoms = binary.sum(dim=1, keepdim=True)
        means = binary @ symptom_mean / n_symptoms
        single_means = binary @ singleton_mean / n_symptoms
        maxima = torch.stack([symptom_mean[list(key)].amax(dim=0) for key in batch])
        minima = torch.stack([symptom_mean[list(key)].amin(dim=0) for key in batch])
        smallest_support = torch.stack([symptom_counts[list(key)].amin() for key in batch])
        prior_size = size_prior[n_symptoms[:, 0].long().clamp(max=6) - 1]
        specialty = None if specialty_scores is None else specialty_scores[start:start + len(batch)]
        if candidate_selector is None:
            items = select_candidates(base_order, neighbor, means, specialty)
        else:
            items = candidate_selector(base_order, neighbor, means, specialty, start)
        cutoff = base.gather(1, base_order[:, TOP_K - 1:TOP_K])
        candidate_signals = [base, base_rank.float().log1p(), base - cutoff, exact, neighbor, means, maxima, minima, single_means, prior_size, prior.expand_as(base)]
        context_signals = [n_symptoms, exact_support[:, None], smallest_support[:, None].log1p(), overlap.amax(dim=1, keepdim=True), mass.log1p()]
        evidence = torch.stack([signal.gather(1, items) for signal in candidate_signals] + [signal.expand_as(items) for signal in context_signals], dim=2)
        if not torch.isfinite(evidence).all():
            raise ValueError('候选特征含 NaN 或 Inf')
        item_batches.append(items.numpy())
        feature_batches.append(evidence.numpy())
    return Candidates(keys, np.concatenate(item_batches), np.concatenate(feature_batches))
