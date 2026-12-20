from dataclasses import dataclass
import torch

TOP_K = 5

TRAIN_SEED = 2026

@dataclass(frozen=True)
class KernelConfig:
    idf_power: float = 0.6
    semantic_weight: float = 0.5
    semantic_degree: int = 5
    set_degree: int = 4
    exact_weight: float = 1.0
    ridge: float = 3.0

def symptom_key(symptom_ids):
    return tuple(sorted(symptom_ids))

def symptom_matrix(keys, num_symptoms):
    matrix = torch.zeros((len(keys), num_symptoms), dtype=torch.float32)
    for row, key in enumerate(keys):
        matrix[row, list(key)] = 1
    return matrix

def encode_sets(matrix, weights, symptom_kernel):
    weighted = matrix * weights
    norms = (weighted @ symptom_kernel * weighted).sum(dim=1, keepdim=True).sqrt()
    return weighted / norms

def set_kernel(similarity, config):
    return 0.5 * (similarity + similarity.pow(config.set_degree))

@dataclass
class KernelRecommender:
    config: KernelConfig
    symptom_weights: torch.Tensor
    symptom_kernel: torch.Tensor
    support_keys: list[tuple[int, ...]]
    support_embeddings: torch.Tensor
    coefficients: torch.Tensor
    prior: torch.Tensor

@torch.inference_mode()
def fit(features, labels, user_ids, num_items, symptom_kernel, config):
    by_user = {uid: symptom_key(features[uid]) for uid in user_ids}
    keys = sorted(set(by_user.values()))
    groups = {key: row for row, key in enumerate(keys)}
    counts = torch.zeros(len(keys))
    contributions = torch.zeros((len(keys), num_items))
    for uid, key in by_user.items():
        row = groups[key]
        counts[row] += 1
        items = sorted(labels[uid])
        contributions[row, items] += 2.0 / (TOP_K + len(items))
    matrix = symptom_matrix(keys, len(symptom_kernel))
    frequency = counts @ matrix
    idf = ((len(user_ids) + 1) / (frequency + 1)).log() + 1
    weights = idf.pow(config.idf_power / 2)
    encoded = encode_sets(matrix, weights, symptom_kernel)
    similarity = encoded @ symptom_kernel @ encoded.T
    similarity = (similarity + similarity.T) * 0.5
    kernel = set_kernel(similarity, config)
    kernel.diagonal().add_(config.exact_weight + config.ridge / counts)
    prior = contributions.sum(dim=0) / len(user_ids)
    residuals = contributions / counts[:, None] - prior
    coefficients = torch.cholesky_solve(residuals, torch.linalg.cholesky(kernel))
    return KernelRecommender(config, weights, symptom_kernel, keys, encoded, coefficients, prior)
