from catboost_rerank import Candidates
from catboost_rerank import FOLDS
from catboost_rerank import case_keys
from catboost_rerank import group_targets
from catboost_stat_rerank import FEATURE_NAMES
from catboost_stat_rerank import make_statistical_candidates
from data import make_labels
from dataclasses import dataclass
from symptom_kernel_ridge import symptom_key
from symptom_kernel_ridge import symptom_matrix
from torch import nn
from torch.nn import functional as F
import numpy as np
import torch

@dataclass
class CooccurrenceGraph:
    symptom_neighbors: torch.Tensor
    herb_neighbors: torch.Tensor
    herbs_for_symptoms: torch.Tensor
    symptoms_for_herbs: torch.Tensor

def normalized_edges(cooccurrence, neighbors=32):
    weights = cooccurrence.log1p() / (1 + cooccurrence.sum(dim=0)).pow(0.35)
    indices = weights.argsort(dim=1, descending=True, stable=True)[:, :neighbors]
    weights = torch.zeros_like(weights).scatter_(1, indices, weights.gather(1, indices))
    return F.normalize(weights, p=1, dim=1)

def cooccurrence_graph(features, labels, reference_ids, num_symptoms, num_items):
    symptoms = symptom_matrix([symptom_key(features[uid]) for uid in reference_ids], num_symptoms)
    herbs = make_labels(reference_ids, labels, num_items, 'cpu')
    symptom_weight = symptoms / symptoms.sum(dim=1, keepdim=True)
    herb_weight = herbs / herbs.sum(dim=1, keepdim=True)
    symptom_cooccurrence = symptom_weight.T @ symptoms
    herb_cooccurrence = herb_weight.T @ herbs
    cross_cooccurrence = symptom_weight.T @ herbs
    return CooccurrenceGraph(normalized_edges(symptom_cooccurrence.fill_diagonal_(0)), normalized_edges(herb_cooccurrence.fill_diagonal_(0)), normalized_edges(cross_cooccurrence), normalized_edges(cross_cooccurrence.T))

class RelationConv(nn.Module):

    def __init__(self, hidden):
        super().__init__()
        self.symptom_message = nn.Linear(hidden, hidden, bias=False)
        self.herb_message = nn.Linear(hidden, hidden, bias=False)
        self.symptom_to_herb = nn.Linear(hidden, hidden, bias=False)
        self.herb_to_symptom = nn.Linear(hidden, hidden, bias=False)
        self.symptom_norm = nn.LayerNorm(hidden)
        self.herb_norm = nn.LayerNorm(hidden)

    def forward(self, graph, symptoms, herbs):
        symptom_messages = graph.symptom_neighbors @ self.symptom_message(symptoms) + graph.herbs_for_symptoms @ self.herb_to_symptom(herbs)
        herb_messages = graph.herb_neighbors @ self.herb_message(herbs) + graph.symptoms_for_herbs @ self.symptom_to_herb(symptoms)
        return (self.symptom_norm(symptoms + F.dropout(F.gelu(symptom_messages), 0.15, self.training)), self.herb_norm(herbs + F.dropout(F.gelu(herb_messages), 0.15, self.training)))

class HerbGraphRanker(nn.Module):

    def __init__(self, symptom_vectors, herb_vectors, hidden):
        super().__init__()
        for name, vectors in (('symptom_names', symptom_vectors), ('herb_names', herb_vectors)):
            self.register_buffer(name, F.normalize(vectors, dim=1) * vectors.shape[1] ** 0.5, persistent=False)
        self.symptom_input = nn.Sequential(nn.Linear(symptom_vectors.shape[1], hidden), nn.LayerNorm(hidden))
        self.herb_input = nn.Sequential(nn.Linear(herb_vectors.shape[1], hidden), nn.LayerNorm(hidden))
        self.convolutions = nn.ModuleList((RelationConv(hidden) for _ in range(2)))
        self.symptom_attention = nn.Linear(hidden, 1)
        self.query_projection = nn.Linear(hidden, hidden // 2)
        self.herb_projection = nn.Linear(hidden, hidden // 2)
        self.decoder = nn.Sequential(nn.Linear(len(FEATURE_NAMES) + hidden // 2, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer('evidence_mean', torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer('evidence_scale', torch.ones(len(FEATURE_NAMES)))

    def propagate(self, graph, symptoms, herbs):
        for convolution in self.convolutions:
            symptoms, herbs = convolution(graph, symptoms, herbs)
        return (symptoms, herbs)

    def encode_graph(self, graph):
        symptoms = self.symptom_input(self.symptom_names)
        herbs = self.herb_input(self.herb_names)
        symptoms, herbs = self.propagate(graph, symptoms, herbs)
        attention = self.symptom_attention(symptoms).squeeze(-1).sigmoid() + 0.5
        return (self.query_projection(symptoms), self.herb_projection(herbs), attention)

    def forward(self, encoded, symptom_sets, item_ids, evidence):
        symptoms, herbs, attention = encoded
        query = F.normalize(symptom_sets * attention, p=1, dim=1) @ symptoms
        interaction = query[:, None, :] * herbs[item_ids]
        evidence = ((evidence - self.evidence_mean) / self.evidence_scale).clamp(-8, 8)
        return 0.1 * self.decoder(torch.cat((interaction, evidence), dim=-1)).squeeze(-1)

@dataclass
class GraphQueries:
    graph: CooccurrenceGraph
    candidates: Candidates
    symptom_sets: torch.Tensor
    item_ids: torch.Tensor
    evidence: torch.Tensor

@dataclass
class GraphTrainingFold:
    queries: GraphQueries
    residuals: torch.Tensor
    weights: torch.Tensor
    target_totals: torch.Tensor | None = None

def prepare_queries(features, labels, reference_ids, query_ids, num_items, name_affinity, config):
    keys = case_keys(features, query_ids)
    candidates = make_statistical_candidates(features, labels, reference_ids, keys, num_items, name_affinity, config)
    return GraphQueries(cooccurrence_graph(features, labels, reference_ids, len(name_affinity), num_items), candidates, symptom_matrix(keys, len(name_affinity)), torch.from_numpy(candidates.items), torch.from_numpy(candidates.evidence))

def training_partitions(reference_ids, seed):
    if len(reference_ids) < FOLDS:
        raise ValueError(f'折外训练至少需要 {FOLDS} 条去重处方')
    partitions = np.array_split(np.random.default_rng(seed).permutation(reference_ids), FOLDS)
    for fold, heldout in enumerate(partitions):
        reference = sorted((uid for i, part in enumerate(partitions) if i != fold for uid in part.tolist()))
        yield (reference, sorted(heldout.tolist()))

def training_folds(features, labels, reference_ids, num_items, name_affinity, config, seed, *, query_builder=prepare_queries):
    folds = []
    for fold, (reference, query_ids) in enumerate(training_partitions(reference_ids, seed)):
        queries = query_builder(features, labels, reference, query_ids, num_items, name_affinity, config)
        counts, totals = group_targets(features, labels, query_ids, queries.candidates.keys, num_items)
        target_totals = totals.gather(1, queries.item_ids)
        targets = target_totals / counts[:, None]
        residuals = targets - queries.evidence[:, :, 0]
        log_rank = queries.evidence[:, :, FEATURE_NAMES.index('log_kernel_rank')]
        weights = counts[:, None] * (1 + 2 * (-log_rank).exp())
        folds.append(GraphTrainingFold(queries, residuals, weights, target_totals))
        print(f'折外图 {fold + 1}/{FOLDS}，建图 {len(reference)} 条，监督 {len(query_ids)} 条', flush=True)
    return folds

@torch.inference_mode()
def predict_adjustment(model, queries, batch_size):
    model.eval()
    encoded = model.encode_graph(queries.graph)
    parts = []
    for start in range(0, len(queries.item_ids), batch_size):
        rows = slice(start, start + batch_size)
        parts.append(model(encoded, queries.symptom_sets[rows], queries.item_ids[rows], queries.evidence[rows]))
    adjustment = torch.cat(parts)
    if not torch.isfinite(adjustment).all():
        raise ValueError('图网络排序分数含 NaN 或 Inf')
    return adjustment.cpu().numpy()
