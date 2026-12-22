"""Shared item representations and recommendation scores."""

import torch
from torch import nn
from torch.nn import functional as F


def prepare_features(values, removed_components):
    values = F.normalize(values.float(), dim=1)
    centered = values - values.mean(dim=0, keepdim=True)
    if removed_components:
        _, _, right_vectors = torch.linalg.svd(centered, full_matrices=False)
        components = right_vectors[:removed_components]
        centered = centered - (centered @ components.T) @ components
    return F.normalize(centered, dim=1)


class ItemGraph(nn.Module):
    def __init__(self, edges, user_count, item_count, feature_dim, hidden_dim, embedding_dim, layers):
        super().__init__()
        self.user_count = user_count
        self.layers = layers
        self.projector = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden_dim, embedding_dim),
        )
        users, items = edges
        graph_size = user_count + item_count
        src = torch.cat((users, user_count + items))
        dst = torch.cat((user_count + items, users))
        degree = torch.bincount(src, minlength=graph_size).float()
        adj_weights = (degree[src] * degree[dst]).clamp_min(1).rsqrt()
        adjacency = torch.sparse_coo_tensor(torch.stack((src, dst)), adj_weights, (graph_size, graph_size))
        user_degree = torch.bincount(users, minlength=user_count).float()
        user_means = torch.sparse_coo_tensor(edges, user_degree[users].reciprocal(), (user_count, item_count))
        self.register_buffer("adjacency", adjacency.coalesce(), persistent=False)
        self.register_buffer("user_means", user_means.coalesce(), persistent=False)

    def embeddings(self, features):
        user_input = torch.sparse.mm(self.user_means, features)
        values = torch.cat((self.projector(user_input), self.projector(features)), dim=0)
        states = [values]
        for _ in range(self.layers):
            values = torch.sparse.mm(self.adjacency, values)
            states.append(values)
        combined = torch.stack(states).mean(dim=0)
        return F.normalize(combined[: self.user_count], dim=1), F.normalize(
            combined[self.user_count :], dim=1
        )


def matching_scores(items, histories, lengths, history_length, temperature):
    steps = torch.arange(history_length, device=items.device)
    kept = lengths.clamp_max(history_length)
    positions = (lengths[:, None] - kept[:, None] + steps).clamp(0, histories.shape[1] - 1)
    valid = steps[None, :] < kept[:, None]
    query = items[histories.gather(1, positions)]
    similarities = torch.einsum("bkd,nd->bkn", F.normalize(query, dim=2), items)
    similarities = similarities.masked_fill(~valid.unsqueeze(-1), -torch.inf)
    return temperature * (
        torch.logsumexp(similarities / temperature, dim=1) - kept.to(items.dtype).log()[:, None]
    )


def user_side_scores(users, items, user_ids, histories, lengths):
    latest = histories[torch.arange(len(histories), device=histories.device), lengths - 1]
    latest_vector = F.normalize(items[latest], dim=1)
    return F.normalize(0.5 * users[user_ids] + 0.5 * latest_vector, dim=1) @ items.T


def mask_history(scores, histories, lengths):
    scores = scores.clone()
    valid = torch.arange(histories.shape[1], device=scores.device) < lengths[:, None]
    rows = torch.arange(len(histories), device=scores.device)[:, None].expand_as(histories)
    scores[rows[valid], histories[valid]] = -torch.inf
    return scores


def standardize(scores):
    valid = torch.isfinite(scores)
    count = valid.sum(dim=1, keepdim=True).clamp_min(1)
    safe = scores.masked_fill(~valid, 0.0)
    centered = (safe - safe.sum(dim=1, keepdim=True) / count) * valid
    variance = centered.square().sum(dim=1, keepdim=True) / count
    std = variance.clamp_min(1e-12).sqrt()
    return (centered / std).masked_fill(~valid, -torch.inf)


def recommendation_scores(users, items, matching_items, user_ids, histories, lengths, config):
    s_c = user_side_scores(users, items, user_ids, histories, lengths)
    s_c = standardize(mask_history(s_c, histories, lengths))
    s_m = matching_scores(
        matching_items, histories, lengths, config["history_length"], config["aggregation_temperature"]
    )
    s_m = standardize(mask_history(s_m, histories, lengths))
    return 0.5 * s_c + 0.5 * s_m, s_c, s_m
