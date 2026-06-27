import torch
from torch import nn
import math
import gzip
from pathlib import Path
from enum import Enum

"""
MageZero Neural Network architecture for AlphaZero style MCTS:
2M sparse embedding bag -> 512D embedding layer -> 256D hidden layer -> (3 x 128D policy heads + 2D binary policy head + 1D value head)

Policy heads are for each decision type (disjoint action spaces) they are:
128D PriorityA (priority actions for PlayerA - which is this agent)
128D PriorityB (priority actions for PlayerB - which is the opponent)
128D Choose Target (target choices for both players)
2D Choose Use (binary decisions for either player - this is used for selecting attackers and blockers)
"""
ACTIONS_MAX = 128
GLOBAL_MAX = 2000000



PRIORITY_A_MAX = 128
PRIORITY_B_MAX = 128
TARGETS_MAX = 128
BINARY_MAX = 2
COMPACT_CHECKPOINT_FORMAT = "magezero_compact_v1"


class ActionType(Enum):
    PRIORITY = 0
    CHOOSE_TARGET = 3
    CHOOSE_USE = 5

def head_weight(K: int) -> float:
    """
    Analytic loss weight to equalize baseline CE scales:
    lambda_K = ln(2) / ln(K)
    """
    if K <= 1:
        raise ValueError("K must be >= 2 for cross-entropy.")
    return math.log(2.0) / math.log(float(K))

#per head weights
lambda_pA = head_weight(PRIORITY_A_MAX)
lambda_pB = head_weight(PRIORITY_B_MAX)
lambda_t = head_weight(TARGETS_MAX)
lambda_b = head_weight(BINARY_MAX)


class Net(nn.Module):
    def __init__(self, num_embeddings, policy_size_A):
        super().__init__()


        embedding_dim = 512  # Output of EmbeddingBag
        hidden_dim_mlp = 256  # Output of the main MLP block
        self.embedding_bag = nn.EmbeddingBag(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            mode='sum',
            sparse=True,
            max_norm=1
        )
        self.embedding_bias = nn.Parameter(torch.zeros(embedding_dim))
        self.input_dropout = 0
        #self.embedding_norm = nn.LayerNorm(embedding_dim)
        self.embedding_dropout = nn.Dropout(p=0.5)
        self.l1_penalty = None

        self.fc_after_embedding = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim_mlp),  # From 512 to 256
            nn.ReLU(),
        )
        #policy heads (4 x 256->128 + 1 x 256->2)
        self.player_priority_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.opponent_priority_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.target_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.binary_head = nn.Linear(hidden_dim_mlp, 2)

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim_mlp, 1),  # From 256 to 1
            nn.Tanh()
        )

    def forward(self, indices, offsets):
        input_weights = None
        if self.training and self.input_dropout > 0:
            keep_mask = torch.rand_like(indices, dtype=torch.float32) > self.input_dropout
            keep_mask = keep_mask.to(torch.float32)
            input_weights = keep_mask / (1.0 - self.input_dropout)

        emb = self.embedding_bag(indices, offsets, per_sample_weights=input_weights)

        if self.training:
            self.l1_penalty = emb.abs().sum() * 1e-7

        #emb = emb + self.embedding_bias
        #emb = F.relu(emb)
        #emb = self.embedding_norm(emb)


        emb = self.embedding_dropout(emb)
        h = self.fc_after_embedding(emb)
        return self.player_priority_head(h), self.opponent_priority_head(h), self.target_head(h), self.binary_head(h), self.value_head(h).squeeze(-1)

def build_feature_remap(feature_ids, global_max=GLOBAL_MAX):
    feature_ids = torch.as_tensor(feature_ids, dtype=torch.long)
    remap = torch.full((global_max,), -1, dtype=torch.long)
    remap[feature_ids] = torch.arange(feature_ids.numel(), dtype=torch.long)
    return remap


def checkpoint_feature_ids(checkpoint, global_max=GLOBAL_MAX):
    if is_compact_checkpoint(checkpoint):
        return torch.as_tensor(checkpoint["feature_ids"], dtype=torch.long)
    return torch.arange(global_max, dtype=torch.long)


class NetTransformer(nn.Module):
    def __init__(self, num_embeddings, policy_size_A, feature_ids=None, global_max=GLOBAL_MAX):
        super().__init__()

        embedding_dim = 512
        hidden_dim_mlp = 256
        self.input_dropout = 0.3
        self.global_max = global_max
        self.uses_feature_remap = feature_ids is not None

        if feature_ids is not None:
            feature_ids = torch.as_tensor(feature_ids, dtype=torch.long)
            num_embeddings = int(feature_ids.numel())
            self.register_buffer("feature_remap", build_feature_remap(feature_ids, global_max), persistent=False)
            self.register_buffer("feature_ids", feature_ids.clone(), persistent=False)


        self.embedding = nn.Embedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            sparse=True,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=4,
            dim_feedforward=512, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.embedding_dropout = nn.Dropout(p=0.2)

        self.fc_after_embedding = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim_mlp),  # From 512 to 256
            nn.ReLU(),
        )
        #policy heads (4 x 256->128 + 1 x 256->2)
        self.player_priority_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.opponent_priority_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.target_head = nn.Linear(hidden_dim_mlp, policy_size_A)
        self.binary_head = nn.Linear(hidden_dim_mlp, 2)

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim_mlp, 1),  # From 256 to 1
            nn.Tanh()
        )

    def forward(self, indices, offsets):
        if self.uses_feature_remap:
            indices = self.feature_remap[indices]
            if torch.any(indices < 0):
                raise ValueError("input contains feature ids that are not present in the compact checkpoint")

        B = offsets.shape[0]
        ends = torch.cat([offsets[1:], torch.tensor([indices.shape[0]], device=offsets.device)])
        lengths = ends - offsets
        max_len = lengths.max().item()

        # reconstruct padded sequences
        padded = indices.new_zeros(B, max_len)
        mask = torch.zeros(B, max_len, dtype=torch.bool, device=indices.device)

        for i in range(B):
            l = lengths[i]
            padded[i, :l] = indices[offsets[i]:offsets[i] + l]
            mask[i, :l] = True

        if self.training and self.input_dropout > 0:
            drop = torch.rand(B, max_len, device=indices.device) < self.input_dropout
            drop = drop & mask  # only drop real tokens
            mask = mask & ~drop  # removed from attention


        emb = self.embedding(padded)  # (B, max_len, 512)
        emb = self.transformer(emb, src_key_padding_mask=~mask)  # (B, max_len, 512)

        # mean pool over real tokens
        #emb = (emb * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1).float()  # (B, 512)
        pool_count = mask.sum(1).clamp(min=1).unsqueeze(-1).float()
        emb = (emb * mask.unsqueeze(-1)).sum(1) / pool_count

        emb = self.embedding_dropout(emb)
        h = self.fc_after_embedding(emb)
        return self.player_priority_head(h), self.opponent_priority_head(h), self.target_head(h), self.binary_head(h), self.value_head(h).squeeze(-1)



def is_compact_checkpoint(checkpoint) -> bool:
    return isinstance(checkpoint, dict) and checkpoint.get("format") == COMPACT_CHECKPOINT_FORMAT


def load_checkpoint_into_model(model, checkpoint):
    source_state = checkpoint["model_state_dict"]
    target_state = model.state_dict()

    for name, value in source_state.items():
        if name == "embedding.weight":
            continue
        if name in target_state and target_state[name].shape == value.shape:
            target_state[name] = value.detach().to(dtype=target_state[name].dtype)

    source_embedding = source_state["embedding.weight"].detach()
    target_embedding = target_state["embedding.weight"]

    if getattr(model, "uses_feature_remap", False):
        target_feature_ids = model.feature_ids.detach().cpu()
        if is_compact_checkpoint(checkpoint):
            source_feature_ids = checkpoint_feature_ids(checkpoint, int(checkpoint.get("global_max", GLOBAL_MAX)))
            source_remap = build_feature_remap(source_feature_ids, int(checkpoint.get("global_max", GLOBAL_MAX)))
            source_rows = source_remap[target_feature_ids]
            valid = source_rows >= 0
            if valid.any():
                target_embedding[valid] = source_embedding[source_rows[valid]].to(dtype=target_embedding.dtype)
        else:
            target_embedding.copy_(source_embedding[target_feature_ids].to(dtype=target_embedding.dtype))
    elif is_compact_checkpoint(checkpoint):
        source_feature_ids = checkpoint_feature_ids(checkpoint, int(checkpoint.get("global_max", GLOBAL_MAX)))
        target_embedding[source_feature_ids] = source_embedding.to(dtype=target_embedding.dtype)
    else:
        target_embedding.copy_(source_embedding.to(dtype=target_embedding.dtype))

    target_state["embedding.weight"] = target_embedding
    model.load_state_dict(target_state)
    return model


def model_checkpoint(model, epoch, opt_sparse=None, opt_dense=None, avg_p_loss=None, avg_v_loss=None):
    checkpoint = {
        "format": COMPACT_CHECKPOINT_FORMAT if getattr(model, "uses_feature_remap", False) else "magezero_full_v1",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "global_max": int(getattr(model, "global_max", GLOBAL_MAX)),
        "policy_size_A": ACTIONS_MAX,
        "avg_p_loss": avg_p_loss,
        "avg_v_loss": avg_v_loss,
    }
    if getattr(model, "uses_feature_remap", False):
        checkpoint["feature_ids"] = model.feature_ids.detach().cpu()
    if opt_sparse is not None:
        checkpoint["optimizer_sparse_state_dict"] = opt_sparse.state_dict()
    if opt_dense is not None:
        checkpoint["optimizer_dense_state_dict"] = opt_dense.state_dict()
    return checkpoint


def model_from_checkpoint(checkpoint, device=None):
    if is_compact_checkpoint(checkpoint):
        model = NetTransformer(
            int(checkpoint.get("global_max", GLOBAL_MAX)),
            int(checkpoint.get("policy_size_A", ACTIONS_MAX)),
            feature_ids=checkpoint["feature_ids"],
            global_max=int(checkpoint.get("global_max", GLOBAL_MAX)),
        )
    else:
        model = NetTransformer(GLOBAL_MAX, ACTIONS_MAX)

    load_checkpoint_into_model(model, checkpoint)
    if device is not None:
        model = model.to(device)
    return model


def load_model(path, map_location=None, mmap=None):
    path = str(path)
    if path.endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return torch.load(f, map_location=map_location)
    kwargs = {}
    if mmap is not None:
        kwargs["mmap"] = mmap
    return torch.load(path, map_location=map_location, **kwargs)


def select_checkpoint_path(model_dir):
    model_dir = Path(model_dir)
    candidates = [
        model_dir / "model.pt.gz",
        model_dir / "model.compact.pt.gz",
    ]
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return candidates[0]
    return max(existing, key=lambda path: path.stat().st_mtime)

def normalize_policy_labels(raw: torch.Tensor) -> torch.Tensor:
    total = raw.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return raw / total
