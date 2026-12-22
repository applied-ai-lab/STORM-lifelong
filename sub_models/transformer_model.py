import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, rearrange

from sub_models.attention_blocks import get_vector_mask
from sub_models.attention_blocks import PositionalEncoding1D, AttentionBlock, AttentionBlockKVCache


def encode_action(action, action_dim, action_kind):
    """Stem input for an action: one-hot for discrete, the vector for continuous.

    Continuous actions are clipped to the env's [-1, 1] box here: the agent's raw
    (unclipped) imagination samples then reach the model as the action the env would
    execute, and replayed env actions are unchanged.
    """
    if action_kind == "discrete":
        return F.one_hot(action.long(), action_dim).float()
    if action_kind == "continuous":
        return action.float().clamp(-1.0, 1.0)
    raise ValueError(f"Unknown action_kind: {action_kind!r}")



class StochasticTransformer(nn.Module):
    def __init__(self, stoch_dim, action_dim, feat_dim, num_layers, num_heads, max_length, dropout,
                 action_kind="discrete"):
        super().__init__()
        self.action_dim = action_dim
        # "discrete": integer actions, one-hot encoded; "continuous": a float vector of
        # size action_dim, fed to the stem as is.
        self.action_kind = action_kind

        # mix image_embedding and action
        self.stem = nn.Sequential(
            nn.Linear(stoch_dim+action_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim)
        )
        self.position_encoding = PositionalEncoding1D(max_length=max_length, embed_dim=feat_dim)
        self.layer_stack = nn.ModuleList([
            AttentionBlock(feat_dim=feat_dim, hidden_dim=feat_dim*2, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(feat_dim, eps=1e-6)  # TODO: check if this is necessary

        self.head = nn.Linear(feat_dim, stoch_dim)

    def forward(self, samples, action, mask):
        action = encode_action(action, self.action_dim, self.action_kind)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding(feats)
        feats = self.layer_norm(feats)

        for enc_layer in self.layer_stack:
            feats, attn = enc_layer(feats, mask)

        feat = self.head(feats)
        return feat


class StochasticTransformerKVCache(nn.Module):
    def __init__(self, stoch_dim, action_dim, feat_dim, num_layers, num_heads, max_length, dropout,
                 action_kind="discrete"):
        super().__init__()
        self.action_dim = action_dim
        # "discrete": integer actions, one-hot encoded; "continuous": a float vector of
        # size action_dim, fed to the stem as is.
        self.action_kind = action_kind
        self.feat_dim = feat_dim

        # mix image_embedding and action
        self.stem = nn.Sequential(
            nn.Linear(stoch_dim+action_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim)
        )
        self.position_encoding = PositionalEncoding1D(max_length=max_length, embed_dim=feat_dim)
        self.layer_stack = nn.ModuleList([
            AttentionBlockKVCache(feat_dim=feat_dim, hidden_dim=feat_dim*2, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.layer_norm = nn.LayerNorm(feat_dim, eps=1e-6)  # TODO: check if this is necessary

    def forward(self, samples, action, mask):
        '''
        Normal forward pass
        '''
        action = encode_action(action, self.action_dim, self.action_kind)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding(feats)
        feats = self.layer_norm(feats)

        for layer in self.layer_stack:
            feats, attn = layer(feats, feats, feats, mask)

        return feats

    def reset_kv_cache_list(self, batch_size, dtype, device="cuda"):
        '''
        Reset self.kv_cache_list
        '''
        self.kv_cache_list = []
        for layer in self.layer_stack:
            self.kv_cache_list.append(torch.zeros(size=(batch_size, 0, self.feat_dim), dtype=dtype, device=device))

    def forward_with_kv_cache(self, samples, action):
        '''
        Forward pass with kv_cache, cache stored in self.kv_cache_list
        '''
        feats, self.kv_cache_list = self.step_with_kv_cache(samples, action, self.kv_cache_list)
        return feats

    def step_with_kv_cache(self, samples, action, kv_cache_list):
        '''
        forward_with_kv_cache without side effects: the cache goes in and the extended cache
        comes out (what a compiled or CUDA-graphed imagination step needs)
        '''
        assert samples.shape[1] == 1
        mask = get_vector_mask(kv_cache_list[0].shape[1]+1, samples.device)

        action = encode_action(action, self.action_dim, self.action_kind)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding.forward_with_position(feats, position=kv_cache_list[0].shape[1])
        feats = self.layer_norm(feats)

        new_cache = []
        for idx, layer in enumerate(self.layer_stack):
            kv = torch.cat([kv_cache_list[idx], feats], dim=1)
            new_cache.append(kv)
            feats, attn = layer(feats, kv, kv, mask)

        return feats, new_cache

    def step_with_static_cache(self, samples, action, kv_cache_list, position):
        '''
        step_with_kv_cache with a cache of fixed length: ``kv_cache_list`` holds (B, L, D) tensors
        whose first ``position`` entries are filled, ``position`` a one-element long tensor. The
        new frame goes into slot ``position`` and attention masks the slots after it, so every
        step has the same shapes (one CUDA graph serves them all) and computes what
        step_with_kv_cache does on the filled prefix.
        '''
        assert samples.shape[1] == 1
        length = kv_cache_list[0].shape[1]
        mask = (torch.arange(length, device=samples.device) <= position).view(1, 1, length)

        action = encode_action(action, self.action_dim, self.action_kind)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = feats + self.position_encoding.pos_emb(position).view(1, 1, -1)
        feats = self.layer_norm(feats)

        new_cache = []
        for idx, layer in enumerate(self.layer_stack):
            kv = kv_cache_list[idx].index_copy(1, position, feats)
            new_cache.append(kv)
            feats, attn = layer(feats, kv, kv, mask)

        return feats, new_cache
