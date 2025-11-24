"""Attention Decay Mask for GraphMERT.

This module implements the exponential decay attention mask based on
shortest path distances in the chain graph.
"""

import torch
import torch.nn as nn
from typing import Optional


class AttentionDecayMask(nn.Module):
    """Exponential decay attention mask based on graph distances.

    Instead of binary attention masks, this module creates soft attention
    masks where attention weights decay exponentially with graph distance:

        mask[i,j] = exp(-alpha * distance[i,j])

    This allows the model to attend more strongly to nearby nodes while
    still maintaining some attention to distant nodes.
    """

    def __init__(self, decay_alpha: float = 0.1):
        """Initialize AttentionDecayMask.

        Args:
            decay_alpha: Decay factor for exponential decay. Higher values
                        cause faster decay (more local attention).
        """
        super().__init__()
        self.decay_alpha = decay_alpha

    def forward(
        self,
        distance_matrix: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute attention decay mask from distance matrix.

        Args:
            distance_matrix: Shortest path distances (batch, seq_len, seq_len)
            attention_mask: Optional binary mask for padding (batch, seq_len)

        Returns:
            decay_mask: Soft attention mask (batch, seq_len, seq_len)
        """
        # Compute exponential decay
        decay_mask = torch.exp(-self.decay_alpha * distance_matrix)

        # Apply padding mask if provided
        if attention_mask is not None:
            # attention_mask: (batch, seq_len) -> (batch, 1, seq_len)
            # for broadcasting with decay_mask
            padding_mask = attention_mask.unsqueeze(1)
            decay_mask = decay_mask * padding_mask

            # Also mask out attention FROM padded positions
            padding_mask_src = attention_mask.unsqueeze(2)
            decay_mask = decay_mask * padding_mask_src

        return decay_mask

    def create_causal_decay_mask(
        self,
        distance_matrix: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Create causal (autoregressive) decay mask.

        This is not used in GraphMERT (which is encoder-only) but
        provided for potential decoder variants.

        Args:
            distance_matrix: Shortest path distances (batch, seq_len, seq_len)
            attention_mask: Optional padding mask (batch, seq_len)

        Returns:
            causal_decay_mask: Lower triangular decay mask
        """
        seq_len = distance_matrix.shape[1]
        device = distance_matrix.device

        # Create causal mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device))

        # Compute decay mask
        decay_mask = self.forward(distance_matrix, attention_mask)

        # Combine with causal mask
        return decay_mask * causal_mask


def create_attention_mask_from_graph(
    adjacency_matrix: torch.Tensor,
    distance_matrix: torch.Tensor,
    attention_mask: torch.Tensor,
    decay_alpha: float = 0.1,
    num_attention_heads: int = 8,
) -> torch.Tensor:
    """Create full attention mask for transformer from graph structure.

    This function creates the attention mask that will be used by the
    transformer's multi-head attention layers.

    Args:
        adjacency_matrix: Binary adjacency (batch, seq_len, seq_len)
        distance_matrix: Shortest path distances (batch, seq_len, seq_len)
        attention_mask: Padding mask (batch, seq_len)
        decay_alpha: Decay factor for exponential decay
        num_attention_heads: Number of attention heads

    Returns:
        attention_mask: Full attention mask (batch, heads, seq_len, seq_len)
    """
    batch_size, seq_len = attention_mask.shape

    # Create decay mask
    decay_module = AttentionDecayMask(decay_alpha)
    decay_mask = decay_module(distance_matrix, attention_mask)

    # Expand for multiple attention heads
    # (batch, seq_len, seq_len) -> (batch, 1, seq_len, seq_len)
    decay_mask = decay_mask.unsqueeze(1)
    # -> (batch, num_heads, seq_len, seq_len)
    decay_mask = decay_mask.expand(-1, num_attention_heads, -1, -1)

    # Convert to attention mask format expected by transformers
    # 0 means attend, -inf means don't attend
    # We convert decay values to additive mask:
    # attention_scores = attention_scores + log(decay_mask)
    # This is equivalent to multiplying softmax input by decay

    # Avoid log(0)
    eps = 1e-9
    additive_mask = torch.log(decay_mask + eps)

    return additive_mask


class GraphAwareAttention(nn.Module):
    """Multi-head attention with graph-aware decay mask.

    This extends standard multi-head attention to incorporate
    the chain graph structure through exponential decay masking.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_probs_dropout_prob: float = 0.1,
        decay_alpha: float = 0.1,
    ):
        """Initialize GraphAwareAttention.

        Args:
            hidden_size: Hidden dimension size
            num_attention_heads: Number of attention heads
            attention_probs_dropout_prob: Dropout probability
            decay_alpha: Decay factor for attention mask
        """
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.decay_alpha = decay_alpha

        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(attention_probs_dropout_prob)
        self.decay_mask = AttentionDecayMask(decay_alpha)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape tensor for multi-head attention.

        Args:
            x: Input tensor (batch, seq_len, all_head_size)

        Returns:
            Reshaped tensor (batch, num_heads, seq_len, head_size)
        """
        new_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size
        )
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        distance_matrix: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with graph-aware attention.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size)
            distance_matrix: Graph distances (batch, seq_len, seq_len)
            attention_mask: Padding mask (batch, seq_len)

        Returns:
            context: Attended output (batch, seq_len, hidden_size)
        """
        # Compute Q, K, V
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))

        # Compute attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / (self.attention_head_size ** 0.5)

        # Apply graph-aware decay mask
        decay_mask = self.decay_mask(distance_matrix, attention_mask)
        # (batch, seq, seq) -> (batch, 1, seq, seq)
        decay_mask = decay_mask.unsqueeze(1)

        # Convert to additive mask
        eps = 1e-9
        additive_mask = torch.log(decay_mask + eps)
        attention_scores = attention_scores + additive_mask

        # Softmax and dropout
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # Compute context
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()

        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_shape)

        return context_layer
