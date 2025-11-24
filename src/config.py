"""Configuration for GraphMERT model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class GraphMERTConfig:
    """Configuration class for GraphMERT model.

    Based on the paper specifications:
    - 12 hidden layers
    - 8 attention heads
    - 512 hidden size
    - ~80M parameters
    """

    # Model architecture
    vocab_size: int = 28895  # BioMedBERT tokenizer
    hidden_size: int = 512
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    intermediate_size: int = 2048  # 4x hidden_size
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-12

    # Special tokens
    pad_token_id: int = 0
    rel_token_id: int = 1  # [REL] token
    head_token_id: int = 2  # [HEAD] token
    tail_token_id: int = 3  # [TAIL] token
    mask_token_id: int = 4  # [MASK] token

    # H-GAT configuration
    hgat_hidden_size: int = 512
    hgat_num_heads: int = 8
    hgat_num_layers: int = 2
    hgat_dropout: float = 0.1

    # Attention decay
    attention_decay_alpha: float = 0.1  # Decay factor for exponential decay

    # Training
    mlm_probability: float = 0.15
    span_mask_geometric_p: float = 0.2  # Geometric distribution for span masking

    # Number of relations in seed KG (UMLS)
    num_relations: int = 100  # Placeholder, update based on actual UMLS relations

    def __post_init__(self):
        """Validate configuration."""
        assert self.hidden_size % self.num_attention_heads == 0, \
            "hidden_size must be divisible by num_attention_heads"
