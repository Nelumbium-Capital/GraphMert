"""GraphMERT: Graphical Multidirectional Encoder Representations from Transformers.

Main model implementation that combines:
- Chain graph encoding for unified syntactic-semantic representation
- H-GAT for relation embeddings
- Attention decay mask for graph-aware attention
- MLM and MNM training objectives
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from transformers import BertModel, BertConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GraphMERTConfig
from models.hgat import HGATEncoder
from models.attention import AttentionDecayMask, create_attention_mask_from_graph


class GraphMERTEmbeddings(nn.Module):
    """Embeddings for GraphMERT with special token support.

    Extends standard BERT embeddings to handle:
    - [REL], [HEAD], [TAIL] special tokens
    - Relation embeddings from H-GAT
    """

    def __init__(self, config: GraphMERTConfig):
        """Initialize embeddings.

        Args:
            config: GraphMERT configuration
        """
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )
        self.token_type_embeddings = nn.Embedding(2, config.hidden_size)

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # Register position_ids buffer
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1))
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        rel_embeddings: Optional[torch.Tensor] = None,
        rel_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute embeddings.

        Args:
            input_ids: Token IDs (batch, seq_len)
            token_type_ids: Segment IDs (batch, seq_len)
            position_ids: Position IDs (batch, seq_len)
            rel_embeddings: H-GAT relation embeddings (batch, num_rels, hidden)
            rel_positions: Positions of [REL] tokens (batch, num_rels)

        Returns:
            embeddings: Combined embeddings (batch, seq_len, hidden)
        """
        seq_length = input_ids.shape[1]

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        # Get base embeddings
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)

        embeddings = word_embeds + position_embeds + token_type_embeds

        # Replace [REL] token embeddings with H-GAT embeddings
        if rel_embeddings is not None and rel_positions is not None:
            batch_size = input_ids.shape[0]
            for b in range(batch_size):
                for i, pos in enumerate(rel_positions[b]):
                    if pos >= 0:  # -1 indicates padding
                        embeddings[b, pos] = rel_embeddings[b, i]

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings


class GraphMERTLayer(nn.Module):
    """Single transformer layer with graph-aware attention."""

    def __init__(self, config: GraphMERTConfig):
        """Initialize layer.

        Args:
            config: GraphMERT configuration
        """
        super().__init__()
        self.attention = GraphMERTAttention(config)
        self.intermediate = nn.Linear(config.hidden_size, config.intermediate_size)
        self.output = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.LayerNorm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        distance_matrix: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            hidden_states: Input (batch, seq_len, hidden)
            distance_matrix: Graph distances (batch, seq_len, seq_len)
            attention_mask: Padding mask (batch, seq_len)

        Returns:
            output: Layer output (batch, seq_len, hidden)
        """
        # Self-attention with residual
        attn_output = self.attention(hidden_states, distance_matrix, attention_mask)
        hidden_states = self.LayerNorm1(hidden_states + attn_output)

        # FFN with residual
        intermediate = F.gelu(self.intermediate(hidden_states))
        output = self.output(intermediate)
        output = self.dropout(output)
        output = self.LayerNorm2(hidden_states + output)

        return output


class GraphMERTAttention(nn.Module):
    """Multi-head attention with graph-aware decay mask."""

    def __init__(self, config: GraphMERTConfig):
        """Initialize attention.

        Args:
            config: GraphMERT configuration
        """
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.decay_alpha = config.attention_decay_alpha

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.output = nn.Linear(config.hidden_size, config.hidden_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.decay_mask = AttentionDecayMask(self.decay_alpha)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape for multi-head attention."""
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
        """Forward pass."""
        # Compute Q, K, V
        query = self.transpose_for_scores(self.query(hidden_states))
        key = self.transpose_for_scores(self.key(hidden_states))
        value = self.transpose_for_scores(self.value(hidden_states))

        # Attention scores
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / (self.attention_head_size ** 0.5)

        # Apply decay mask
        decay = self.decay_mask(distance_matrix, attention_mask)
        decay = decay.unsqueeze(1)  # (batch, 1, seq, seq)

        # Additive mask from decay
        eps = 1e-9
        scores = scores + torch.log(decay + eps)

        # Softmax and dropout
        probs = F.softmax(scores, dim=-1)
        probs = self.dropout(probs)

        # Compute context
        context = torch.matmul(probs, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(context.size(0), context.size(1), -1)

        output = self.output(context)
        output = self.dropout(output)

        return output


class GraphMERT(nn.Module):
    """GraphMERT: Main model class.

    Encoder-only transformer that combines chain graph encoding,
    H-GAT relation embeddings, and attention decay masking for
    knowledge graph extraction from text.
    """

    def __init__(self, config: GraphMERTConfig):
        """Initialize GraphMERT.

        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config

        # Embeddings
        self.embeddings = GraphMERTEmbeddings(config)

        # H-GAT encoder for relation embeddings
        self.hgat_encoder = HGATEncoder(
            hidden_size=config.hidden_size,
            num_heads=config.hgat_num_heads,
            dropout=config.hgat_dropout,
            num_relations=config.num_relations,
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            GraphMERTLayer(config) for _ in range(config.num_hidden_layers)
        ])

        # Output heads
        self.mlm_head = MLMHead(config)
        self.mnm_head = MNMHead(config)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        distance_matrix: torch.Tensor,
        relation_ids: Optional[torch.Tensor] = None,
        rel_positions: Optional[torch.Tensor] = None,
        kg_adjacency: Optional[torch.Tensor] = None,
        mlm_labels: Optional[torch.Tensor] = None,
        mnm_labels: Optional[torch.Tensor] = None,
        mnm_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            input_ids: Token IDs (batch, seq_len)
            attention_mask: Padding mask (batch, seq_len)
            distance_matrix: Graph distances (batch, seq_len, seq_len)
            relation_ids: Relation type IDs (batch, num_triples)
            rel_positions: Positions of [REL] tokens (batch, num_triples)
            kg_adjacency: KG subgraph adjacency (batch, seq_len, seq_len)
            mlm_labels: MLM target labels (batch, seq_len)
            mnm_labels: MNM target labels (batch, num_masked_nodes)
            mnm_positions: Positions of masked nodes (batch, num_masked_nodes)

        Returns:
            Dictionary containing:
                - last_hidden_state: Final hidden states
                - mlm_loss: MLM loss (if labels provided)
                - mnm_loss: MNM loss (if labels provided)
                - mlm_logits: MLM prediction logits
                - mnm_logits: MNM prediction logits
        """
        # Get H-GAT relation embeddings if KG is provided
        rel_embeddings = None
        if relation_ids is not None and kg_adjacency is not None:
            # First pass through embeddings without rel_embeddings
            initial_embeds = self.embeddings(input_ids)
            rel_embeddings = self.hgat_encoder(
                initial_embeds, relation_ids, kg_adjacency, rel_positions
            )

        # Get full embeddings with relation embeddings
        hidden_states = self.embeddings(
            input_ids,
            rel_embeddings=rel_embeddings,
            rel_positions=rel_positions
        )

        # Pass through transformer layers
        for layer in self.layers:
            hidden_states = layer(hidden_states, distance_matrix, attention_mask)

        outputs = {"last_hidden_state": hidden_states}

        # MLM prediction
        mlm_logits = self.mlm_head(hidden_states)
        outputs["mlm_logits"] = mlm_logits

        if mlm_labels is not None:
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.config.vocab_size),
                mlm_labels.view(-1),
                ignore_index=-100
            )
            outputs["mlm_loss"] = mlm_loss

        # MNM prediction
        if mnm_positions is not None:
            mnm_logits = self.mnm_head(hidden_states, mnm_positions)
            outputs["mnm_logits"] = mnm_logits

            if mnm_labels is not None:
                mnm_loss = F.binary_cross_entropy_with_logits(
                    mnm_logits,
                    mnm_labels.float()
                )
                outputs["mnm_loss"] = mnm_loss

        return outputs

    def get_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        distance_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Get hidden states without computing losses.

        Useful for inference/embedding extraction.
        """
        hidden_states = self.embeddings(input_ids)

        for layer in self.layers:
            hidden_states = layer(hidden_states, distance_matrix, attention_mask)

        return hidden_states


class MLMHead(nn.Module):
    """Masked Language Modeling prediction head."""

    def __init__(self, config: GraphMERTConfig):
        """Initialize MLM head.

        Args:
            config: Model configuration
        """
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.decoder.bias = self.bias

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Predict masked tokens.

        Args:
            hidden_states: (batch, seq_len, hidden)

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        hidden_states = self.dense(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        logits = self.decoder(hidden_states)
        return logits


class MNMHead(nn.Module):
    """Masked Node Modeling prediction head.

    Predicts the original UMLS concept for masked [TAIL] tokens.
    Uses binary cross-entropy with negative sampling.
    """

    def __init__(self, config: GraphMERTConfig):
        """Initialize MNM head.

        Args:
            config: Model configuration
        """
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        # Output dimension depends on number of candidate concepts
        # This is set dynamically during training
        self.output = nn.Linear(config.hidden_size, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mnm_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Predict masked node concepts.

        Args:
            hidden_states: (batch, seq_len, hidden)
            mnm_positions: Positions of masked nodes (batch, num_masked)

        Returns:
            logits: Prediction logits (batch, num_masked)
        """
        batch_size = hidden_states.shape[0]

        # Extract hidden states at masked positions
        batch_indices = torch.arange(batch_size, device=hidden_states.device)
        batch_indices = batch_indices.unsqueeze(1).expand_as(mnm_positions)

        masked_hidden = hidden_states[batch_indices, mnm_positions]

        # Prediction
        masked_hidden = self.dense(masked_hidden)
        masked_hidden = F.gelu(masked_hidden)
        masked_hidden = self.layer_norm(masked_hidden)
        logits = self.output(masked_hidden).squeeze(-1)

        return logits


def create_graphmert_model(
    vocab_size: int = 28895,
    pretrained_path: Optional[str] = None,
) -> GraphMERT:
    """Create a GraphMERT model.

    Args:
        vocab_size: Vocabulary size
        pretrained_path: Path to pretrained weights

    Returns:
        GraphMERT model instance
    """
    config = GraphMERTConfig(vocab_size=vocab_size)
    model = GraphMERT(config)

    if pretrained_path:
        state_dict = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(state_dict)

    return model
