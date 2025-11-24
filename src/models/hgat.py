"""Hierarchical Graph Attention Network (H-GAT) for GraphMERT.

This module implements the H-GAT architecture that creates relation embeddings
by aggregating information from the knowledge graph neighborhood.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GraphAttentionLayer(nn.Module):
    """Single Graph Attention Layer.

    Implements attention mechanism over graph neighbors as described in
    Graph Attention Networks (Veličković et al., 2018).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        concat: bool = True,
    ):
        """Initialize Graph Attention Layer.

        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension per head
            num_heads: Number of attention heads
            dropout: Dropout probability
            concat: If True, concatenate heads; else average
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat

        # Linear transformations for each head
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)

        # Attention parameters
        self.a_src = nn.Parameter(torch.zeros(num_heads, out_features))
        self.a_dst = nn.Parameter(torch.zeros(num_heads, out_features))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(
        self,
        x: torch.Tensor,
        adjacency_matrix: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features (batch_size, num_nodes, in_features)
            adjacency_matrix: Graph adjacency (batch_size, num_nodes, num_nodes)
            return_attention: Whether to return attention weights

        Returns:
            Updated node features (batch_size, num_nodes, out_features * num_heads)
            or (batch_size, num_nodes, out_features) if not concat
        """
        batch_size, num_nodes, _ = x.shape

        # Linear transformation: (batch, nodes, heads * out_features)
        h = self.W(x)
        # Reshape: (batch, nodes, heads, out_features)
        h = h.view(batch_size, num_nodes, self.num_heads, self.out_features)

        # Compute attention scores
        # Source attention: (batch, nodes, heads)
        attn_src = (h * self.a_src).sum(dim=-1)
        # Destination attention: (batch, nodes, heads)
        attn_dst = (h * self.a_dst).sum(dim=-1)

        # Combine source and destination attention
        # (batch, nodes, 1, heads) + (batch, 1, nodes, heads)
        attn = attn_src.unsqueeze(2) + attn_dst.unsqueeze(1)
        # (batch, nodes, nodes, heads)
        attn = self.leaky_relu(attn)

        # Mask attention for non-adjacent nodes
        # adjacency_matrix: (batch, nodes, nodes) -> (batch, nodes, nodes, 1)
        mask = adjacency_matrix.unsqueeze(-1)
        attn = attn.masked_fill(mask == 0, float('-inf'))

        # Softmax over neighbors
        attn = F.softmax(attn, dim=2)
        attn = self.dropout(attn)

        # Handle all -inf case (isolated nodes)
        attn = torch.where(
            torch.isnan(attn),
            torch.zeros_like(attn),
            attn
        )

        # Aggregate neighbor features
        # (batch, nodes, nodes, heads) x (batch, nodes, heads, out_features)
        # -> (batch, nodes, heads, out_features)
        h = h.permute(0, 2, 1, 3)  # (batch, heads, nodes, out_features)
        attn = attn.permute(0, 3, 1, 2)  # (batch, heads, nodes, nodes)
        out = torch.matmul(attn, h)  # (batch, heads, nodes, out_features)
        out = out.permute(0, 2, 1, 3)  # (batch, nodes, heads, out_features)

        if self.concat:
            # Concatenate heads
            out = out.reshape(batch_size, num_nodes, -1)
        else:
            # Average heads
            out = out.mean(dim=2)

        if return_attention:
            return out, attn
        return out


class HGAT(nn.Module):
    """Hierarchical Graph Attention Network.

    Two-layer GAT that aggregates neighborhood information to create
    relation embeddings for the [REL] tokens in GraphMERT.

    Layer 1: Aggregates immediate neighbors
    Layer 2: Aggregates 2-hop neighborhood (neighbors of neighbors)
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_relations: int = 100,
    ):
        """Initialize H-GAT.

        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            num_layers: Number of GAT layers
            dropout: Dropout probability
            num_relations: Number of relation types in KG
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_layers = num_layers

        # Relation type embeddings
        self.relation_embeddings = nn.Embedding(num_relations, hidden_size)

        # GAT layers
        self.gat_layers = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                # First layer: input is hidden_size, output per head
                layer = GraphAttentionLayer(
                    in_features=hidden_size,
                    out_features=hidden_size // num_heads,
                    num_heads=num_heads,
                    dropout=dropout,
                    concat=True,
                )
            else:
                # Subsequent layers
                layer = GraphAttentionLayer(
                    in_features=hidden_size,
                    out_features=hidden_size // num_heads,
                    num_heads=num_heads,
                    dropout=dropout,
                    concat=(i < num_layers - 1),  # Don't concat on last layer
                )
            self.gat_layers.append(layer)

        # Output projection
        self.output_proj = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_embeddings: torch.Tensor,
        relation_ids: torch.Tensor,
        adjacency_matrix: torch.Tensor,
        rel_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute relation embeddings using H-GAT.

        Args:
            node_embeddings: Entity embeddings from text (batch, seq_len, hidden)
            relation_ids: Relation type IDs (batch, num_triples)
            adjacency_matrix: KG subgraph adjacency (batch, num_kg_nodes, num_kg_nodes)
            rel_positions: Positions of [REL] tokens (batch, num_triples)

        Returns:
            rel_embeddings: Embeddings for [REL] tokens (batch, num_triples, hidden)
        """
        batch_size = node_embeddings.shape[0]

        # Get initial relation embeddings
        rel_embeds = self.relation_embeddings(relation_ids)

        # Create node features for GAT
        # Combine entity embeddings with relation embeddings
        x = node_embeddings

        # Apply GAT layers
        for i, layer in enumerate(self.gat_layers):
            x = layer(x, adjacency_matrix)
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = self.dropout(x)

        # Extract embeddings at [REL] positions
        # rel_positions: (batch, num_triples)
        batch_indices = torch.arange(batch_size, device=x.device).unsqueeze(1)
        batch_indices = batch_indices.expand_as(rel_positions)

        rel_embeddings = x[batch_indices, rel_positions]

        # Combine with relation type embeddings
        rel_embeddings = rel_embeddings + rel_embeds
        rel_embeddings = self.layer_norm(rel_embeddings)
        rel_embeddings = self.output_proj(rel_embeddings)

        return rel_embeddings

    def get_relation_embedding(self, relation_id: int) -> torch.Tensor:
        """Get embedding for a specific relation type.

        Args:
            relation_id: ID of the relation type

        Returns:
            Embedding vector (hidden_size,)
        """
        return self.relation_embeddings.weight[relation_id]


class HGATEncoder(nn.Module):
    """Full H-GAT encoder that processes the entire KG subgraph.

    This is used during training to encode the seed KG and provide
    relation embeddings for the main transformer.
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_relations: int = 100,
    ):
        """Initialize H-GAT Encoder.

        Args:
            hidden_size: Hidden dimension size
            num_heads: Number of attention heads
            dropout: Dropout probability
            num_relations: Number of relation types
        """
        super().__init__()
        self.hgat = HGAT(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=2,
            dropout=dropout,
            num_relations=num_relations,
        )

        # Entity embedding projection (from BERT to GAT space)
        self.entity_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        entity_embeddings: torch.Tensor,
        relation_ids: torch.Tensor,
        kg_adjacency: torch.Tensor,
        rel_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Encode KG subgraph and return relation embeddings.

        Args:
            entity_embeddings: Entity representations (batch, seq_len, hidden)
            relation_ids: Relation type IDs (batch, num_triples)
            kg_adjacency: KG adjacency matrix (batch, seq_len, seq_len)
            rel_positions: Positions of [REL] tokens (batch, num_triples)

        Returns:
            Relation embeddings for [REL] tokens
        """
        # Project entity embeddings
        entity_embeds = self.entity_proj(entity_embeddings)

        # Get relation embeddings from H-GAT
        rel_embeds = self.hgat(
            entity_embeds,
            relation_ids,
            kg_adjacency,
            rel_positions
        )

        return rel_embeds
