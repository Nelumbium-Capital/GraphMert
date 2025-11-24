"""Chain Graph Encoder for GraphMERT.

This module implements the chain graph encoding that unifies syntactic (text)
and semantic (knowledge graph) spaces into a single graph structure.
"""

import torch
import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Optional
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix


class ChainGraph:
    """Chain Graph structure that combines text tokens and KG triples.

    The chain graph encodes:
    - Text tokens as a sequential chain (bidirectional connections)
    - KG triples as: head_entity -> [REL] -> tail_entity

    This creates a unified graph where attention can flow between
    both syntactic and semantic information.
    """

    def __init__(self, max_seq_length: int = 512):
        """Initialize ChainGraph.

        Args:
            max_seq_length: Maximum sequence length for the model.
        """
        self.max_seq_length = max_seq_length

    def build_graph(
        self,
        text_token_ids: torch.Tensor,
        triples: List[Tuple[int, int, int]],
        entity_positions: Dict[int, List[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build chain graph from text tokens and KG triples.

        Args:
            text_token_ids: Token IDs for the text (batch_size, seq_length)
            triples: List of (head_idx, rel_idx, tail_idx) tuples where indices
                    refer to positions in the sequence
            entity_positions: Mapping from entity ID to token positions in text

        Returns:
            adjacency_matrix: Binary adjacency matrix (seq_length, seq_length)
            distance_matrix: Shortest path distances (seq_length, seq_length)
        """
        batch_size, seq_length = text_token_ids.shape

        # Initialize adjacency matrices for batch
        adj_matrices = []
        dist_matrices = []

        for b in range(batch_size):
            adj = self._build_single_graph(seq_length, triples, entity_positions)
            dist = self._compute_distances(adj)
            adj_matrices.append(adj)
            dist_matrices.append(dist)

        adjacency_matrix = torch.stack(adj_matrices)
        distance_matrix = torch.stack(dist_matrices)

        return adjacency_matrix, distance_matrix

    def _build_single_graph(
        self,
        seq_length: int,
        triples: List[Tuple[int, int, int]],
        entity_positions: Dict[int, List[int]],
    ) -> torch.Tensor:
        """Build adjacency matrix for a single example.

        Args:
            seq_length: Length of the sequence
            triples: List of (head_pos, rel_pos, tail_pos) position tuples
            entity_positions: Mapping from entity ID to positions

        Returns:
            adjacency_matrix: Binary adjacency matrix (seq_length, seq_length)
        """
        adj = torch.zeros(seq_length, seq_length, dtype=torch.float32)

        # 1. Create sequential chain for text tokens (bidirectional)
        for i in range(seq_length - 1):
            adj[i, i + 1] = 1.0
            adj[i + 1, i] = 1.0

        # 2. Add KG triple connections
        # Each triple: head -> [REL] -> tail
        for head_pos, rel_pos, tail_pos in triples:
            if head_pos < seq_length and rel_pos < seq_length and tail_pos < seq_length:
                # head -> rel
                adj[head_pos, rel_pos] = 1.0
                adj[rel_pos, head_pos] = 1.0
                # rel -> tail
                adj[rel_pos, tail_pos] = 1.0
                adj[tail_pos, rel_pos] = 1.0

        # 3. Connect entity mentions to their KG nodes
        for entity_id, positions in entity_positions.items():
            # Connect all mentions of the same entity
            for i, pos_i in enumerate(positions):
                for pos_j in positions[i + 1:]:
                    if pos_i < seq_length and pos_j < seq_length:
                        adj[pos_i, pos_j] = 1.0
                        adj[pos_j, pos_i] = 1.0

        return adj

    def _compute_distances(self, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """Compute shortest path distances between all node pairs.

        Args:
            adjacency_matrix: Binary adjacency matrix (seq_length, seq_length)

        Returns:
            distance_matrix: Shortest path distances (seq_length, seq_length)
        """
        # Convert to scipy sparse matrix for efficient shortest path computation
        adj_np = adjacency_matrix.numpy()
        sparse_adj = csr_matrix(adj_np)

        # Compute shortest paths using Dijkstra's algorithm
        distances = shortest_path(
            sparse_adj,
            method='D',  # Dijkstra
            directed=False,
            return_predecessors=False,
            unweighted=True
        )

        # Convert inf to a large number for disconnected nodes
        distances = np.where(np.isinf(distances), self.max_seq_length, distances)

        return torch.from_numpy(distances).float()

    def create_chain_graph_input(
        self,
        text_tokens: List[int],
        kg_triples: List[Tuple[str, str, str]],
        entity_to_positions: Dict[str, List[int]],
        rel_token_id: int,
        head_token_id: int,
        tail_token_id: int,
    ) -> Tuple[List[int], List[Tuple[int, int, int]], Dict[int, List[int]]]:
        """Create input sequence by injecting KG triples into text.

        This implements the seed KG injection algorithm from the paper.

        Args:
            text_tokens: Original text token IDs
            kg_triples: List of (head_entity, relation, tail_entity) strings
            entity_to_positions: Mapping from entity string to token positions
            rel_token_id: Token ID for [REL]
            head_token_id: Token ID for [HEAD]
            tail_token_id: Token ID for [TAIL]

        Returns:
            combined_tokens: Token IDs with injected triples
            triple_positions: List of (head_pos, rel_pos, tail_pos)
            entity_positions: Updated entity position mapping
        """
        combined_tokens = list(text_tokens)
        triple_positions = []
        entity_positions = {}
        entity_id_counter = 0

        current_pos = len(text_tokens)

        for head, relation, tail in kg_triples:
            if current_pos + 3 > self.max_seq_length:
                break  # Stop if we exceed max length

            # Get positions of head entity in text
            head_text_positions = entity_to_positions.get(head, [])

            # Add triple tokens: [HEAD] [REL] [TAIL]
            head_pos = current_pos
            rel_pos = current_pos + 1
            tail_pos = current_pos + 2

            combined_tokens.extend([head_token_id, rel_token_id, tail_token_id])
            triple_positions.append((head_pos, rel_pos, tail_pos))

            # Track entity positions
            if head not in entity_positions:
                entity_positions[entity_id_counter] = head_text_positions + [head_pos]
                entity_id_counter += 1

            current_pos += 3

        return combined_tokens, triple_positions, entity_positions


def collate_chain_graphs(
    batch: List[Dict],
    chain_graph: ChainGraph,
) -> Dict[str, torch.Tensor]:
    """Collate function for batching chain graph inputs.

    Args:
        batch: List of dictionaries containing:
            - input_ids: Token IDs
            - triples: KG triple positions
            - entity_positions: Entity position mappings
        chain_graph: ChainGraph instance

    Returns:
        Batched tensors including adjacency and distance matrices
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])

    # Build graphs for the batch
    all_triples = [item['triples'] for item in batch]
    all_entity_positions = [item['entity_positions'] for item in batch]

    # For simplicity, process each item individually
    adj_matrices = []
    dist_matrices = []

    for i in range(len(batch)):
        adj, dist = chain_graph.build_graph(
            input_ids[i:i+1],
            all_triples[i],
            all_entity_positions[i]
        )
        adj_matrices.append(adj.squeeze(0))
        dist_matrices.append(dist.squeeze(0))

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'adjacency_matrix': torch.stack(adj_matrices),
        'distance_matrix': torch.stack(dist_matrices),
    }
