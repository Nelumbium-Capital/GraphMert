"""Tokenizer utilities for GraphMERT.

Extends BioMedBERT tokenizer with special tokens for KG encoding.
"""

from transformers import AutoTokenizer
from typing import List, Dict, Optional


class GraphMERTTokenizer:
    """Tokenizer wrapper for GraphMERT with special tokens.

    Special tokens:
    - [REL]: Relation token in KG triples
    - [HEAD]: Head entity marker
    - [TAIL]: Tail entity marker (masked during MNM)
    """

    SPECIAL_TOKENS = {
        "rel_token": "[REL]",
        "head_token": "[HEAD]",
        "tail_token": "[TAIL]",
    }

    def __init__(self, model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"):
        """Initialize tokenizer.

        Args:
            model_name: Pretrained tokenizer to use as base
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Add special tokens
        special_tokens_dict = {
            "additional_special_tokens": list(self.SPECIAL_TOKENS.values())
        }
        self.tokenizer.add_special_tokens(special_tokens_dict)

        # Store special token IDs
        self.rel_token_id = self.tokenizer.convert_tokens_to_ids("[REL]")
        self.head_token_id = self.tokenizer.convert_tokens_to_ids("[HEAD]")
        self.tail_token_id = self.tokenizer.convert_tokens_to_ids("[TAIL]")

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer)

    @property
    def pad_token_id(self) -> int:
        """Get padding token ID."""
        return self.tokenizer.pad_token_id

    @property
    def mask_token_id(self) -> int:
        """Get mask token ID."""
        return self.tokenizer.mask_token_id

    def encode(
        self,
        text: str,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Dict:
        """Encode text to token IDs.

        Args:
            text: Input text
            max_length: Maximum sequence length
            padding: Padding strategy
            truncation: Whether to truncate
            return_tensors: Return type ('pt' for PyTorch)

        Returns:
            Dictionary with input_ids and attention_mask
        """
        return self.tokenizer(
            text,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
        )

    def decode(self, token_ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs to text.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_with_triples(
        self,
        text: str,
        triples: List[tuple],
        max_length: int = 512,
    ) -> Dict:
        """Encode text with injected KG triples.

        Args:
            text: Input text
            triples: List of (head, relation, tail) string tuples
            max_length: Maximum sequence length

        Returns:
            Dictionary with:
                - input_ids: Token IDs
                - attention_mask: Attention mask
                - triple_positions: Positions of triple tokens
        """
        # Encode text
        text_encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length - len(triples) * 3,  # Reserve space for triples
        )

        input_ids = text_encoding["input_ids"]
        triple_positions = []

        # Append triple tokens
        for head, relation, tail in triples:
            if len(input_ids) + 3 > max_length:
                break

            head_pos = len(input_ids)
            rel_pos = len(input_ids) + 1
            tail_pos = len(input_ids) + 2

            input_ids.extend([self.head_token_id, self.rel_token_id, self.tail_token_id])
            triple_positions.append((head_pos, rel_pos, tail_pos))

        # Pad to max_length
        padding_length = max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * padding_length
        input_ids = input_ids + [self.pad_token_id] * padding_length

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "triple_positions": triple_positions,
        }

    def get_special_tokens_mask(
        self,
        token_ids: List[int],
        already_has_special_tokens: bool = True,
    ) -> List[int]:
        """Get mask for special tokens.

        Args:
            token_ids: List of token IDs
            already_has_special_tokens: Whether tokens already have special tokens

        Returns:
            Binary mask (1 for special tokens, 0 otherwise)
        """
        return self.tokenizer.get_special_tokens_mask(
            token_ids, already_has_special_tokens=already_has_special_tokens
        )


def create_tokenizer(model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract") -> GraphMERTTokenizer:
    """Create a GraphMERT tokenizer.

    Args:
        model_name: Base tokenizer model name

    Returns:
        GraphMERTTokenizer instance
    """
    return GraphMERTTokenizer(model_name)
