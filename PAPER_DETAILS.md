# GraphMERT Paper Details

## Overview

**GraphMERT: Graphical Multidirectional Encoder Representations from Transformers**

A neurosymbolic framework for extracting reliable domain-specific Knowledge Graphs (KGs) from unstructured text. The paper addresses the challenge that while LLMs can extract KGs, they often produce hallucinations and unreliable outputs.

## Key Contributions

1. **Chain Graph Encoding**: Novel method to unify syntactic (text) and semantic (KG) information into a single graph structure
2. **Dual Training Objectives**: MLM + MNM for learning both language and knowledge graph patterns
3. **H-GAT Integration**: Hierarchical Graph Attention Network for encoding relation semantics
4. **Attention Decay Mask**: Soft attention based on graph topology rather than binary masking

## Architecture Details

### Model Specifications
- **Parameters**: ~80M
- **Hidden Layers**: 12
- **Attention Heads**: 8
- **Hidden Size**: 512
- **Intermediate Size**: 2048
- **Max Sequence Length**: 512
- **Tokenizer**: BioMedBERT (28,895 vocab)

### Chain Graph Encoding

The chain graph unifies two types of information:

1. **Syntactic Space (Text)**
   - Text tokens form a sequential bidirectional chain
   - Token i connects to tokens i-1 and i+1

2. **Semantic Space (Knowledge Graph)**
   - KG triples encoded as: head_entity → [REL] → tail_entity
   - Entities in text linked to their KG counterparts

**Special Tokens:**
- `[REL]`: Relation marker in triples
- `[HEAD]`: Head entity marker
- `[TAIL]`: Tail entity marker (masked during MNM)

### Hierarchical Graph Attention Network (H-GAT)

Two-layer GAT that creates relation embeddings:

- **Layer 1**: Aggregates immediate neighbors
- **Layer 2**: Aggregates 2-hop neighborhood

The H-GAT output initializes the `[REL]` token embeddings, allowing the model to understand relation semantics from the KG structure.

### Attention Decay Mask

Instead of binary attention masks, uses exponential decay based on shortest path distance:

```
mask[i,j] = exp(-α * distance[i,j])
```

Where:
- `α = 0.1` (decay factor)
- `distance[i,j]` = shortest path between nodes i and j in chain graph

This allows tokens to attend more strongly to nearby nodes while maintaining some attention to distant nodes.

## Training Objectives

### 1. Masked Language Modeling (MLM)

- **Masking Rate**: 15% of text tokens
- **Span Masking**: Geometric distribution with p=0.2
- **Objective**: Predict original tokens from context

### 2. Masked Node Modeling (MNM)

- **Target**: `[TAIL]` tokens in injected KG triples
- **Objective**: Predict the original UMLS concept
- **Loss**: Binary cross-entropy with negative sampling

The combined loss:
```
L = L_MLM + λ * L_MNM
```

## Seed KG Injection Algorithm

For each text sample:

1. **Entity Linking**: Link entities in text to UMLS concepts using:
   - String matching (exact + fuzzy with Levenshtein distance)
   - Semantic matching (SapBERT embeddings + cosine similarity)
   - Combined score with weighted sum

2. **Triple Selection**: For linked entities, retrieve relevant triples from UMLS that:
   - Connect entities mentioned in the text
   - Provide useful context for prediction

3. **Injection**: Append triples to text sequence as special tokens

## Triple Extraction Pipeline

At inference time, GraphMERT extracts KG triples through:

### Step 1: Entity Discovery
- Use helper LLM (GPT-4/Claude) to identify entities in text
- Link entities to UMLS concepts

### Step 2: Relation Matching
- For each entity pair, query candidate relations from seed KG
- Use helper LLM to select appropriate relation

### Step 3: Tail Prediction
- Construct input: text + (head, relation, [MASK])
- Run GraphMERT to predict masked tokens
- Use helper LLM to combine predicted tokens into coherent tail entity

### Step 4: Post-processing
- Link predicted tails to UMLS concepts
- Filter low-confidence predictions
- Deduplicate extracted triples

## Dataset

### Training Data
- **Source**: PubMed abstracts
- **Domain**: Diabetes (as case study)
- **Query**: MeSH term "Diabetes Mellitus"
- **Size**: ~125M tokens
- **Split**: Train/Val/Test

### Seed Knowledge Graph
- **Source**: UMLS Metathesaurus
- **Semantic Types**:
  - T047 (Disease or Syndrome)
  - T121 (Pharmacologic Substance)
  - T033 (Finding)
  - And others relevant to biomedical domain

## Evaluation Metrics

### Triple-Level Metrics

#### FActScore*
- LLM-judged factuality
- Question: "Is this triple supported by the source text?"
- Binary judgment with explanation

#### ValidityScore
- LLM-judged medical validity
- Question: "Is this triple medically accurate?"
- Uses medical knowledge beyond source text

### Graph-Level Evaluation

#### GraphRAG Benchmark
1. Generate questions from extracted KG
2. Use RAG pipeline to answer questions
3. Measure answer accuracy
4. Compare against baseline KGs

## Baselines

1. **LLM-only**: Direct triple extraction using GPT-4/Claude
2. **Dependency Parsing**: Rule-based extraction from parse trees
3. **Fine-tuned LLM**: Domain-adapted language models
4. **GraphMERT variants**: Ablations without H-GAT, without MNM, etc.

## Results Summary

GraphMERT achieves:
- Higher FActScore* than LLM-only extraction
- Better ValidityScore through UMLS grounding
- Improved GraphRAG performance
- More consistent and reliable outputs

### Key Findings

1. **Seed KG injection** significantly improves factuality
2. **MNM objective** helps learn entity relationships
3. **Attention decay** better than binary masking
4. **H-GAT** provides useful relation semantics

## Ablation Studies

| Configuration | FActScore* | ValidityScore |
|--------------|------------|---------------|
| Full GraphMERT | Best | Best |
| w/o Seed KG | ↓ | ↓ |
| w/o MNM | ↓ | - |
| w/o H-GAT | ↓ | ↓ |
| Binary Attention | ↓ | - |

## Limitations

1. **Domain Specificity**: Trained on diabetes, may need retraining for other domains
2. **UMLS Dependency**: Requires access to UMLS (license required)
3. **Helper LLM**: Triple extraction pipeline relies on external LLM
4. **Compute**: Training requires GPU resources

## Future Directions

1. **Multi-domain**: Extend to other medical domains
2. **Multilingual**: Support non-English medical literature
3. **End-to-end**: Remove helper LLM dependency
4. **Larger Scale**: Increase model size and training data

## Implementation Notes

### Dependencies
- PyTorch
- Transformers (Hugging Face)
- NetworkX (graph operations)
- FAISS (similarity search)
- SapBERT (entity embeddings)

### Compute Requirements
- **Training**: 1-2 GPUs with 24GB+ VRAM
- **Inference**: Single GPU sufficient
- **Storage**: ~50GB for UMLS + embeddings

## Citation

```bibtex
@article{graphmert2024,
  title={GraphMERT: Graphical Multidirectional Encoder Representations from Transformers},
  author={Princeton University},
  year={2024}
}
```

## References

Key related works:
- BERT (Devlin et al., 2019)
- Graph Attention Networks (Veličković et al., 2018)
- SapBERT (Liu et al., 2021)
- BioMedBERT (Gu et al., 2021)
- UMLS Metathesaurus (NLM)
