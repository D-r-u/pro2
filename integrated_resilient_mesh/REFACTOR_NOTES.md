# Naming Refactor Summary

## Changes Made

To avoid confusion about the neural network architecture used, all legacy "GCN"  references have been updated to reflect that the system uses **GraphSAGE** (not vanilla GCN).

### Files Renamed

| Old Name | New Name | Location |
|----------|----------|----------|
| `GCN_env.py` | `graph_env.py` | `RP15/environment/` |

### Classes Renamed

| Old Name | New Name | File |
|----------|----------|------|
| `GCN_Agent` | `GraphSAGEAgent` | `RP15/models/GraphSAGE.py` |

### Files Updated

The following files had their imports and references updated:
- `RP15/train.py` 
- `integrated_resilient_mesh/environment/resilient_env.py`
- `integrated_resilient_mesh/train_integrated.py`

### Why This Matters

**GraphSAGE ≠ GCN**
- **GraphSAGE**: Inductive graph learning, can generalize to new nodes, sample-based aggregation
- **GCN**: Transductive, requires full graph during training

Your research uses **GraphSAGE exclusively**, enhanced with 7-dimensional anomaly-aware features. The old naming was a legacy artifact from the RP15 comparison study that tested both architectures.

## Verification

All imports verified working:
```bash
python -c "from RP15.environment.graph_env import Env; from RP15.models.GraphSAGE import GraphSAGEAgent; print('✓ OK')"
```
