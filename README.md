# TVPF: Vision Model Fine-tuning based on Two-level Prompts Fusion

This repository contains the implementation of TVPF, a parameter-efficient fine-tuning method for Vision Transformers that combines local and global prompts through dual-branch architecture.

## Model Architecture

The TVPF model implements:
- **DSA (Deformable Spatial Alignment)**: Used in shallow layers (0-7) for flexible spatial alignment
- **RSA (Regular Spatial Alignment)**: Used in deep layers (8-11) for structured alignment
- **IC Module**: Internal correlation module for modeling spatial relationships
- **Global Prompts**: Layer-wise global prompt tokens with inheritance mechanism
- **Dual-branch Architecture**: Separate branches for image features and prompts
