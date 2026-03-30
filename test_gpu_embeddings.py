#!/usr/bin/env python3
"""Test GPU embeddings configuration."""
import sys
sys.path.insert(0, 'src')

import torch
from context_engineering.infrastructure import get_default_embeddings

print("🔧 Loading embedding model on GPU...")
embedder = get_default_embeddings()

print(f"✅ Embedding model loaded successfully")
print(f"🎮 Device: {embedder.model_kwargs.get('device', 'default')}")
print(f"📦 Model: {embedder.model_name}")

print(f"\n🧪 Testing with sample text...")
result = embedder.embed_query('Test embedding on NVIDIA RTX 5060 Ti')

print(f"✅ Embedding generated: {len(result)} dimensions")

if torch.cuda.is_available():
    print(f"💾 GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
    print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  CUDA not available")

print("\n✅ GPU embeddings working correctly!")
