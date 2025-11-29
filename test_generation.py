#!/usr/bin/env python3
"""
Quick test of the generation capability
"""

import torch
from neuromorphicSAM import NeuroConcept

print("🧠 Testing NeuromorphicSAM Generation...\n")

# Initialize model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}\n")

model = NeuroConcept(
    char_dim=256,
    concept_dim=512,
    hidden_dim=1024,
    num_layers=4,
    device=device
)

print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters\n")

# Test inputs
test_prompts = [
    "The future of AI",
    "Neural networks are",
    "Consciousness emerges from"
]

print("=" * 80)
print("Testing Text Generation")
print("=" * 80)

for prompt in test_prompts:
    print(f"\nPrompt: '{prompt}'")
    print("-" * 40)

    try:
        # Generate continuation
        response = model.generate(
            input_text=prompt,
            max_length=min(len(prompt) * 3, 100),
            temperature=0.8
        )

        print(f"Generated: '{response}'")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 80)
print("✅ Generation test complete!")
print("=" * 80)
