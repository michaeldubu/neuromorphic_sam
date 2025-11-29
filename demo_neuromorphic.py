#!/usr/bin/env python3
"""
Non-interactive demo of NeuromorphicSAM capabilities
Showcases spiking neural dynamics, concept formation, and pattern recognition
"""

import sys
import os

# Add the directory to path if needed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the neuromorphic SAM (suppress the interactive parts)
import torch
import numpy as np
from neuromorphicSAM import NeuroConcept

def print_section(title):
    """Print a formatted section header"""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")

def demonstrate_concept_learning(model):
    """Demonstrate how the model learns and merges concepts"""
    print_section("🧠 Concept Learning & Pattern Recognition")

    # Test phrases that should form interesting concepts
    test_inputs = [
        "neural networks",
        "neural pathways",
        "networks are powerful",
        "deep learning",
        "learning systems",
        "quantum computing",
        "computing power"
    ]

    print("Processing input sequences to form concepts...\n")

    for text in test_inputs:
        print(f"Input: '{text}'")

        # Process through the model to get concept IDs
        concept_ids, segments = model.process_text(text, return_segments=True)

        # Convert to list if tensor
        if torch.is_tensor(concept_ids):
            concept_ids = concept_ids.tolist()

        print(f"  → Generated {len(concept_ids)} concepts")
        print(f"  → Segmented into {len(segments)} parts")

        # Show first few concept sources
        shown = 0
        for cid in concept_ids[:5]:  # Show first 5
            # Handle both single IDs and lists of IDs
            if isinstance(cid, list):
                # It's a list of character concepts
                chars = []
                for c_id in cid:
                    c_str = model.concept_memory.vocabulary.id_to_concept.get(c_id)
                    if c_str:
                        chars.append(c_str)
                if chars:
                    print(f"     • Concept (multi): '{''.join(chars)}'")
                    shown += 1
            else:
                concept_str = model.concept_memory.vocabulary.id_to_concept.get(cid)
                if concept_str:
                    print(f"     • Concept {cid}: '{concept_str}'")
                    shown += 1

        print()

    # Show statistics
    status = model.get_status()
    concept_stats = status['concept_stats']

    print(f"Total concepts formed: {concept_stats['merged_concepts'] + concept_stats['char_concepts']}")
    print(f"  - Character concepts: {concept_stats['char_concepts']}")
    print(f"  - Merged concepts: {concept_stats['merged_concepts']}")
    print(f"  - Semantic concepts: {concept_stats['semantic_concepts']}")

def demonstrate_spiking_dynamics(model):
    """Demonstrate the spiking neural behavior"""
    print_section("⚡ Spiking Neural Dynamics")

    test_text = "consciousness emerges from neural activity"

    print(f"Analyzing spike patterns for: '{test_text}'\n")

    # Process through the model
    concept_ids = model.process_text(test_text)

    if torch.is_tensor(concept_ids):
        concept_ids = concept_ids.tolist()

    # Flatten any nested lists
    flat_concept_ids = []
    for cid in concept_ids:
        if isinstance(cid, list):
            flat_concept_ids.extend(cid)
        else:
            flat_concept_ids.append(cid)

    print(f"Neural processing complete:")
    print(f"  • Concepts activated: {len(flat_concept_ids)}")

    # Get membrane potential stats from concept memory
    membrane_potentials = model.concept_memory.membrane_potentials
    active_potentials = membrane_potentials[flat_concept_ids]

    print(f"  • Mean membrane potential: {active_potentials.mean():.4f}")
    print(f"  • Peak membrane potential: {active_potentials.max():.4f}")
    print(f"  • Active concepts above threshold: {(active_potentials > model.concept_memory.threshold).sum().item()}")

    # Show which concepts had the strongest activation
    print(f"\nStrongest activations:")
    top_indices = torch.argsort(active_potentials, descending=True)[:5]
    for idx in top_indices:
        cid = flat_concept_ids[idx]
        concept_str = model.concept_memory.vocabulary.id_to_concept.get(cid)
        if concept_str:
            metadata = model.concept_memory.vocabulary.concept_metadata.get(cid, {})
            freq = metadata.get('frequency', 0)
            potential = active_potentials[idx].item()
            print(f"  • '{concept_str}' - Potential: {potential:.4f}, Freq: {freq}")

def demonstrate_pattern_recognition(model):
    """Demonstrate pattern recognition and concept relationships"""
    print_section("🔍 Pattern Recognition & Concept Relationships")

    # Train on related phrases
    training_phrases = [
        "artificial intelligence",
        "machine learning",
        "deep neural networks",
        "cognitive computing",
        "neural architectures"
    ]

    print("Training on related AI/ML phrases...\n")

    for phrase in training_phrases:
        concept_ids = model.process_text(phrase)
        print(f"  ✓ Processed: '{phrase}'")

    # Now test recognition
    print("\nTesting pattern recognition on new inputs:\n")

    test_phrases = [
        "artificial neural systems",  # Combines concepts from training
        "deep cognitive networks",    # Another combination
        "learning architectures"      # Another combination
    ]

    for phrase in test_phrases:
        concept_ids = model.process_text(phrase)

        if torch.is_tensor(concept_ids):
            concept_ids = concept_ids.tolist()

        print(f"Input: '{phrase}'")
        print(f"  → Activated {len(concept_ids)} concepts")

        # Show some recognized concepts
        shown = 0
        for cid in concept_ids[:3]:
            if isinstance(cid, list):
                # It's a list of character concepts
                chars = []
                for c_id in cid:
                    c_str = model.concept_memory.vocabulary.id_to_concept.get(c_id)
                    if c_str:
                        chars.append(c_str)
                if chars and shown < 3:
                    print(f"     • '{''.join(chars)}'")
                    shown += 1
            else:
                concept_str = model.concept_memory.vocabulary.id_to_concept.get(cid)
                if concept_str and shown < 3:
                    print(f"     • '{concept_str}'")
                    shown += 1
        print()

def demonstrate_multimodal(model):
    """Demonstrate multimodal concept handling"""
    print_section("🌈 Multimodal Concept Processing")

    # Switch modalities and process different types of input
    modalities = ["text", "image", "audio"]

    for modality in modalities:
        model.current_modality = modality
        model.segmenter.set_modality(modality)

        if modality == "text":
            test_input = "multimodal understanding"
        elif modality == "image":
            test_input = "visual pattern recognition"
        else:  # audio
            test_input = "acoustic wave processing"

        concept_ids = model.process_text(test_input)

        if torch.is_tensor(concept_ids):
            concept_ids = concept_ids.tolist()

        print(f"Modality: {modality.upper()}")
        print(f"  Input: '{test_input}'")
        print(f"  Concepts formed: {len(concept_ids)}")
        print(f"  Modality-specific concepts: {len(model.concept_memory.modality_concepts[modality])}")
        print()

def demonstrate_system_stats(model):
    """Show comprehensive system statistics"""
    print_section("📊 System Statistics & Architecture")

    status = model.get_status()

    print(f"Model Architecture:")
    print(f"  • Hidden dimension: {status['model_size']['hidden_dim']}")
    print(f"  • Number of layers: {status['model_size']['num_layers']}")
    print(f"  • Total parameters: {status['model_size']['parameter_count']:,}")
    print(f"  • Device: {model.device}")

    print(f"\nConcept Statistics:")
    stats = status['concept_stats']
    print(f"  • Total concepts: {status['model_size']['total_concepts']:,}")
    print(f"  • Character concepts: {stats['char_concepts']:,}")
    print(f"  • Merged concepts: {stats['merged_concepts']:,}")
    print(f"  • Semantic concepts: {stats['semantic_concepts']:,}")

    print(f"\nTop Concepts by Frequency:")
    for i, (cid, source, freq) in enumerate(stats['top_concepts'][:10], 1):
        print(f"  {i:2d}. '{source}' (freq: {freq})")

    print(f"\nCurrent Modality: {status['current_modality'].upper()}")

def main():
    print_section("🚀 NeuromorphicSAM Demonstration")
    print("Initializing neuromorphic system with spiking neural dynamics...")
    print("This may take a moment...")

    # Initialize the model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    model = NeuroConcept(
        char_dim=256,
        concept_dim=512,
        hidden_dim=1024,
        num_layers=4,
        device=device
    )

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model initialized with {param_count:,} parameters")

    # Run demonstrations
    try:
        demonstrate_concept_learning(model)
        demonstrate_spiking_dynamics(model)
        demonstrate_pattern_recognition(model)
        demonstrate_multimodal(model)
        demonstrate_system_stats(model)

        print_section("✅ Demonstration Complete")
        print("NeuromorphicSAM successfully demonstrated:")
        print("  ✓ Concept formation and merging")
        print("  ✓ Spiking neural dynamics")
        print("  ✓ Pattern recognition")
        print("  ✓ Multimodal processing")
        print("\nThe system is ready for interactive use or integration.")

        # Optionally save the trained model
        print("\nWould you like to save this model? (It has learned from the demo)")
        print("  - Model will be saved to: ./models/neuroconcept_demo.pt")

        # For non-interactive, just save it
        save_path = model.save_model("./models/neuroconcept_demo.pt")
        print(f"\n✓ Model and vocabulary saved to: {save_path}")

    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
