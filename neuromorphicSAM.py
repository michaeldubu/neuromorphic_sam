# Spiking Neural Architecture with Concept Memory
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import time
import logging
import json
import os
import threading
import uuid
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple, Any, Union

# Configure logging
logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("NeuroConcept")

class NeuralConceptMemory(nn.Module):
    """Neural concept memory system using spiking dynamics for pattern recognition and conceptual merging."""

    def __init__(self, char_dim=256, concept_dim=512, initial_size=10000,
                tau_mem=20.0, tau_syn=10.0, threshold=1.0, device="cuda"):
        super().__init__()
        self.char_dim = char_dim
        self.concept_dim = concept_dim
        self.device = device

        # Spiking parameters
        self.tau_mem = tau_mem
        self.tau_syn = tau_syn
        self.threshold = threshold

        # Vocabulary-based management
        self.vocabulary = ConceptVocabulary(initial_size=initial_size)

        # Concept/char embeddings
        self.concept_embeddings = nn.Embedding(initial_size, concept_dim)
        self.char_embeddings = nn.Embedding(char_dim, concept_dim)

        # State tracking
        self.register_buffer("membrane_potentials", torch.zeros(initial_size))
        self.register_buffer("synaptic_currents", torch.zeros(initial_size))
        self.register_buffer("refractory_counters", torch.zeros(initial_size, dtype=torch.int))
        self.register_buffer("concept_frequencies", torch.zeros(initial_size, dtype=torch.int))
        self.register_buffer("concept_timestamps", torch.zeros(initial_size, dtype=torch.float))
        self.register_buffer("concept_resonance", torch.zeros(initial_size))
        self.register_buffer("meaning_vectors", torch.zeros(initial_size, concept_dim))
        self.register_buffer("connection_strengths", torch.ones(initial_size, initial_size))
        self.connection_pruning_threshold = 0.1

        # For pattern & relationship tracking
        self.related_concepts = defaultdict(list)
        self.activation_patterns = {}  # concept_id -> spike pattern

        # Modality tracking
        self.modality_concepts = {
            "text": set(),
            "image": set(),
            "audio": set(),
            "multimodal": set()
        }

        # Init ASCII
        self._initialize_basic_concepts()

    def _initialize_basic_concepts(self):
        """Add basic ASCII characters as initial concepts (and spike patterns)"""
        self.vocabulary.initialize_ascii()
        for concept_id in range(self.vocabulary.next_id):
            self.activation_patterns[concept_id] = self._generate_spike_pattern(concept_id)

    def _ensure_capacity(self, min_size):
        """Ensure embedding table and buffers can accommodate at least min_size concepts"""
        current_size = self.concept_embeddings.num_embeddings

        if min_size <= current_size:
            return  # Already have enough capacity

        # Grow by at least 50% or to min_size, whichever is larger
        new_size = max(min_size, int(current_size * 1.5))

        logger.info(f"Growing concept memory from {current_size} to {new_size} concepts")

        # Grow embedding table
        old_embeddings = self.concept_embeddings.weight.data
        self.concept_embeddings = nn.Embedding(new_size, self.concept_dim).to(self.device)
        with torch.no_grad():
            self.concept_embeddings.weight[:current_size] = old_embeddings

        # Grow all buffers
        def grow_buffer(buffer_name, new_shape, dtype=None):
            old_buffer = getattr(self, buffer_name)
            if dtype is None:
                dtype = old_buffer.dtype
            new_buffer = torch.zeros(new_shape, dtype=dtype, device=self.device)

            if len(old_buffer.shape) == 1:
                new_buffer[:current_size] = old_buffer
            elif len(old_buffer.shape) == 2:
                new_buffer[:current_size, :old_buffer.shape[1]] = old_buffer

            self.register_buffer(buffer_name, new_buffer)

        # Grow each buffer
        grow_buffer("membrane_potentials", (new_size,))
        grow_buffer("synaptic_currents", (new_size,))
        grow_buffer("refractory_counters", (new_size,), dtype=torch.int)
        grow_buffer("concept_frequencies", (new_size,), dtype=torch.int)
        grow_buffer("concept_timestamps", (new_size,))
        grow_buffer("concept_resonance", (new_size,))
        grow_buffer("meaning_vectors", (new_size, self.concept_dim))

        # Connection strengths is huge (N×N), grow more conservatively
        # Just expand to accommodate new concepts
        old_connections = self.connection_strengths
        new_connections = torch.ones((new_size, new_size), device=self.device)
        new_connections[:current_size, :current_size] = old_connections
        self.register_buffer("connection_strengths", new_connections)

        logger.info(f"Concept memory grown successfully to {new_size}")

    def add_character_concept(self, char_sequence, modality="text"):
        """Add a character sequence as a concept with spiking pattern (and embedding)"""
        # Check if already exists
        concept_id = self.vocabulary.get_id(char_sequence)
        if concept_id is not None:
            return concept_id

        # Add to vocabulary
        concept_id = self.vocabulary.add_concept(
            char_sequence, concept_type="char", modality=modality
        )

        # Ensure we have capacity for this new concept
        self._ensure_capacity(concept_id + 1)

        # Embedding init
        if len(char_sequence) == 1:
            char_id = min(ord(char_sequence), self.char_dim-1)
            with torch.no_grad():
                self.concept_embeddings.weight[concept_id] = self.char_embeddings.weight[char_id]
        else:
            chars = [min(ord(c), self.char_dim-1) for c in char_sequence]
            char_embeds = self.char_embeddings.weight[chars]
            with torch.no_grad():
                self.concept_embeddings.weight[concept_id] = char_embeds.mean(dim=0)

        # Generate spike pattern
        self.activation_patterns[concept_id] = self._generate_spike_pattern(concept_id)
        self.modality_concepts[modality].add(concept_id)
        return concept_id

    def add_semantic_concept(self, meaning_vector, related_sources=None, modality="text"):
        """Add a semantic concept not directly mapped to chars (free meaning)"""
        concept_str = f"semantic_{self.vocabulary.next_id}"
        metadata = {"type": "semantic", "related_sources": related_sources or []}
        concept_id = self.vocabulary.add_concept(
            concept_str, concept_type="semantic", metadata=metadata, modality=modality
        )

        # Ensure we have capacity for this new concept
        self._ensure_capacity(concept_id + 1)

        with torch.no_grad():
            self.concept_embeddings.weight[concept_id] = meaning_vector
            self.meaning_vectors[concept_id] = F.normalize(meaning_vector, dim=0)
        self.activation_patterns[concept_id] = self._generate_spike_pattern(concept_id)
        return concept_id

    def create_merged_concept(self, concept_id1, concept_id2, modality=None):
        """Create new concept by merging two existing ones (meaning vector & pattern)"""
        source1 = self.vocabulary.get_concept(concept_id1)
        source2 = self.vocabulary.get_concept(concept_id2)
        merged_source = f"{source1}+{source2}" if source1 and source2 else None
        meaning1 = self.meaning_vectors[concept_id1]
        meaning2 = self.meaning_vectors[concept_id2]
        merged_meaning = (meaning1 + meaning2) / 2

        # Modality logic
        if modality is None:
            meta1 = self.vocabulary.get_metadata(concept_id1)
            meta2 = self.vocabulary.get_metadata(concept_id2)
            modality1 = meta1.get("modality", "text") if meta1 else "text"
            modality2 = meta2.get("modality", "text") if meta2 else "text"
            modality = "multimodal" if modality1 != modality2 else modality1

        metadata = {
            "type": "merged",
            "parent_concepts": [concept_id1, concept_id2],
            "modality": modality
        }
        concept_id = self.vocabulary.add_concept(
            merged_source or f"merged_{self.vocabulary.next_id}",
            concept_type="merged", metadata=metadata, modality=modality
        )

        # Ensure we have capacity for this new concept
        self._ensure_capacity(concept_id + 1)

        with torch.no_grad():
            self.concept_embeddings.weight[concept_id] = merged_meaning
            self.meaning_vectors[concept_id] = F.normalize(merged_meaning, dim=0)

        # Connections & patterns
        self.connection_strengths[concept_id1, concept_id] = 0.8
        self.connection_strengths[concept_id2, concept_id] = 0.8
        self.connection_strengths[concept_id, concept_id1] = 0.5
        self.connection_strengths[concept_id, concept_id2] = 0.5

        p1 = self.activation_patterns.get(concept_id1, self._generate_spike_pattern(concept_id1))
        p2 = self.activation_patterns.get(concept_id2, self._generate_spike_pattern(concept_id2))
        merged_pattern = (p1 + p2) > 0.5
        self.activation_patterns[concept_id] = merged_pattern

        self.related_concepts[concept_id1].append(concept_id)
        self.related_concepts[concept_id2].append(concept_id)
        return concept_id

    def _generate_spike_pattern(self, concept_id):
        """Generate a semi-deterministic spike pattern from embedding"""
        with torch.no_grad():
            embedding = self.concept_embeddings.weight[concept_id]
            values, indices = torch.topk(embedding, k=min(20, len(embedding)))
            scaled_values = (values - values.min()) / (values.max() - values.min() + 1e-8)
            spike_times = (scaled_values * 100).long()
            pattern = torch.zeros(100, device=self.device)
            for idx, t in zip(indices, spike_times):
                t = min(t.item(), 99)
                pattern[t] = 1.0
        return pattern

    def update_concept_usage(self, concept_id):
        """Update usage stats for a concept, sync with vocab"""
        if concept_id < len(self.concept_frequencies):
            self.concept_frequencies[concept_id] += 1
            self.concept_timestamps[concept_id] = time.time()
            self.vocabulary.update_frequency(concept_id)

    def get_concept_by_source(self, source):
        """Get concept ID for a string/sequence"""
        return self.vocabulary.get_id(source)

    def get_concept_stats(self):
        """Get stats from the vocabulary object"""
        return self.vocabulary.get_stats()

    def save_vocabulary(self, path):
        self.vocabulary.save(path)

    def load_vocabulary(self, path):
        self.vocabulary = ConceptVocabulary.load(path)
        next_id = self.vocabulary.next_id
        # Regenerate activation patterns
        for concept_id in range(next_id):
            if concept_id not in self.activation_patterns:
                self.activation_patterns[concept_id] = self._generate_spike_pattern(concept_id)
        return next_id

    def process_spike_pattern(self, pattern, duration=100):
        """Process a spike pattern to activate concepts"""
        self.membrane_potentials.fill_(0)
        self.synaptic_currents.fill_(0)
        self.refractory_counters.fill_(0)
        spike_history = []
        for t in range(min(duration, len(pattern))):
            input_spikes = pattern[t]
            self.membrane_potentials *= torch.exp(torch.tensor(-1.0 / self.tau_mem, device=self.membrane_potentials.device))
            self.synaptic_currents *= torch.exp(torch.tensor(-1.0 / self.tau_syn, device=self.synaptic_currents.device))
            if isinstance(input_spikes, torch.Tensor):
                active_neurons = torch.where(input_spikes > 0)[0]
                self.synaptic_currents[active_neurons] += 1.0
            active_mask = self.refractory_counters <= 0
            self.membrane_potentials[active_mask] += self.synaptic_currents[active_mask]
            self.refractory_counters[self.refractory_counters > 0] -= 1
            spiking_mask = self.membrane_potentials >= self.threshold
            spiking_neurons = torch.where(spiking_mask)[0]
            self.membrane_potentials[spiking_mask] = 0
            self.refractory_counters[spiking_mask] = 5
            spike_history.append(spiking_neurons.tolist())
            if len(spiking_neurons) > 0:
                for neuron_id in spiking_neurons:
                    connections = self.connection_strengths[neuron_id, :self.vocabulary.next_id]
                    self.synaptic_currents[:self.vocabulary.next_id] += connections * 0.5
        return spike_history

    def get_concept_from_spikes(self, spike_history, threshold=0.5):
        if not spike_history:
            return None, 0.0
        observed_spikes = torch.zeros(self.vocabulary.next_id, 100, device=self.device)
        for t, neurons in enumerate(spike_history[:100]):
            observed_spikes[neurons, t] = 1.0
        best_match, best_similarity = None, 0.0
        for concept_id, pattern in self.activation_patterns.items():
            if concept_id >= self.vocabulary.next_id:
                continue
            intersection = (observed_spikes[concept_id] * pattern).sum()
            union = ((observed_spikes[concept_id] + pattern) > 0).sum()
            if union > 0:
                similarity = intersection / union
                if similarity > best_similarity and similarity >= threshold:
                    best_similarity = similarity
                    best_match = concept_id
        return best_match, best_similarity

    def forward(self, concept_ids):
        if isinstance(concept_ids, list):
            flat_ids = []
            for item in concept_ids:
                if isinstance(item, list):
                    flat_ids.extend(item)
                else:
                    flat_ids.append(item)
            concept_ids = torch.tensor(flat_ids, device=self.device)
        return self.concept_embeddings(concept_ids)

class ConceptVocabulary:
    """Manages the concept vocabulary with SAM-compatible persistence"""

    def __init__(self, initial_size=10000):
        self.concept_to_id = {}  # concept string -> concept id
        self.id_to_concept = {}  # concept id -> concept string
        self.concept_metadata = {}  # concept id -> metadata dict
        self.next_id = 0
        self.special_tokens = {}

        # Track by modality
        self.modality_concepts = defaultdict(set)

    def add_concept(self, concept_str, concept_type="char", metadata=None, modality="text"):
        """Add a concept to the vocabulary"""
        if concept_str in self.concept_to_id:
            return self.concept_to_id[concept_str]

        concept_id = self.next_id
        self.concept_to_id[concept_str] = concept_id
        self.id_to_concept[concept_id] = concept_str

        # Create metadata
        concept_metadata = {
            "type": concept_type,
            "source": concept_str,
            "frequency": 0
        }

        # Add custom metadata if provided
        if metadata:
            concept_metadata.update(metadata)

        self.concept_metadata[concept_id] = concept_metadata

        # Track by modality
        self.modality_concepts[modality].add(concept_id)

        self.next_id += 1
        return concept_id

    def get_id(self, concept_str):
        """Get ID for a concept string"""
        return self.concept_to_id.get(concept_str)

    def get_concept(self, concept_id):
        """Get concept string for an ID"""
        return self.id_to_concept.get(concept_id)

    def update_frequency(self, concept_id, increment=1):
        """Update usage frequency for a concept"""
        if concept_id in self.concept_metadata:
            self.concept_metadata[concept_id]["frequency"] += increment

    def get_metadata(self, concept_id):
        """Get metadata for a concept"""
        return self.concept_metadata.get(concept_id, {})

    def save(self, path):
        """Save vocabulary to JSON file"""
        # Convert sets to lists for JSON serialization
        modality_concepts = {k: list(v) for k, v in self.modality_concepts.items()}

        data = {
            "concept_to_id": self.concept_to_id,
            "id_to_concept": {str(k): v for k, v in self.id_to_concept.items()},
            "concept_metadata": {str(k): v for k, v in self.concept_metadata.items()},
            "next_id": self.next_id,
            "special_tokens": self.special_tokens,
            "modality_concepts": modality_concepts
        }

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        """Load vocabulary from JSON file"""
        with open(path, 'r') as f:
            data = json.load(f)

        vocab = cls()
        vocab.concept_to_id = data["concept_to_id"]
        vocab.id_to_concept = {int(k): v for k, v in data["id_to_concept"].items()}
        vocab.concept_metadata = {int(k): v for k, v in data["concept_metadata"].items()}
        vocab.next_id = data["next_id"]
        vocab.special_tokens = data["special_tokens"]

        # Convert lists back to sets for modality tracking
        if "modality_concepts" in data:
            for modality, concept_ids in data["modality_concepts"].items():
                vocab.modality_concepts[modality] = set(concept_ids)

        return vocab

    def initialize_ascii(self):
        """Initialize with ASCII characters"""
        for i in range(128):
            char = chr(i)
            self.add_concept(char, concept_type="char")

    def get_stats(self):
        """Get statistics about the vocabulary"""
        char_concepts = sum(1 for meta in self.concept_metadata.values()
                          if meta.get("type") == "char")
        merged_concepts = sum(1 for meta in self.concept_metadata.values()
                            if meta.get("type") == "merged")
        semantic_concepts = sum(1 for meta in self.concept_metadata.values()
                              if meta.get("type") == "semantic")

        # Count concepts by modality
        modality_counts = {modality: len(concepts)
                          for modality, concepts in self.modality_concepts.items()}

        # Get most frequent concepts
        freq_concepts = [(cid, meta.get("source", ""), meta.get("frequency", 0))
                        for cid, meta in self.concept_metadata.items()]
        freq_concepts.sort(key=lambda x: x[2], reverse=True)
        top_concepts = freq_concepts[:10]

        return {
            "total_concepts": self.next_id,
            "char_concepts": char_concepts,
            "merged_concepts": merged_concepts,
            "semantic_concepts": semantic_concepts,
            "top_concepts": top_concepts,
            "modality_counts": modality_counts
        }

class SpikingSegmenter(nn.Module):
    """Dynamic segmentation system using spiking neural networks"""

    def __init__(self, concept_memory, hidden_dim=512):
        super().__init__()
        self.concept_memory = concept_memory

        # Spiking network parameters
        self.tau_mem = 15.0
        self.tau_syn = 5.0
        self.threshold = 1.0

        # Character sequence embeddings
        self.char_embeddings = nn.Embedding(
            concept_memory.char_dim,
            hidden_dim
        )

        # Segment boundary detection network
        self.segment_detector = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1)
        )

        # Spiking layer for segmentation
        self.register_buffer("boundary_neurons", torch.zeros(1000))  # Up to 1000 positions
        self.register_buffer("boundary_membrane", torch.zeros(1000))
        self.register_buffer("boundary_synaptic", torch.zeros(1000))

        # Pattern tracking for frequent segments
        self.pattern_memory = {}  # pattern -> frequency
        self.min_pattern_frequency = 5

        # Segment recognition cache
        self.segment_cache = {}  # char_sequence -> concept_id

        # Current modality tracking
        self.current_modality = "text"

        # Stats tracking
        self.total_segmentations = 0
        self.cache_hits = 0

    def set_modality(self, modality):
        """Set current modality being processed"""
        if modality in ["text", "image", "audio", "multimodal"]:
            self.current_modality = modality
            return True
        return False

    def forward(self, char_sequence, return_segments=False, modality=None):
        """Process raw character input into concept IDs"""
        # Override current modality if specified
        if modality:
            self.set_modality(modality)

        batch_size = char_sequence.shape[0] if len(char_sequence.shape) > 1 else 1

        if batch_size == 1 and not return_segments:
            # Try cache for single sequences
            cache_key = "".join(chr(c) for c in char_sequence.flatten().tolist())
            if cache_key in self.segment_cache:
                self.cache_hits += 1
                return [self.segment_cache[cache_key]]

        # Increment counter
        self.total_segmentations += batch_size

        # Convert characters to embeddings
        char_embeds = self.char_embeddings(char_sequence)  # [batch, seq_len, hidden_dim]

        # Detect segment boundaries using convolutional network
        char_embeds_conv = char_embeds.transpose(1, 2)  # [batch, hidden_dim, seq_len]
        boundary_logits = self.segment_detector(char_embeds_conv).squeeze(1)
        boundary_probs = torch.sigmoid(boundary_logits)

        # Process through spiking neurons
        boundary_spikes = []
        for b in range(batch_size):
            # Reset neuron states
            seq_len = min(1000, boundary_probs.shape[1])
            self.boundary_membrane[:seq_len] = 0
            self.boundary_synaptic[:seq_len] = 0

            # Process each position
            for t in range(10):  # 10 time steps of integration
                # Decay
                self.boundary_membrane[:seq_len] *= torch.exp(torch.tensor(-1.0 / self.tau_mem, device=self.boundary_membrane.device))
                self.boundary_synaptic[:seq_len] *= torch.exp(torch.tensor(-1.0 / self.tau_syn, device=self.boundary_synaptic.device))

                # Input from boundary probabilities (only on first timestep)
                if t == 0:
                    self.boundary_synaptic[:seq_len] += boundary_probs[b, :seq_len] * 2.0

                # Update membrane potentials
                self.boundary_membrane[:seq_len] += self.boundary_synaptic[:seq_len]

                # Lateral inhibition (if one neuron spikes, it inhibits neighbors)
                for i in range(1, seq_len-1):
                    if self.boundary_membrane[i] > self.boundary_membrane[i-1] and \
                       self.boundary_membrane[i] > self.boundary_membrane[i+1]:
                        self.boundary_membrane[i-1] *= 0.5
                        self.boundary_membrane[i+1] *= 0.5

            # Find spike positions (threshold crossing)
            spikes = (self.boundary_membrane[:seq_len] > self.threshold).nonzero().flatten().tolist()
            boundary_spikes.append([0] + spikes + [seq_len])  # Add start and end

        # Extract segments using boundaries
        segments = []
        concept_ids = []

        # Process each sequence in batch
        for b in range(batch_size):
            seq_segments, seq_concepts = self._extract_segments(
                char_sequence[b],
                char_embeds[b],
                boundary_spikes[b]
            )
            segments.append(seq_segments)
            concept_ids.append(seq_concepts)

        # Add to cache if single sequence
        if batch_size == 1 and not return_segments:
            self.segment_cache[cache_key] = concept_ids[0]

        if return_segments:
            return concept_ids, segments
        else:
            return concept_ids

    def _extract_segments(self, chars, char_embeds, boundaries):
        """Extract segments from a character sequence using spiking boundaries"""
        # Ensure tensors are on CPU for numpy operations
        chars_cpu = chars.cpu()

        segments = []
        concept_ids = []

        # Extract segments between boundaries
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i+1]
            if end > start:
                # Extract segment
                segment = chars_cpu[start:end].tolist()
                segments.append(segment)

                # Get concept for segment
                concept_id = self._get_concept_for_segment(segment, char_embeds[start:end])
                concept_ids.append(concept_id)

        return segments, concept_ids

    def _get_concept_for_segment(self, char_segment, segment_embeds):
        """Get or create concept ID for a character segment"""
        # Convert to string for lookup
        segment_str = "".join(chr(c) for c in char_segment)

        # Track pattern frequency
        if segment_str in self.pattern_memory:
            self.pattern_memory[segment_str] += 1
        else:
            self.pattern_memory[segment_str] = 1

        # Try to find existing concept
        concept_id = self.concept_memory.vocabulary.get_id(segment_str)

        if concept_id is not None:
            # Update usage statistics
            self.concept_memory.update_concept_usage(concept_id)
            return concept_id

        # Extract segment meaning
        if len(segment_embeds) > 0:
            # Get pooled representation
            segment_meaning = segment_embeds.mean(dim=0)
            # Project to concept_dim if needed
            if segment_meaning.shape[0] != self.concept_memory.concept_dim:
                # Simple linear projection
                projection_matrix = torch.randn(
                    self.concept_memory.concept_dim, segment_meaning.shape[0],
                    device=segment_meaning.device
                ) / math.sqrt(segment_meaning.shape[0])
                segment_meaning = projection_matrix @ segment_meaning
        else:
            # Handle empty segment
            segment_meaning = torch.zeros_like(self.concept_memory.concept_embeddings.weight[0])

        # Check frequency in pattern memory
        pattern_freq = self.pattern_memory.get(segment_str, 0)

        if pattern_freq >= self.min_pattern_frequency:
            # Create new concept for frequent segment
            concept_id = self.concept_memory.add_character_concept(
                segment_str,
                modality=self.current_modality
            )

            # Initialize with computed meaning
            with torch.no_grad():
                self.concept_memory.meaning_vectors[concept_id] = F.normalize(segment_meaning, dim=0)

            return concept_id
        else:
            # For infrequent segments, use character-by-character processing
            char_concepts = []
            for c in char_segment:
                char_str = chr(c)
                char_concept = self.concept_memory.vocabulary.get_id(char_str)
                if char_concept is None:
                    char_concept = self.concept_memory.add_character_concept(char_str)
                char_concepts.append(char_concept)

            return char_concepts

    def get_segmentation_stats(self):
        """Get statistics about segmentation performance"""
        return {
            "total_segmentations": self.total_segmentations,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hits / max(1, self.total_segmentations),
            "cached_segments": len(self.segment_cache),
            "frequent_patterns": len([p for p, f in self.pattern_memory.items() if f >= self.min_pattern_frequency]),
            "current_modality": self.current_modality
        }


class SpikingConceptProcessor(nn.Module):
    """Spiking neural network for processing concept sequences"""

    def __init__(self, concept_dim=512, hidden_dim=1024, num_layers=4,
                 tau_mem=20.0, tau_syn=5.0, threshold=1.0):
        super().__init__()
        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Spiking parameters
        self.tau_mem = tau_mem
        self.tau_syn = tau_syn
        self.threshold = threshold

        # Input projection
        self.input_projection = nn.Linear(concept_dim, hidden_dim)

        # Spiking layers
        self.layers = nn.ModuleList([
            SpikingLayer(
                hidden_dim,
                tau_mem=tau_mem,
                tau_syn=tau_syn,
                threshold=threshold
            )
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_projection = nn.Linear(hidden_dim, concept_dim)

        # Lateral inhibition connections (WTA circuits)
        self.register_buffer("lateral_inhibition", self._create_lateral_inhibition(hidden_dim))

        # Plasticity
        self.learning_rate = 0.01
        self.update_interval = 100
        self.updates_since_plasticity = 0

    def _create_lateral_inhibition(self, size):
        """Create lateral inhibition matrix for winner-take-all behavior"""
        mask = torch.ones(size, size)
        mask.fill_diagonal_(0)  # No self-inhibition
        return -0.1 * mask  # Negative weights for inhibition

    def forward(self, concept_embeddings, duration=20):
        """Process concept embeddings through spiking layers"""
        batch_size, seq_len, _ = concept_embeddings.shape

        # Project to hidden dimension
        hidden = self.input_projection(concept_embeddings)

        # Process through layers
        spike_history = []
        all_spikes = []

        for t in range(duration):
            layer_spikes = []

            # Input at this timestep (only present at first few timesteps)
            input_present = t < seq_len

            # Process each layer
            for i, layer in enumerate(self.layers):
                # First layer gets input from embeddings, others from previous layer
                if i == 0:
                    if input_present:
                        input_spikes = (hidden[:, t] > 0).float()
                    else:
                        input_spikes = torch.zeros(batch_size, self.hidden_dim, device=hidden.device)
                else:
                    input_spikes = layer_spikes[-1]

                # Apply lateral inhibition to enforce competition
                if i > 0:
                    # Compute inhibition
                    inhibition = torch.matmul(input_spikes, self.lateral_inhibition)
                    # Add to layer input
                    input_spikes = input_spikes + inhibition

                # Process through layer
                output_spikes = layer(input_spikes)
                layer_spikes.append(output_spikes)

            spike_history.append(layer_spikes)
            all_spikes.append(layer_spikes[-1])  # Final layer spikes

        # Convert spikes to hidden states
        final_hidden = torch.stack(all_spikes, dim=1)  # [batch, time, hidden]

        # Apply output projection
        output = self.output_projection(final_hidden)

        # Track updates for plasticity
        self.updates_since_plasticity += 1
        if self.updates_since_plasticity >= self.update_interval:
            self._apply_plasticity()
            self.updates_since_plasticity = 0

        return output, final_hidden

    def _apply_plasticity(self):
        """Apply Hebbian plasticity to spiking connections"""
        with torch.no_grad():
            for layer in self.layers:
                layer.apply_stdp(learning_rate=self.learning_rate)

class SpikingLayer(nn.Module):
    """Spiking neural network layer with STDP plasticity"""

    def __init__(self, size, tau_mem=20.0, tau_syn=5.0, threshold=1.0):
        super().__init__()
        self.size = size

        # Spiking parameters
        self.tau_mem = tau_mem
        self.tau_syn = tau_syn
        self.threshold = threshold

        # Neuron states
        self.register_buffer("membrane_potential", torch.zeros(size))
        self.register_buffer("synaptic_current", torch.zeros(size))
        self.register_buffer("refractory_counter", torch.zeros(size, dtype=torch.int))

        # Connection weights (learnable)
        self.weights = nn.Parameter(torch.randn(size, size) * 0.01)

        # STDP tracking
        self.register_buffer("pre_trace", torch.zeros(size))
        self.register_buffer("post_trace", torch.zeros(size))
        self.stdp_window = 20.0  # Time window for STDP

        # Ternary quantization
        self.register_buffer("weight_quantized", torch.zeros(size, size))
        self.quantize_weights()

    def forward(self, input_spikes):
        """Process input spikes through the layer"""
        batch_size = input_spikes.shape[0]

        # Handle batched processing by looping (not ideal but easier to understand)
        all_output_spikes = []

        for b in range(batch_size):
            # Update traces for STDP
            self.pre_trace *= torch.exp(torch.tensor(-1.0 / self.stdp_window, device=self.pre_trace.device))
            self.pre_trace += input_spikes[b]

            self.post_trace *= torch.exp(torch.tensor(-1.0 / self.stdp_window, device=self.post_trace.device))

            # Decay membrane potentials
            self.membrane_potential *= torch.exp(torch.tensor(-1.0 / self.tau_mem, device=self.membrane_potential.device))

            # Decay synaptic currents
            self.synaptic_current *= torch.exp(torch.tensor(-1.0 / self.tau_syn, device=self.synaptic_current.device))

            # Compute input based on ternary weights
            incoming = torch.matmul(input_spikes[b], self.weight_quantized)
            self.synaptic_current += incoming

            # Update membrane potential for neurons not in refractory period
            active_mask = self.refractory_counter <= 0
            self.membrane_potential[active_mask] += self.synaptic_current[active_mask]

            # Decrement refractory counters
            self.refractory_counter[self.refractory_counter > 0] -= 1

            # Check for spikes
            spiking_mask = self.membrane_potential >= self.threshold
            output_spikes = torch.zeros_like(self.membrane_potential)
            output_spikes[spiking_mask] = 1.0

            # Reset membrane potentials and set refractory period for spiking neurons
            self.membrane_potential[spiking_mask] = 0.0
            self.refractory_counter[spiking_mask] = 5  # 5 timestep refractory period

            # Update post-synaptic trace for STDP
            self.post_trace += output_spikes

            all_output_spikes.append(output_spikes)

        # Stack batch outputs
        return torch.stack(all_output_spikes)


    def apply_stdp(self, learning_rate=0.01):
        """Apply spike-timing-dependent plasticity to update weights"""
        with torch.no_grad():
            # LTP: If post neuron fires after pre neuron
            ltp = self.post_trace.unsqueeze(0) * self.pre_trace.unsqueeze(1)
            # LTD: If pre neuron fires after post neuron
            ltd = self.pre_trace.unsqueeze(0) * self.post_trace.unsqueeze(1)
            # Update weights
            delta_w = learning_rate * (ltp - ltd)
            self.weights.data += delta_w
            # Apply constraints (normalization)
            for i in range(self.size):
                norm = torch.norm(self.weights.data[i])
                if norm > 1.0:
                    self.weights.data[i] /= norm
            # Re-quantize weights
            self.quantize_weights()

    def quantize_weights(self, threshold=0.05):
        """Quantize weights to ternary values {-1, 0, 1}"""
        with torch.no_grad():
           abs_weights = torch.abs(self.weights.data)
           mask = abs_weights > threshold
           sign = torch.sign(self.weights.data)
           self.weight_quantized = sign * mask.float()

    def reset_state(self):
        """Reset all neuron states"""
        self.membrane_potential.zero_()
        self.synaptic_current.zero_()
        self.refractory_counter.zero_()
        self.pre_trace.zero_()
        self.post_trace.zero_()

class ThoughtState(nn.Module):
    """Maintains evolving thought state using spiking dynamics"""

    def __init__(self, concept_dim, thought_dim, max_thought_depth=8):
        super().__init__()
        self.concept_dim = concept_dim
        self.thought_dim = thought_dim
        self.max_thought_depth = max_thought_depth

        # Transformation networks
        self.concept_to_thought = nn.Linear(concept_dim, thought_dim)
        self.thought_to_concept = nn.Linear(thought_dim, concept_dim)

        # Spiking parameters
        self.tau_mem = 20.0
        self.tau_syn = 10.0
        self.threshold = 1.0

        # Thought state neurons
        self.register_buffer("thought_membrane", torch.zeros(thought_dim))
        self.register_buffer("thought_synaptic", torch.zeros(thought_dim))
        self.register_buffer("thought_refractory", torch.zeros(thought_dim, dtype=torch.int))

        # Thought state tracking
        self.register_buffer("thought_trace", torch.zeros(thought_dim))
        self.thought_memory = []  # Store past thought states
        self.thought_depth = 0

        # Modality-specific thoughts (stored as buffers for device compatibility)
        self.register_buffer("modality_thought_text", torch.zeros(thought_dim))
        self.register_buffer("modality_thought_image", torch.zeros(thought_dim))
        self.register_buffer("modality_thought_audio", torch.zeros(thought_dim))
        self.register_buffer("modality_thought_multimodal", torch.zeros(thought_dim))

    def reset(self):
        """Reset thought state"""
        self.thought_membrane.zero_()
        self.thought_synaptic.zero_()
        self.thought_refractory.zero_()
        self.thought_trace.zero_()

        self.thought_memory = []
        self.thought_depth = 0

        # Reset modality-specific thoughts
        self.modality_thought_text.zero_()
        self.modality_thought_image.zero_()
        self.modality_thought_audio.zero_()
        self.modality_thought_multimodal.zero_()

    def update(self, concept_embeddings, duration=20, modality="text"):
        """Update thought state with new concept embeddings"""
        batch_size, seq_len, _ = concept_embeddings.shape

        # Transform concepts to thought space
        concept_thoughts = self.concept_to_thought(concept_embeddings)

        # Process each timestep
        thought_spikes = []

        for t in range(duration):
            # Input at this timestep
            if t < seq_len:
                # Use concept at this position
                input_current = concept_thoughts[:, t].mean(dim=0)  # Average across batch
            else:
                # No new input
                input_current = torch.zeros_like(self.thought_synaptic)

            # Decay membrane potentials
            self.thought_membrane *= torch.exp(torch.tensor(-1.0 / self.tau_mem, device=self.thought_membrane.device))

            # Decay synaptic currents
            self.thought_synaptic *= torch.exp(torch.tensor(-1.0 / self.tau_syn, device=self.thought_synaptic.device))

            # Add input current
            self.thought_synaptic += input_current

            # Update membrane potentials (only for neurons not in refractory period)
            active_mask = self.thought_refractory <= 0
            self.thought_membrane[active_mask] += self.thought_synaptic[active_mask]

            # Decrement refractory counters
            self.thought_refractory[self.thought_refractory > 0] -= 1

            # Check for spikes
            spiking_mask = self.thought_membrane >= self.threshold
            spiking_neurons = torch.where(spiking_mask)[0]

            # Reset membrane potentials and set refractory period
            self.thought_membrane[spiking_mask] = 0.0
            self.thought_refractory[spiking_mask] = 5  # 5 timestep refractory period

            # Record spike activity
            spike_pattern = torch.zeros_like(self.thought_membrane)
            spike_pattern[spiking_neurons] = 1.0
            thought_spikes.append(spike_pattern)

            # Update thought trace
            self.thought_trace *= 0.9  # Decay
            self.thought_trace += spike_pattern  # Add new activity

        # Create thought state from spike patterns
        thought_state = torch.stack(thought_spikes).mean(dim=0)

        # Store in memory (limiting depth)
        self.thought_memory.append(thought_state)
        if len(self.thought_memory) > self.max_thought_depth:
            self.thought_memory = self.thought_memory[1:]

        self.thought_depth = min(self.thought_depth + 1, self.max_thought_depth)

        # Update modality-specific thought
        if modality == "text":
            self.modality_thought_text = 0.9 * self.modality_thought_text + 0.1 * thought_state
        elif modality == "image":
            self.modality_thought_image = 0.9 * self.modality_thought_image + 0.1 * thought_state
        elif modality == "audio":
            self.modality_thought_audio = 0.9 * self.modality_thought_audio + 0.1 * thought_state
        else:  # multimodal
            self.modality_thought_multimodal = 0.9 * self.modality_thought_multimodal + 0.1 * thought_state

        return thought_state

    def project_to_concept_space(self, modality="text"):
        """Project current thought back to concept space"""
        # Get current thought state
        if not self.thought_memory:
            # Return zero vector if no thoughts yet
            return torch.zeros(self.concept_dim, device=self.thought_trace.device)

        # Use modality-specific thought if available and active
        if modality == "text":
            modality_thought = self.modality_thought_text
        elif modality == "image":
            modality_thought = self.modality_thought_image
        elif modality == "audio":
            modality_thought = self.modality_thought_audio
        else:
            modality_thought = self.modality_thought_multimodal

        if torch.norm(modality_thought) > 0.1:
            thought = modality_thought
        else:
            # Use latest general thought
            thought = self.thought_memory[-1]

        # Project to concept space
        concept_projection = self.thought_to_concept(thought)

        return F.gelu(concept_projection)  # Add non-linearity
class NeuroConcept(nn.Module):
    """Complete neuromorphic concept processing system with spiking dynamics"""

    def __init__(self, char_dim=256, concept_dim=512, hidden_dim=1024,
                 thought_dim=2048, num_layers=4, device="cuda"):
        super().__init__()
        self.char_dim = char_dim
        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.thought_dim = thought_dim
        self.device = device

        # Create neural concept memory
        self.concept_memory = NeuralConceptMemory(
            char_dim=char_dim,
            concept_dim=concept_dim,
            device=device
        )

        # Create spiking segmenter
        self.segmenter = SpikingSegmenter(
            self.concept_memory,
            hidden_dim=hidden_dim
        )

        # Create spiking processor
        self.processor = SpikingConceptProcessor(
            concept_dim=concept_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        # Create thought state
        self.thought_state = ThoughtState(
            concept_dim=concept_dim,
            thought_dim=thought_dim
        )

        # Output projection
        self.output_projection = nn.Linear(concept_dim, concept_dim)

        # Current modality tracking
        self.current_modality = "text"

        # Data directory
        self.data_dir = os.path.join(os.getcwd(), ".data")
        os.makedirs(self.data_dir, exist_ok=True)

        # Move to device
        self.to(device)

        logger.info(f"NeuroConcept initialized with {sum(p.numel() for p in self.parameters())} parameters")

    def save_model(self, path=None):
        """Save model state and vocabulary"""
        if path is None:
            path = os.path.join(self.data_dir, "neuro_concept_model")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Save model state
        torch.save(self.state_dict(), f"{path}.pt")

        # Save vocabulary
        vocab_path = os.path.join(os.path.dirname(path), "vocabulary.json")
        self.concept_memory.save_vocabulary(vocab_path)

        logger.info(f"Model saved to {path}")
        return path

    @classmethod
    def load_model(cls, path, **kwargs):
        """Load model from saved state"""
        # Create new model
        model = cls(**kwargs)

        # Load vocabulary
        vocab_path = os.path.join(os.path.dirname(path), "vocabulary.json")
        if os.path.exists(vocab_path):
            model.concept_memory.load_vocabulary(vocab_path)

        # Load model state
        model.load_state_dict(torch.load(f"{path}.pt"))

        logger.info(f"Model loaded from {path}")
        return model

    def initialize_vocabulary(self, vocab_path=None):
        """Initialize vocabulary from file or with basic concepts"""
        if vocab_path and os.path.exists(vocab_path):
            return self.concept_memory.load_vocabulary(vocab_path)
        else:
            # Initialize with ASCII
            self.concept_memory.vocabulary.initialize_ascii()

            # Save initialized vocabulary
            default_path = os.path.join(self.data_dir, "vocabulary.json")
            self.concept_memory.save_vocabulary(default_path)

            return self.concept_memory.vocabulary.next_id

    def forward(self, char_ids, target_concepts=None, modality=None):
        """Forward pass with raw character input"""
        # Set modality if provided
        if modality:
            self.current_modality = modality
            self.segmenter.set_modality(modality)

        # Convert characters to concepts
        concept_ids = self.segmenter(char_ids, modality=self.current_modality)

        # Get concept embeddings
        batch_size = char_ids.shape[0]
        seq_length = max(len(ids) for ids in concept_ids)

        # Create padded tensor of concept IDs
        padded_concepts = torch.zeros(batch_size, seq_length, dtype=torch.long, device=self.device)
        concept_mask = torch.zeros(batch_size, seq_length, dtype=torch.bool, device=self.device)

        for b, ids in enumerate(concept_ids):
            if isinstance(ids, list):
                flat_ids = []
                for item in ids:
                    if isinstance(item, list):
                        flat_ids.extend(item)
                    else:
                        flat_ids.append(item)

                length = min(len(flat_ids), seq_length)
                padded_concepts[b, :length] = torch.tensor(flat_ids[:length], device=self.device)
                concept_mask[b, :length] = True
            else:
                # Single concept ID
                padded_concepts[b, 0] = ids
                concept_mask[b, 0] = True

        # Get concept embeddings
        concept_embeds = self.concept_memory(padded_concepts)

        # Update thought state
        thought_context = self.thought_state.update(concept_embeds, modality=self.current_modality)

        # Enhance embeddings with thought context
        thought_projection = self.thought_state.project_to_concept_space(modality=self.current_modality)

        # Add thought projection to each position
        enhanced_embeds = concept_embeds + thought_projection.unsqueeze(0).unsqueeze(0)

        # Process through spiking network
        outputs, hidden_states = self.processor(enhanced_embeds)

        # Apply final projection
        logits = self.output_projection(outputs)

        # Compute loss if target concepts provided
        loss = None
        if target_concepts is not None:
            # Convert targets to tensor if needed
            if not torch.is_tensor(target_concepts):
                target_concepts = torch.tensor(target_concepts, device=self.device)

            # Shift for next-token prediction
            shift_logits = logits[:, :-1, :]
            shift_targets = target_concepts[:, 1:]

            # Apply mask if needed
            if concept_mask is not None:
                shift_mask = concept_mask[:, 1:]
                active_loss = shift_mask.bool()
                active_logits = shift_logits[active_loss]
                active_targets = shift_targets[active_loss]

                if active_targets.numel() > 0:
                    loss_fn = nn.CrossEntropyLoss()
                    loss = loss_fn(active_logits, active_targets)
            else:
                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(shift_logits.reshape(-1, shift_logits.size(-1)),
                               shift_targets.reshape(-1))

        return loss, logits, hidden_states

    def process_text(self, text, return_segments=False):
        """Process raw text into concept IDs"""
        # Convert text to character IDs
        chars = [ord(c) % self.char_dim for c in text]

        # Convert to tensor
        char_tensor = torch.tensor(chars, dtype=torch.long, device=self.device).unsqueeze(0)

        # Run segmentation
        with torch.no_grad():
            if return_segments:
                concept_ids, segments = self.segmenter(
                    char_tensor,
                    return_segments=True,
                    modality=self.current_modality
                )
                return concept_ids[0], segments[0]
            else:
                concept_ids = self.segmenter(
                    char_tensor,
                    modality=self.current_modality
                )
                return concept_ids[0]

    def generate(self, input_text, max_length=100, temperature=0.8, top_k=40, top_p=0.9):
        """Generate text continuation"""
        # Process input text
        concept_ids, segments = self.process_text(input_text, return_segments=True)

        # Flatten any nested lists (from character-by-character fallback)
        if not torch.is_tensor(concept_ids):
            flat_ids = []
            for cid in concept_ids:
                if isinstance(cid, list):
                    flat_ids.extend(cid)
                else:
                    flat_ids.append(cid)
            concept_ids = torch.tensor(flat_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        else:
            concept_ids = concept_ids.unsqueeze(0)

        # Set to eval mode
        self.eval()

        # Reset thought state
        self.thought_state.reset()

        # Generate concepts
        generated_concepts = concept_ids.tolist()[0]

        with torch.no_grad():
            cur_len = len(generated_concepts)

            while cur_len < max_length:
                # Get model output
                input_concepts = torch.tensor(generated_concepts, dtype=torch.long, device=self.device).unsqueeze(0)
                _, logits, _ = self(
                    input_concepts,
                    modality=self.current_modality
                )

                next_token_logits = logits[0, -1, :]

                # CRITICAL: Mask out logits for concepts beyond vocabulary size
                valid_vocab_size = self.concept_memory.vocabulary.next_id
                if next_token_logits.shape[0] > valid_vocab_size:
                    next_token_logits[valid_vocab_size:] = float("-inf")

                # Apply temperature
                next_token_logits = next_token_logits / temperature

                # Apply top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                    next_token_logits[top_k_indices] = top_k_logits

                # Apply top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(
                        dim=0, index=sorted_indices, src=sorted_indices_to_remove
                    )
                    next_token_logits[indices_to_remove] = float("-inf")

                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

                # Add to generated sequence
                generated_concepts.append(next_token)
                cur_len += 1

        # Convert generated concepts to text
        generated_text = self._concepts_to_text(generated_concepts)

        return generated_text

    def _concepts_to_text(self, concept_ids):
        """Convert concept IDs back to text"""
        text_parts = []

        for concept_id in concept_ids:
            # Skip if out of range
            if concept_id >= self.concept_memory.vocabulary.next_id:
                text_parts.append("[UNK]")
                continue

            # Lookup concept source if available
            source = self.concept_memory.vocabulary.id_to_concept.get(concept_id)

            if source:
                text_parts.append(source)
            else:
                # Ultimate fallback
                text_parts.append(f"[C{concept_id}]")

        return "".join(text_parts)

    def visualize_activity(self, text):
        """Visualize spiking activity for a given text input"""
        import matplotlib.pyplot as plt

        # Process text to get concepts and segments
        concept_ids, segments = self.process_text(text, return_segments=True)

        # Get concept embeddings
        concept_embeds = self.concept_memory(torch.tensor(concept_ids, device=self.device).unsqueeze(0))

        # Process through spiking network
        with torch.no_grad():
            self.thought_state.reset()
            thought_context = self.thought_state.update(concept_embeds)
            outputs, hidden_states = self.processor(concept_embeds, duration=50)

        # Create visualization
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))

        # Plot segments
        ax1.set_title("Segmentation")
        segment_text = []
        segment_positions = [0]
        position = 0

        for segment in segments:
            segment_str = "".join(chr(c) for c in segment)
            segment_text.append(segment_str)
            position += len(segment_str)
            segment_positions.append(position)

        for i, (start, end) in enumerate(zip(segment_positions[:-1], segment_positions[1:])):
            ax1.axvspan(start, end, alpha=0.2, color=f"C{i%10}")
            ax1.text((start + end) / 2, 0.5, segment_text[i],
                     horizontalalignment='center', verticalalignment='center')

        ax1.set_xlim(0, position)
        ax1.set_ylim(0, 1)
        ax1.axis('off')

        # Plot thought state
        ax2.set_title("Thought State Activation")
        thought_data = torch.stack(self.thought_state.thought_memory).cpu().numpy()
        ax2.imshow(thought_data.T, aspect='auto', interpolation='nearest', cmap='viridis')
        ax2.set_xlabel("Time Step")
        ax2.set_ylabel("Thought Neuron ID")

        # Plot spiking activity
        ax3.set_title("Neural Activity")
        hidden_activity = hidden_states.mean(dim=0).cpu().numpy()
        ax3.imshow(hidden_activity.T, aspect='auto', interpolation='nearest', cmap='inferno')
        ax3.set_xlabel("Time Step")
        ax3.set_ylabel("Hidden Neuron ID")

        plt.tight_layout()
        return fig

    def get_status(self):
        """Get comprehensive status of the model"""
        concept_stats = self.concept_memory.get_concept_stats()
        segmentation_stats = self.segmenter.get_segmentation_stats()

        return {
            "model_size": {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.processor.num_layers,
                "total_concepts": concept_stats["total_concepts"],
                "parameter_count": sum(p.numel() for p in self.parameters())
            },
            "concept_stats": concept_stats,
            "segmentation_stats": segmentation_stats,
            "current_modality": self.current_modality
        }

# example usage
if __name__ == "__main__":
    # Create model with optimized settings for current hardware
    # Create model
    model = NeuroConcept(
        char_dim=256,
        concept_dim=512,
        hidden_dim=1024,
        thought_dim=2048,
        num_layers=4,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Initialize or load vocabulary
    vocab_path = os.path.join(model.data_dir, "vocabulary.json")
    if os.path.exists(vocab_path):
        print(f"Loading vocabulary from {vocab_path}")
        model.concept_memory.load_vocabulary(vocab_path)
    else:
        print("Initializing new vocabulary")
        model.initialize_vocabulary()

    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Vocabulary contains {model.concept_memory.vocabulary.next_id} concepts")

    # Simple interactive loop
    print("\nNeuroConcept system ready. Type 'exit' to quit.")
    print("Special commands: 'save', 'stats', 'visualize', 'modality <text|image|audio>'")

    while True:
        try:
            user_input = input("\nYou: ")

            if user_input.lower() == 'exit':
                break
            elif user_input.lower() == 'save':
                save_path = model.save_model()
                print(f"Model and vocabulary saved to {save_path}")
                continue
            elif user_input.lower() == 'stats':
                status = model.get_status()
                print("\nSystem stats:")
                print(f"  Hidden dimension: {status['model_size']['hidden_dim']}")
                print(f"  Number of layers: {status['model_size']['num_layers']}")
                print(f"  Total concepts: {status['model_size']['total_concepts']}")
                print(f"  Parameter count: {status['model_size']['parameter_count']:,}")
                print(f"  Current modality: {status['current_modality']}")

                # Print concept stats
                concept_stats = status['concept_stats']
                print("\nConcept stats:")
                print(f"  Character concepts: {concept_stats['char_concepts']}")
                print(f"  Merged concepts: {concept_stats['merged_concepts']}")
                print(f"  Semantic concepts: {concept_stats['semantic_concepts']}")

                # Print top concepts
                print("\nTop concepts by frequency:")
                for cid, source, freq in concept_stats['top_concepts'][:5]:
                    print(f"  {source}: {freq}")
                continue
            elif user_input.lower() == 'visualize':
                last_text = input("Enter text to visualize: ")
                fig = model.visualize_activity(last_text)
                fig.savefig("neural_activity.png")
                print("Neural activity visualization saved as 'neural_activity.png'")
                continue
            elif user_input.lower().startswith('modality '):
                requested_modality = user_input.split(' ')[1].lower()
                if requested_modality in ["text", "image", "audio", "multimodal"]:
                    model.current_modality = requested_modality
                    model.segmenter.set_modality(requested_modality)
                    print(f"Switched to {requested_modality} modality")
                else:
                    print(f"Unknown modality '{requested_modality}'")
                continue

            # Generate response
            response = model.generate(
                input_text=user_input,
                max_length=min(len(user_input) * 3, 200),
                temperature=0.8
            )

            print(f"\nNeuroConcept: {response}")

        except KeyboardInterrupt:
            print("\nInterrupt received. Type 'exit' to quit or continue.")
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()

    # Save before exit
    model.save_model()
    print("\nThank you for using NeuroConcept!")

