Morpheus: CPU-Cache Native Evolutionary AI

![concept](images/concept.png)

Morpheus is an experimental AI architecture built on biological evolution principles and strict hardware frugality. Instead of relying on brute-force dense matrix multiplications on GPUs, it uses sparse, dynamic graphs designed to fit and execute entirely within CPU cache memory (L1 / L2 / L3).

1. Core Philosophy

• Anti-Wastefulness & Locality: The primary bottleneck in modern AI is moving data between RAM and compute units (the von Neumann bottleneck). Keeping an agent's topology and active state strictly inside CPU caches brings computation close to Near-Memory Computing.
• Bottom-Up Evolution (Subsumption Architecture): Intelligence is not engineered as a monolith; it is grown incrementally—from hardcoded reflex arcs (sensor -> action) to higher-level planning and abstract layers.
• Metabolic Cost of Complexity: Every graph node and compressed concept consumes "energy" on every tick. Only topologies that maximize adaptability with minimal structural overhead survive.
• Experience Compression (Myelination): Frequently repeated activation chains are collapsed into single macro-nodes (ConceptNode), freeing up computational budget and accelerating reaction times.

2. Current Prototype Architecture (Python)

The current codebase serves as a minimal sandbox for validating topology evolution, lifetime plasticity, and graph compression inside a compositional environment:
• CompositionalWorld (env_composition.py): A 2D grid world governed by physical invariants (energy bounds, walls, key, door, pushable blocks, and goal gradient).
• Genome & Species (genome.py): NEAT-style graph evolution supporting weight mutations, edge splitting, node addition/removal, and speciation via structural compatibility.
• GraphAgent (agent.py): The execution core. Propagates signals across active nodes within a depth limit (max_ttl) and applies local Hebbian plasticity driven by environmental rewards.
• Compressor (compression.py): Detects recurring patterns in activation histories and packs them into ConceptNode shortcuts (with support for unpacking when usage drops).
• MetaCurriculum (curriculum.py): Progressively expands the sensorimotor loop (instincts → sensorimotor → key_door → full) whenever fitness plateaus.

3. Known Prototype Limitations (TODO Before Porting)

1. Wire Compressor to Agent Execution: Pass GraphAgent._history into Compressor.compress() and integrate ConceptNode directly into _propagate() so compressed concepts act as fast execution shortcuts.
2. Threshold Sensory Activation & Inhibition: Filter active sensors by signal threshold rather than dictionary key presence, and support inhibitory (negative) edge weights.
3. Strict Curriculum Stage Isolation: Restrict active sensors and motor outputs in sense() and _decode() to match the current MetaCurriculum stage.
4. Hidden-Layer Plasticity: Extend lifetime weight updates beyond direct (sensor -> action) edges to cover full active propagation chains.

4. Target Architecture: Porting to C/Zig (L1/L2 Cache Residency)

Once the behavioral dynamics are validated in Python, the core will be rewritten in C/Zig using Data-Oriented Design (zero pointers, zero string lookups, and zero heap allocations during simulation):
• Dense Indexing: Replace string identifiers with contiguous u16 node IDs covering sensors, motor outputs, hidden nodes, and concepts.
• Flat CSR (Compressed Sparse Row) Graphs: Store topology in cache-line-aligned (64-byte) flat arrays (offsets, dst_nodes, weights: i8). An entire agent graph fits within a few hundred bytes of L1 cache.
• Bitwise Signal Propagation: Represent active node states as bitmasks (u128 / SIMD), reducing signal propagation to integer arithmetic and bitwise instructions.

• Sources \
https://arxiv.org/abs/2003.03384 \
https://github.com/google-research/google-research/tree/master/automl_zero \
https://tomray.me/tierra/ \
https://en.wikipedia.org/wiki/Tierra_(computer_simulation) \
https://avida-ed.msu.edu/app/AvidaED.html \
https://ofria.com/ \
https://arxiv.org/abs/cs/0309048 \
https://en.wikipedia.org/wiki/Baldwin_effect \


License

Licensed under the GNU General Public License v3.0 (GPL-3.0).
