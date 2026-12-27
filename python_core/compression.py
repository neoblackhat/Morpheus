class ConceptNode:
    def __init__(self, name, subgraph, inputs, outputs):
        self.name = name
        self.subgraph = subgraph
        self.inputs = set(inputs)
        self.outputs = set(outputs)
        self.activation_count = 0
        self.compression_level = 0

    def __repr__(self):
        return (f"Concept({self.name}, edges={len(self.subgraph)}, "
                f"act={self.activation_count})")


class Compressor:
    def __init__(self, min_count=5, max_len=6):
        self.min_count = min_count
        self.max_len = max_len
        self.diagnostics = []

    def find_repeated_chains(self, activation_history):
        chains = {}
        for i in range(len(activation_history) - self.max_len):
            window = activation_history[i:i + self.max_len]
            chain = tuple(n for step in window for n in sorted(step))
            if len(chain) >= 2:
                chains[chain] = chains.get(chain, 0) + 1
        return {c: n for c, n in chains.items() if n >= self.min_count}

    def compress(self, genome, concept_registry):
        chains = self.find_repeated_chains(getattr(genome, "_history", []))
        created = []
        for chain, count in chains.items():
            name = f"concept_{len(concept_registry)}"
            concept = ConceptNode(name, subgraph={}, inputs={chain[0]},
                                  outputs={chain[-1]})
            concept.activation_count = count
            concept_registry[name] = concept
            created.append((name, chain, count))
            self.diagnostics.append({
                "concept": name,
                "chain_len": len(chain),
                "count": count,
                "reason": f"chain repeated {count}x (threshold {self.min_count})",
            })
        return created

    def unpack(self, concept_name, concept_registry):
        if concept_name in concept_registry:
            concept = concept_registry[concept_name]
            if concept.activation_count < self.min_count:
                del concept_registry[concept_name]
                self.diagnostics.append({
                    "concept": concept_name,
                    "action": "unpacked",
                    "reason": f"activation dropped to {concept.activation_count}",
                })
                return True
        return False