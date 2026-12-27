
from python_core.evolve import evolve
from collections import Counter


def main():
    explode_, history, diagnostics, curriculum = evolve(
        explode_size=80, generations=60, seed=42
    )

    print("\n" + "=" * 60)
    print("REPORT")
    print("=" * 60)
    print("\n--- Dynamic ---")
    for gen, best, mean, stage, n_sp in history[::10]:
        print(f"gen {gen:3d}: best={best:7.2f}, mean={mean:7.2f}, "
              f"stage={stage}, species={n_sp}")
    print(f"\n--- Compress: {len(diagnostics)} событий ---")
    reasons = Counter(d.get("reason", "?") for d in diagnostics)
    for r, c in reasons.most_common(5):
        print(f"  {c:3d}x  {r}")
    print("\n--- Invariants (from physics_laws) ---")
    from python_core.env_composition import CompositionalWorld
    from python_core.invariants import InvariantDeriver
    env = CompositionalWorld(seed=0)
    inv = InvariantDeriver(env.physics_laws())
    for f in inv.invariants:
        print(f"  - {f.__name__}")
    print(f"\n--- Curriculum: final stage = {curriculum.stage['name']} ---")
    print("\n--- C-Core Brain Stats (Best Agent) ---")
    if explode_:
        best_agent = max(explode_, key=lambda a: a.genome.fitness)
        c_stats = best_agent.stats()
        for k, v in c_stats.items():
            print(f"  {k}: {v}")

    print(f"  sensors: {curriculum.stage['sensors']}")
    print(f"  actions: {curriculum.stage['actions']}")
    print("\n" + "=" * 60)
    print("Warning!")
    print("=" * 60)

    print("""
Subgraph compression is a heuristic. Diagnostics reveal *what* has 
been compressed (a sequence of length N repeated M times), 
but they do not prove that the system has "understood" the underlying meaning. 
It is a mechanism that *can* lead to the formation of concepts. 
Invariants are derived from the environment's `physics_laws`, 
yet the set of such invariants remains constrained by the laws that 
the environment is capable of formulating.
Meta-evolution of the curriculum is a simple heuristic (based on fitness plateaus).
""")


if __name__ == "__main__":
    main()