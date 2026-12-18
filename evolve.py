
import random
from env_composition import CompositionalWorld
from genome import InnovationTracker, Species
from invariants import InvariantDeriver
from compression import Compressor
from agent import GraphAgent
from curriculum import MetaCurriculum


def run_episode(agent, env, invariant_deriver, steps=200):
    env.reset()
    agent.pos = tuple(env.agent_pos)
    agent.last_pos = None
    agent.has_key = False
    agent.door_open = False
    agent.energy = 100.0

    total_reward = 0.0
    for _ in range(steps):
        if env.energy <= 0 or env.goal_reached:
            break
        sensory = env.sense()
        action, r = agent.step(sensory, env, invariant_deriver)
        total_reward += r
    return total_reward


def evolve(explode_size=80, generations=60, seed=42):
    rng = random.Random(seed)
    InnovationTracker.reset()

    env = CompositionalWorld(seed=seed)
    inv_deriver = InvariantDeriver(env.physics_laws())
    compressor = Compressor(min_count=5, max_len=6)
    curriculum = MetaCurriculum(window=10)

    explode_ = [GraphAgent(seed=rng.randint(0, 10**6)) for _ in range(explode_size)]
    for a in explode_:
        a.genome.nodes = {"energy", "touch_wall", "act_forward", "act_turn_left",
                          "act_turn_right"}

    species_list = []
    history = []

    for gen in range(generations):

        scores = []
        for a in explode_:
            s = run_episode(a, env, inv_deriver)
            a.genome.fitness = s
            scores.append(s)


        if not species_list:
            species_list = [Species(explode_[0].genome)]
        for a in explode_:
            placed = False
            for sp in species_list:
                if sp.try_add(a.genome):
                    placed = True
                    break
            if not placed:
                species_list.append(Species(a.genome))
        for sp in species_list:
            sp.update_representative()


        for a in explode_:
            compressor.compress(a.genome, a.concepts)

        for a in explode_:
            for cname in list(a.concepts.keys()):
                if a.concepts[cname].activation_count < compressor.min_count:
                    compressor.unpack(cname, a.concepts)

        new_pop = []
        for sp in species_list:
            sp.members.sort(key=lambda g: -g.fitness)
            elite_count = max(1, len(sp.members) // 5)
            elite = sp.members[:elite_count]
            for g in elite:
                for _ in range(max(1, explode_size // (len(species_list) * elite_count))):
                    child = g.__class__(edges=dict(g.edges), nodes=set(g.nodes),
                                        seed=rng.randint(0, 10**6))
                    child.mutate(InnovationTracker)
                    new_pop.append(GraphAgent(genome=child,
                                              seed=rng.randint(0, 10**6)))

        while len(new_pop) < explode_size:
            parent = rng.choice(explode_)
            child = parent.genome.__class__(edges=dict(parent.genome.edges),
                                            nodes=set(parent.genome.nodes),
                                            seed=rng.randint(0, 10**6))
            child.mutate(InnovationTracker)
            new_pop.append(GraphAgent(genome=child,
                                      seed=rng.randint(0, 10**6)))
        explode_ = new_pop[:explode_size]

        best = max(scores)
        mean = sum(scores) / len(scores)
        curriculum.record(best)
        advanced = curriculum.advance()
        history.append((gen, best, mean, curriculum.stage["name"],
                        len(species_list)))

        print(f"gen {gen:3d} | best={best:7.2f} | mean={mean:7.2f} | "
              f"stage={curriculum.stage['name']:12s} | species={len(species_list)}")
        if advanced:
            print(f"  → curriculum advanced to '{curriculum.stage['name']}'")

    return explode_, history, compressor.diagnostics, curriculum


if __name__ == "__main__":
    explode_, hist, diag, curr = evolve()
    print("\n=== Diagnostic compression ===")
    for d in diag[:20]:
        print(d)