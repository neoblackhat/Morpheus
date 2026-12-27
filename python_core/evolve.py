import random
from python_core.env_composition import CompositionalWorld
from genome import InnovationTracker, Species
from invariants import InvariantDeriver
from python_core.compression import Compressor
from python_core.agent import GraphAgent
from python_core.curriculum import MetaCurriculum


def run_episode(agent, env, invariant_deriver, steps=300):
    env.reset()
    agent.pos = tuple(env.agent_pos)
    agent.last_pos = None
    agent.has_key = False
    agent.door_open = False
    agent.energy = 100.0

    total_reward = 0.0
    prev_grad = None

    for _ in range(steps):
        if env.energy <= 0 or env.goal_reached:
            break
        sensory = env.sense()
        action, r = agent.step(sensory, env, invariant_deriver)
        curr_grad = sensory.get("goal_grad")
        if curr_grad is not None and prev_grad is not None:
            diff_grad = curr_grad - prev_grad
            if abs(diff_grad) > 0.01:
                agent.feedback(diff_grad * 1.5)
                r += diff_grad * 1.5
        prev_grad = curr_grad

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
        a.genome.nodes = {
            "energy", "touch_wall", "act_forward", "act_turn_left", "act_turn_right"
        }

    species_list = []
    history = []

    for gen in range(generations):
        scores = []
        for a in explode_:
            s = run_episode(a, env, inv_deriver)
            a.genome.fitness = s
            scores.append(s)
        for sp in species_list:
            sp.members = []

        if not species_list:
            species_list = [Species(explode_[0].genome)]
            species_list[0].members = []

        for a in explode_:
            placed = False
            for sp in species_list:
                if sp.try_add(a.genome):
                    placed = True
                    break
            if not placed:
                species_list.append(Species(a.genome))

        species_list = [sp for sp in species_list if sp.members]
        for sp in species_list:
            sp.update_representative()
        explode_.sort(key=lambda a: -a.genome.fitness)
        elite_pool = explode_[: max(4, explode_size // 5)]

        new_pop = []


        for champ in elite_pool[:4]:
            clone_g = champ.genome.__class__(
                edges=dict(champ.genome.edges),
                nodes=set(champ.genome.nodes),
                seed=rng.randint(0, 10**6),
            )
            clone_agent = GraphAgent(genome=clone_g, seed=rng.randint(0, 10**6))
            clone_agent.inherit_from(champ)
            new_pop.append(clone_agent)


        while len(new_pop) < explode_size:
            parent_agent = rng.choice(elite_pool)
            child_g = parent_agent.genome.__class__(
                edges=dict(parent_agent.genome.edges),
                nodes=set(parent_agent.genome.nodes),
                seed=rng.randint(0, 10**6),
            )
            child_g.mutate(InnovationTracker)
            child_agent = GraphAgent(genome=child_g, seed=rng.randint(0, 10**6))
            child_agent.inherit_from(parent_agent)
            new_pop.append(child_agent)

        explode_ = new_pop

        best = max(scores)
        mean = sum(scores) / len(scores)
        curriculum.record(best)
        advanced = curriculum.advance()
        history.append((gen, best, mean, curriculum.stage["name"], len(species_list)))

        print(
            f"gen {gen:3d} | best={best:7.2f} | mean={mean:7.2f} | "
            f"stage={curriculum.stage['name']:12s} | species={len(species_list)}"
        )
        if advanced:
            print(f"  → curriculum advanced to '{curriculum.stage['name']}'")
    for a in explode_:
        a.genome.fitness = run_episode(a, env, inv_deriver)

    return explode_, history, compressor.diagnostics, curriculum


if __name__ == "__main__":
    explode_, hist, diag, curr = evolve()
