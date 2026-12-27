import random

class InnovationTracker:
    _counter = 0
    _map = {}

    @classmethod
    def get(cls, src, dst):
        key = (src, dst)
        if key not in cls._map:
            cls._map[key] = cls._counter
            cls._counter += 1
        return cls._map[key]

    @classmethod
    def reset(cls):
        cls._counter = 0
        cls._map = {}


class Genome:
    def __init__(self, edges=None, nodes=None, seed=0):
        self.rng = random.Random(seed)
        self.edges = dict(edges) if edges else {}
        self.nodes = set(nodes) if nodes else set()
        self.fitness = 0.0

    def __deepcopy__(self, memo):
        new_g = Genome(edges=dict(self.edges), nodes=set(self.nodes), seed=self.rng.randint(0, 10 ** 6))
        new_g.fitness = self.fitness
        new_g._parent_ptr = getattr(self, "_agent_ptr", None)
        new_g._parent_agent = getattr(self, "_agent_ref", None)
        return new_g

    def mutate(self, innovation_tracker):
        if getattr(self, "_agent_ptr", None) is not None:
            self._parent_ptr = self._agent_ptr
            self._parent_agent = self._agent_ref
        r = self.rng.random()
        if r < 0.35:
            self._mutate_weight()
        elif r < 0.60:
            self._mutate_split_edge(innovation_tracker)
        elif r < 0.80:
            self._mutate_dead_edge(innovation_tracker)
        elif r < 0.95:
            self._mutate_add_node(innovation_tracker)
        else:
            self._mutate_remove_edge()
        return self

    def _mutate_weight(self):
        if not self.edges:
            return
        iid = self.rng.choice(list(self.edges.keys()))
        self.edges[iid] += self.rng.gauss(0, 0.2)
        self.edges[iid] = max(-5.0, min(5.0, self.edges[iid]))

    def _mutate_split_edge(self, tracker):
        if not self.edges:
            return
        iid = self.rng.choice(list(self.edges.keys()))
        w = self.edges.pop(iid)
        new_node = f"split_{tracker._counter}"
        self.nodes.add(new_node)
        e1 = tracker.get(self._iid_to_src(iid), new_node)
        e2 = tracker.get(new_node, self._iid_to_dst(iid))
        self.edges[e1] = 1.0
        self.edges[e2] = w

    def _mutate_dead_edge(self, tracker):
        if len(self.nodes) < 2:
            return
        a, b = self.rng.sample(list(self.nodes), 2)
        iid = tracker.get(a, b)
        self.edges[iid] = self.rng.uniform(-0.01, 0.01)

    def _mutate_add_node(self, tracker):
        new_node = f"node_{tracker._counter}"
        self.nodes.add(new_node)
        if self.nodes:
            src = self.rng.choice(list(self.nodes - {new_node}))
            dst = self.rng.choice(list(self.nodes - {new_node}))
            self.edges[tracker.get(src, new_node)] = 1.0
            self.edges[tracker.get(new_node, dst)] = 1.0

    def _mutate_remove_edge(self):
        if self.edges:
            iid = self.rng.choice(list(self.edges.keys()))
            del self.edges[iid]

    @staticmethod
    def _iid_to_src(iid):
        for (s, d), i in InnovationTracker._map.items():
            if i == iid:
                return s
        return "unknown"

    @staticmethod
    def _iid_to_dst(iid):
        for (s, d), i in InnovationTracker._map.items():
            if i == iid:
                return d
        return "unknown"


    def crossover(self, other, rng):
        child_edges = {}
        for iid, w in self.edges.items():
            if iid in other.edges:
                child_edges[iid] = w if self.fitness >= other.fitness else other.edges[iid]
            else:
                child_edges[iid] = w
        if other.fitness > self.fitness:
            for iid, w in other.edges.items():
                if iid not in self.edges:
                    child_edges[iid] = w

        child = Genome(
            edges=child_edges,
            nodes=self.nodes | other.nodes,
            seed=rng.randint(0, 10**6),
        )
        best_parent = self if self.fitness >= other.fitness else other
        child._parent_ptr = getattr(best_parent, "_agent_ptr", None)
        child._parent_agent = best_parent
        return child



def compatibility(g1, g2, c1=1.0, c3=0.4):
    e1, e2 = set(g1.edges), set(g2.edges)
    disjoint = len(e1 ^ e2)
    common = e1 & e2
    wdiff = (sum(abs(g1.edges[i] - g2.edges[i]) for i in common) / len(common)
             if common else 0.0)
    return c1 * disjoint / max(len(e1), len(e2), 1) + c3 * wdiff


class Species:
    def __init__(self, representative):
        self.representative = representative
        self.members = [representative]
        self.best_fitness = -float("inf")

    def try_add(self, genome, threshold=0.6):
        if compatibility(self.representative, genome) < threshold:
            self.members.append(genome)
            return True
        return False

    def update_representative(self):
        if self.members:
            self.best_fitness = max(m.fitness for m in self.members)
            self.representative = max(self.members, key=lambda m: m.fitness)