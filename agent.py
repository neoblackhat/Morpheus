import random
from genome import Genome, InnovationTracker


class GraphAgent:
    def __init__(self, genome=None, seed=0):
        self.rng = random.Random(seed)
        self.genome = genome or Genome(seed=seed)
        self.energy = 100.0
        self.max_ttl = 4
        self.pos = None
        self.last_pos = None
        self.has_key = False
        self.door_open = False
        self.concepts = {}
        self._history = []
        self._step_count = 0


    def step(self, sensory_events, env, invariant_deriver):
        self._step_count += 1

        n_nodes = len(self.genome.nodes) + len(self.concepts)
        self.energy -= n_nodes * 0.05


        active = set(sensory_events.keys())
        for _ in range(self.max_ttl):
            active = self._propagate(active)
            if not active:
                break

        action = self._decode(active, sensory_events)
        reward = env.apply(action)

        self.last_pos = tuple(self.pos) if self.pos is not None else None
        self.pos = tuple(env.agent_pos)
        self.has_key = env.has_key
        self.door_open = env.door_open

        ok, violated = invariant_deriver.validate(self)
        if not ok:
            reward -= 10.0

        self._update_plasticity(sensory_events, action, reward)
        self._history.append(sorted(active))
        if len(self._history) > 200:
            self._history.pop(0)

        return action, reward

    def _propagate(self, active):
        next_active = set()
        for iid, w in self.genome.edges.items():
            src = self._iid_src(iid)
            dst = self._iid_dst(iid)
            if src in active and abs(w) > 0.1:
                next_active.add(dst)
        return next_active

    def _decode(self, active, sensory):
        for a in ["act_forward", "act_turn_left", "act_turn_right",
                  "act_push", "act_use"]:
            if a in active:
                return a.replace("act_", "")
        return "turn_left"

    def _update_plasticity(self, sensory, action, reward):
        action_node = f"act_{action}"
        for s in sensory:
            iid = InnovationTracker.get(s, action_node)
            old = self.genome.edges.get(iid, 0.0)
            self.genome.edges[iid] = old + 0.1 * reward

    @staticmethod
    def _iid_src(iid):
        for (s, d), i in InnovationTracker._map.items():
            if i == iid:
                return s
        return "unknown"

    @staticmethod
    def _iid_dst(iid):
        for (s, d), i in InnovationTracker._map.items():
            if i == iid:
                return d
        return "unknown"