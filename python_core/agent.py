from genome import Genome
from morpheus_bridge import NativeBioAgent, DEFAULT_ACTIONS


class GraphAgent(NativeBioAgent):
    def __init__(self, genome=None, seed=0):
        super().__init__(actions=DEFAULT_ACTIONS, seed=seed, self_supervised=True)
        self.genome = genome if genome is not None else Genome(seed=seed)
        self.concepts = {}
        self._history = []

        # Привязываем указатель на C-мозг к геному, чтобы потомки могли его унаследовать
        self.genome._agent_ptr = self._ptr

        # Если геном пришел от родителя с накопленным C-опытом — наследуем его!
        parent_ptr = getattr(self.genome, "_parent_ptr", None)
        if parent_ptr:
            self._lib.core_inherit(self._ptr, parent_ptr)

    @property
    def energy(self) -> float:
        return self.stats()["energy"]

    @energy.setter
    def energy(self, value: float) -> None:
        current = self.stats()["energy"]
        diff = float(value) - current
        if diff != 0.0:
            self._lib.core_feedback(self._ptr, diff)

    def step(self, sensory_events, env, invariant_deriver):
        action, reward = super().step(sensory_events, env=env, invariant_deriver=invariant_deriver)

        if self.genome is not None:
            self.genome.fitness += reward

        return action, reward
