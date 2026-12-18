
class InvariantDeriver:
    def __init__(self, physics_laws):
        self.laws = physics_laws
        self.invariants = self._derive()

    def _derive(self):
        invs = []
        if self.laws.get("energy_bounded"):
            invs.append(self._energy_non_negative)
        if self.laws.get("action_changes_one_cell"):
            invs.append(self._no_teleport)
        if self.laws.get("door_requires_key"):
            invs.append(self._door_requires_key)
        if self.laws.get("ttl_bounded"):
            invs.append(self._ttl_bounded)
        return invs

    @staticmethod
    def _energy_non_negative(agent):
        return agent.energy >= 0.0

    @staticmethod
    def _no_teleport(agent):
        if agent.last_pos is None:
            return True
        dr = abs(agent.pos[0] - agent.last_pos[0])
        dc = abs(agent.pos[1] - agent.last_pos[1])
        return dr + dc <= 1

    @staticmethod
    def _door_requires_key(agent):
        return (not agent.door_open) or agent.has_key

    @staticmethod
    def _ttl_bounded(agent):
        return agent.max_ttl <= 8

    def validate(self, agent):
        for inv in self.invariants:
            if not inv(agent):
                return False, inv.__name__
        return True, None