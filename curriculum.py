class MetaCurriculum:
    STAGES = [
        {"name": "instincts", "sensors": ["energy"], "actions": ["forward"]},
        {"name": "sensorimotor", "sensors": ["energy", "touch_wall", "touch_block"],
         "actions": ["forward", "turn_left", "turn_right"]},
        {"name": "key_door", "sensors": ["energy", "touch_wall", "touch_block",
                                         "touch_key", "touch_door", "has_key", "door_open"],
         "actions": ["forward", "turn_left", "turn_right", "use"]},
        {"name": "full", "sensors": ["energy", "touch_wall", "touch_block",
                                     "touch_key", "touch_door", "touch_goal",
                                     "has_key", "door_open", "goal_grad"],
         "actions": ["forward", "turn_left", "turn_right", "push", "use"]},
    ]

    def __init__(self, window=10):
        self.stage_idx = 0
        self.window = window
        self.fitness_history = []
        self.generation_in_stage = 0

    @property
    def stage(self):
        return self.STAGES[self.stage_idx]

    def record(self, best_fitness):
        self.fitness_history.append(best_fitness)
        self.generation_in_stage += 1
        if len(self.fitness_history) > self.window:
            self.fitness_history.pop(0)

    def should_advance(self):
        if self.stage_idx >= len(self.STAGES) - 1:
            return False
        if self.generation_in_stage < self.window:
            return False
        if len(self.fitness_history) < self.window:
            return False
        improvement = self.fitness_history[-1] - self.fitness_history[0]
        return abs(improvement) < 0.05 * max(abs(self.fitness_history[-1]), 1.0)

    def advance(self):
        if self.should_advance():
            self.stage_idx += 1
            self.generation_in_stage = 0
            self.fitness_history = []
            return True
        return False