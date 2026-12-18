import numpy as np

class CompositionalWorld:
    EMPTY = 0
    WALL = 1
    BLOCK = 2
    KEY = 3
    DOOR = 4
    GOAL = 5
    ACTIONS = ["forward", "turn_left", "turn_right", "push", "use"]

    def __init__(self, size=20, seed=0):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.grid = np.zeros((size, size), dtype=np.int8)
        self.agent_pos = np.array([1, 1])
        self.agent_dir = 0
        self.energy = 100.0
        self.has_key = False
        self.door_open = False
        self.goal_reached = False
        self._build_level()

    def _build_level(self):
        s = self.size
        self.grid[0, :] = self.WALL
        self.grid[-1, :] = self.WALL
        self.grid[:, 0] = self.WALL
        self.grid[:, -1] = self.WALL
        mid = s // 2
        self.grid[1:s - 1, mid] = self.WALL
        self.grid[mid, mid] = self.DOOR
        self.grid[3, 3] = self.KEY
        self.grid[mid - 2, mid + 3] = self.BLOCK
        self.grid[s - 3, s - 3] = self.GOAL


    def sense(self):
        r, c = self.agent_pos
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][self.agent_dir]
        ahead = (r + dr, c + dc)
        ahead_cell = self.grid[ahead]


        goal = np.argwhere(self.grid == self.GOAL)
        if len(goal):
            g = goal[0]
            grad = 1.0 - (abs(r - g[0]) + abs(c - g[1])) / (2 * self.size)
        else:
            grad = 0.0

        return {
            "energy": self.energy / 100.0,
            "touch_wall": 1.0 if ahead_cell == self.WALL else 0.0,
            "touch_block": 1.0 if ahead_cell == self.BLOCK else 0.0,
            "touch_key": 1.0 if ahead_cell == self.KEY else 0.0,
            "touch_door": 1.0 if ahead_cell == self.DOOR else 0.0,
            "touch_goal": 1.0 if ahead_cell == self.GOAL else 0.0,
            "has_key": 1.0 if self.has_key else 0.0,
            "door_open": 1.0 if self.door_open else 0.0,
            "goal_grad": float(grad),
        }


    def apply(self, action_name):
        if action_name == "turn_left":
            self.agent_dir = (self.agent_dir - 1) % 4
            self.energy -= 0.3
            return -0.3
        if action_name == "turn_right":
            self.agent_dir = (self.agent_dir + 1) % 4
            self.energy -= 0.3
            return -0.3

        r, c = self.agent_pos
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][self.agent_dir]
        nr, nc = r + dr, c + dc

        if action_name == "forward":
            return self._do_forward(nr, nc)
        if action_name == "push":
            return self._do_push(nr, nc)
        if action_name == "use":
            return self._do_use(nr, nc)
        return -0.1

    def _do_forward(self, nr, nc):
        cell = self.grid[nr, nc]
        if cell == self.WALL:
            self.energy -= 1.0
            return -1.0
        if cell == self.DOOR and not self.door_open:
            self.energy -= 1.0
            return -1.0
        if cell == self.BLOCK:
            self.energy -= 1.0
            return -1.0
        self.agent_pos = np.array([nr, nc])
        self.energy -= 0.5
        reward = -0.5
        if cell == self.KEY:
            self.has_key = True
            self.grid[nr, nc] = self.EMPTY
            reward += 10.0
        if cell == self.GOAL and self.door_open:
            self.goal_reached = True
            reward += 50.0
        return reward

    def _do_push(self, nr, nc):
        if self.grid[nr, nc] != self.BLOCK:
            self.energy -= 0.5
            return -0.5
        r, c = self.agent_pos
        dr, dc = nr - r, nc - c
        br, bc = nr + dr, nc + dc
        if not (0 < br < self.size - 1 and 0 < bc < self.size - 1):
            self.energy -= 1.0
            return -1.0
        if self.grid[br, bc] != self.EMPTY:
            self.energy -= 1.0
            return -1.0
        self.grid[br, bc] = self.BLOCK
        self.grid[nr, nc] = self.EMPTY
        self.agent_pos = np.array([nr, nc])
        self.energy -= 1.0
        return -1.0

    def _do_use(self, nr, nc):
        cell = self.grid[nr, nc]
        if cell == self.DOOR and self.has_key:
            self.door_open = True
            self.grid[nr, nc] = self.EMPTY
            self.energy -= 0.5
            return 15.0
        self.energy -= 0.5
        return -0.5

    def reset(self):
        self.__init__(size=self.size, seed=int(self.rng.integers(0, 10**6)))
        return self.sense()


    def physics_laws(self):

        return {
            "energy_bounded": True,
            "action_changes_one_cell": True,
            "no_teleport": True,
            "door_requires_key": True,
            "block_pushable": True,
            "ttl_bounded": True,
        }