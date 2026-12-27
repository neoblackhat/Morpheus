if __name__ == "__main__":

    import ctypes
    import os
    import random

    lib_name = "./morpheus.dll" if os.name == "nt" else "../libmorpheus.so"
    lib = ctypes.CDLL(lib_name)

    SensorArray = ctypes.c_uint64 * 4

    lib.core_create.argtypes = [ctypes.c_uint8, ctypes.c_uint32]
    lib.core_create.restype = ctypes.c_void_p
    lib.core_destroy.argtypes = [ctypes.c_void_p]
    lib.core_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.core_step.restype = ctypes.c_uint8
    lib.core_feedback.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.core_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]


    agent = lib.core_create(6, 777)

    class ComplexWorld:
        def __init__(self):
            self.size = 8
            self.reset_entities()
            self.is_night = False
            self.step_num = 0

        def reset_entities(self):
            self.ax, self.ay = 1, 1
            self.has_key = False
            self.kx, self.ky = self._rand_pos()
            self.cx, self.cy = self._rand_pos()      # Сундук
            self.blue_x, self.blue_y = self._rand_pos()
            self.red_x, self.red_y = self._rand_pos()

        def _rand_pos(self):
            return random.randint(0, self.size - 1), random.randint(0, self.size - 1)

        def encode_256(self):
            w0, w1, w2, w3 = 0, 0, 0, 0

 # 2. Размножение элиты с мутацией и наследованием C-памяти (Эффект Болдуина)
            w0 |= (1 << (self.ay * 8 + self.ax))


            tx, ty = (self.cx, self.cy) if self.has_key else (self.kx, self.ky)
            if tx > self.ax: w1 |= (1 << 0)
            if tx < self.ax: w1 |= (1 << 1)
            if ty > self.ay: w1 |= (1 << 2)
            if ty < self.ay: w1 |= (1 << 3)
            if (self.ax, self.ay) == (tx, ty): w1 |= (1 << 4)


            if self.blue_x > self.ax: w1 |= (1 << 10)
            if self.blue_x < self.ax: w1 |= (1 << 11)
            if self.blue_y > self.ay: w1 |= (1 << 12)
            if self.blue_y < self.ay: w1 |= (1 << 13)
            if (self.ax, self.ay) == (self.blue_x, self.blue_y): w1 |= (1 << 14)


            if self.red_x > self.ax: w1 |= (1 << 20)
            if self.red_x < self.ax: w1 |= (1 << 21)
            if self.red_y > self.ay: w1 |= (1 << 22)
            if self.red_y < self.ay: w1 |= (1 << 23)
            if (self.ax, self.ay) == (self.red_x, self.red_y): w1 |= (1 << 24)


            if self.has_key:
                w2 |= 0x000000000000FFFF
            if self.is_night:
                w2 |= 0xFFFF000000000000
            else:
                w2 |= 0x0000FFFF00000000


            noise = random.getrandbits(48) << 16
            pulse = 0xFFFF if (self.step_num % 12 == 0) else 0
            w3 = noise | pulse

            return SensorArray(w0, w1, w2, w3)

        def step(self, action):
            self.step_num += 1

            if self.step_num % 2000 == 0:
                self.is_night = not self.is_night

            reward = 0.0
            event = ""


            nx, ny = self.ax, self.ay
            if action == 0: ny -= 1
            elif action == 1: ny += 1
            elif action == 2: nx -= 1
            elif action == 3: nx += 1

            if 0 <= nx < self.size and 0 <= ny < self.size:
                self.ax, self.ay = nx, ny
            else:
                reward -= 0.4


            if action == 4:
                if not self.has_key and (self.ax, self.ay) == (self.kx, self.ky):
                    self.has_key = True
                    reward += 2.0
                    event = "KEY"
                elif (self.ax, self.ay) == (self.cx, self.cy):
                    if self.has_key:
                        reward += 15.0
                        self.has_key = False
                        self.kx, self.ky = self._rand_pos()
                        self.cx, self.cy = self._rand_pos()
                        event = "CHEST"
                    else:
                        reward -= 3.0
                        event = "TRAP"


            if action == 5:
                if self.step_num % 12 == 0:
                    reward += 0.8
                    event = "SYNC"
                else:
                    reward -= 0.2


            if (self.ax, self.ay) == (self.blue_x, self.blue_y):
                reward += (-4.0 if self.is_night else 4.0)
                self.blue_x, self.blue_y = self._rand_pos()
                event = "BLUE"

            if (self.ax, self.ay) == (self.red_x, self.red_y):
                reward += (4.0 if self.is_night else -4.0)
                self.red_x, self.red_y = self._rand_pos()
                event = "RED"

            return reward, event

    world = ComplexWorld()
    stats_events = {"KEY": 0, "CHEST": 0, "TRAP": 0, "SYNC": 0}

    for step in range(1, 20001):
        sensors = world.encode_256()
        action = lib.core_step(agent, sensors)
        reward, ev = world.step(action)

        if reward != 0.0:
            lib.core_feedback(agent, reward)
        if ev in stats_events:
            stats_events[ev] += 1

        if step % 2000 == 0:
            en = ctypes.c_float()
            l1, my, s2, bab = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
            ram = ctypes.c_uint32()
            lib.core_stats(agent, ctypes.byref(en), ctypes.byref(l1), ctypes.byref(my), ctypes.byref(s2), ctypes.byref(bab), ctypes.byref(ram))
            phase = "НОЧЬ" if world.is_night else "ДЕНЬ"
            print(
                f"Step {step:5d} [{phase}] | En: {en.value:6.1f} | "
                f"Chests: {stats_events['CHEST']:2d} (Traps: {stats_events['TRAP']:2d}) | Sync: {stats_events['SYNC']:3d} | "
                f"L1: {l1.value:5d} | Myelin: {my.value:4d} | RAM(Sys2): {s2.value:4d} | Babble: {bab.value:4d}"
            )

    lib.core_destroy(agent)
