import ctypes
import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

DEFAULT_ACTIONS = [
    "forward",
    "turn_left",
    "turn_right",
    "push",
    "use",
]

SensorArray = ctypes.c_uint64 * 16


def _load_c_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    if lib_path is None:
        ext = "morpheus.dll" if os.name == "nt" else "../libmorpheus.so"
        lib_path = str(Path(__file__).parent / ext)

    lib = ctypes.CDLL(lib_path)
    lib.core_imitate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint8, ctypes.c_float]
    lib.core_imitate.restype = None
    lib.core_sleep.argtypes = [ctypes.c_void_p]
    lib.core_sleep.restype = None
    lib.core_set_curiosity.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    lib.core_set_curiosity.restype = None

    lib.core_encode_raw.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
    lib.core_encode_raw.restype = None

    lib.core_create.argtypes = [ctypes.c_uint8, ctypes.c_uint32]
    lib.core_create.restype = ctypes.c_void_p

    lib.core_destroy.argtypes = [ctypes.c_void_p]
    lib.core_destroy.restype = None

    lib.core_inherit.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.core_inherit.restype = None

    lib.core_feedback.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.core_feedback.restype = None

    lib.core_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_bool]
    lib.core_step.restype = ctypes.c_uint8

    lib.core_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.core_save.restype = ctypes.c_bool

    lib.core_load.argtypes = [ctypes.c_char_p]
    lib.core_load.restype = ctypes.c_void_p

    lib.core_export_dna.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.core_export_dna.restype = ctypes.c_bool

    lib.core_spawn_from_dna.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.core_spawn_from_dna.restype = ctypes.c_void_p

    lib.core_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.core_stats.restype = None

    lib.population_step_omp.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_bool,
    ]
    lib.population_step_omp.restype = None

    lib.population_evolve.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.population_evolve.restype = None

    return lib


class NativeBioAgent:
    """
    Wrapper around the C MorpheusCore engine.
    Supports both individual lifetime learning and DNA-based spawning.
    """

    def __init__(
        self,
        actions: Optional[List[str]] = None,
        seed: int = 42,
        self_supervised: bool = True,
        lib: Optional[ctypes.CDLL] = None,
        _raw_ptr: Optional[int] = None,
    ):
        self._lib = lib or _load_c_lib()
        self.actions = actions or list(DEFAULT_ACTIONS)
        self.self_supervised = self_supervised
        self._sensors_buf = SensorArray()

        if _raw_ptr is not None:
            self._ptr = _raw_ptr
        else:
            self._ptr = self._lib.core_create(len(self.actions), seed)

        self.pos = None
        self.last_pos = None
        self.has_key = False
        self.door_open = False
        self.max_ttl = 4
        self._step_count = 0

    def __del__(self):
        if getattr(self, "_ptr", None) and getattr(self, "_lib", None):
            self._lib.core_destroy(self._ptr)
            self._ptr = None

    def encode(self, data: Union[bytes, str, Dict[str, Any]]) -> SensorArray:
        if isinstance(data, bytes):
            raw = data
        elif isinstance(data, str):
            raw = data.encode("utf-8")
        elif isinstance(data, dict):
            items = []
            for k, v in sorted(data.items()):
                if not v:
                    continue
                if k == "energy":
                    if v < 25.0:
                        items.append("energy:low")
                    continue
                if isinstance(v, float):
                    v = round(v * 4) / 4.0
                items.append(f"{k}:{v}")
            raw = "|".join(items).encode("utf-8")


        self._lib.core_encode_raw(raw, len(raw), self._sensors_buf)
        return self._sensors_buf

    def step(self, sensory_events: Union[Dict[str, Any], bytes, str], env=None, invariant_deriver=None):
        self._step_count += 1
        sensors = self.encode(sensory_events)
        act_idx = self._lib.core_step(self._ptr, sensors, self.self_supervised)
        action = self.actions[act_idx % len(self.actions)]

        if env is None:
            return action, 0.0

        reward = env.apply(action)

        self.last_pos = tuple(self.pos) if self.pos is not None else None
        self.pos = tuple(env.agent_pos)
        self.has_key = env.has_key
        self.door_open = env.door_open

        if invariant_deriver is not None:
            ok, violated = invariant_deriver.validate(self)
            if not ok:
                reward -= 10.0

        if reward != 0.0:
            self._lib.core_feedback(self._ptr, float(reward))

        return action, reward

    def feedback(self, delta_energy: float) -> None:
        self._lib.core_feedback(self._ptr, float(delta_energy))

    def inherit_from(self, parent_agent: "NativeBioAgent") -> None:
        if parent_agent is not None and getattr(parent_agent, "_ptr", None):
            self._lib.core_inherit(self._ptr, parent_agent._ptr)

    @property
    def energy(self) -> float:
        return self.stats()["energy"]

    def stats(self) -> Dict[str, Any]:
        en, acc = ctypes.c_float(), ctypes.c_float()
        l1, my, s2, bab = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        self._lib.core_stats(
            self._ptr,
            ctypes.byref(en),
            ctypes.byref(acc),
            ctypes.byref(l1),
            ctypes.byref(my),
            ctypes.byref(s2),
            ctypes.byref(bab),
        )
        return {
            "energy": round(en.value, 2),
            "pred_acc": round(acc.value * 100.0, 1),
            "l1_hits": l1.value,
            "myelin_hits": my.value,
            "ram_sys2_hits": s2.value,
            "babble_hits": bab.value,
        }

    def save(self, filepath: str) -> bool:
        return self._lib.core_save(self._ptr, filepath.encode("utf-8"))

    @classmethod
    def load(cls, filepath: str, actions: Optional[List[str]] = None, self_supervised: bool = True) -> "NativeBioAgent":
        lib = _load_c_lib()
        ptr = lib.core_load(filepath.encode("utf-8"))
        if not ptr:
            raise FileNotFoundError(f"Failed to load brain file: {filepath}")
        return cls(actions=actions, self_supervised=self_supervised, lib=lib, _raw_ptr=ptr)

    def export_dna(self, dna_path: str) -> bool:
        """Extracts compressed innate instincts and top myelin chains into a portable .dna file."""
        return self._lib.core_export_dna(self._ptr, dna_path.encode("utf-8"))

    @classmethod
    def spawn_from_dna(
        cls,
        dna_path: str,
        actions: Optional[List[str]] = None,
        seed: int = 42,
        self_supervised: bool = True,
    ) -> "NativeBioAgent":
        """Spawns a new organism on any CPU pre-equipped with the species' innate DNA."""
        lib = _load_c_lib()
        ptr = lib.core_spawn_from_dna(dna_path.encode("utf-8"), seed)
        if not ptr:
            raise FileNotFoundError(f"Failed to spawn from DNA file: {dna_path}")
        return cls(actions=actions, seed=seed, self_supervised=self_supervised, lib=lib, _raw_ptr=ptr)

    def imitate(
        self,
        sensory_events: Union[Dict[str, Any], bytes, str],
        target_action: Union[str, int],
        strength: float = 2.0,
    ) -> None:
        """
        Mirror-neuron learning: directly associates current context with an observed target action/character
        without blind random trial-and-error.
        """
        if isinstance(target_action, str):
            if target_action not in self.actions:
                return
            act_idx = self.actions.index(target_action)
        else:
            act_idx = int(target_action)

        sensors = self.encode(sensory_events)
        self._lib.core_imitate(self._ptr, sensors, act_idx, float(strength))

    def set_curiosity(self, rate: int) -> None:
        """Sets exploration/babbling percentage (0 = pure deterministic recall, 8 = default)."""
        self._lib.core_set_curiosity(self._ptr, max(0, min(100, int(rate))))

    def sleep(self) -> None:
        """Triggers offline memory consolidation, collapsing RAM episodes into protected L1/L2 weights."""
        self._lib.core_sleep(self._ptr)


class NativePopulation:
    """
    Parallel population of organisms running across all CPU cores via OpenMP.
    """

    def __init__(self, pop_size: int = 32, actions: Optional[List[str]] = None, seed: int = 42):
        self._lib = _load_c_lib()
        self.pop_size = pop_size
        self.actions = actions or list(DEFAULT_ACTIONS)
        PopArray = ctypes.c_void_p * pop_size

        self.agents = [
            NativeBioAgent(actions=self.actions, seed=seed + i, lib=self._lib)
            for i in range(pop_size)
        ]
        self._ptrs = PopArray(*[ag._ptr for ag in self.agents])
        self._actions_out = (ctypes.c_uint8 * pop_size)()
        self._sensors_buf = SensorArray()

    def step_shared_stream(self, data: Union[bytes, str, Dict[str, Any]], self_supervised: bool = True) -> List[str]:
        if isinstance(data, dict):
            items = []
            for k, v in sorted(data.items()):
                if not v:
                    continue
                if isinstance(v, float):
                    v = round(v * 4) / 4.0
                items.append(f"{k}:{v}")
            raw = "|".join(items).encode("utf-8")
        elif isinstance(data, str):
            raw = data.encode("utf-8")
        else:
            raw = data

        self._lib.core_encode_raw(raw, len(raw), self._sensors_buf)
        self._lib.population_step_omp(
            self._ptrs,
            self.pop_size,
            self._sensors_buf,
            self._actions_out,
            self_supervised,
        )
        return [self.actions[self._actions_out[i] % len(self.actions)] for i in range(self.pop_size)]

    def evolve(self) -> Dict[str, Any]:
        self._lib.population_evolve(self._ptrs, self.pop_size)
        best = max(self.agents, key=lambda a: a.energy)
        return best.stats()

    def export_champion_dna(self, dna_path: str) -> bool:
        champion = max(self.agents, key=lambda a: a.energy)
        return champion.export_dna(dna_path)



