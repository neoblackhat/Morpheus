import ctypes
import struct

SENSOR_WORDS = 4
L2_SLOTS = 128
MYELIN_SLOTS = 32
MAX_ACTIONS = 32
TRACE_LEN = 8
MAX_CHAIN_LEN = 4
MAGIC_HEADER = 0x4D525048  # "MRPH"


# Exact mirror of C structures for direct memory mapping
class SensorVec(ctypes.Structure):
    _fields_ = [("bits", ctypes.c_uint64 * SENSOR_WORDS)]


class Episode(ctypes.Structure):
    _fields_ = [
        ("pattern", SensorVec),
        ("action", ctypes.c_uint8),
        ("value", ctypes.c_int16),
        ("hits", ctypes.c_uint32),
    ]


class MyelinChain(ctypes.Structure):
    _fields_ = [
        ("trigger", SensorVec),
        ("actions", ctypes.c_uint8 * MAX_CHAIN_LEN),
        ("len", ctypes.c_uint8),
        ("value", ctypes.c_int16),
        ("hits", ctypes.c_uint16),
    ]


class TraceStep(ctypes.Structure):
    _fields_ = [
        ("sensors", SensorVec),
        ("action", ctypes.c_uint8),
    ]


class MorpheusCoreStruct(ctypes.Structure):
    _fields_ = [
        ("curiosity_rate", ctypes.c_uint8),
        ("homeostasis_decay", ctypes.c_uint8),
        ("surprise_thresh", ctypes.c_int16),
        ("energy", ctypes.c_float),
        ("prev_energy", ctypes.c_float),
        ("lifetime_fitness", ctypes.c_float),
        ("rng_state", ctypes.c_uint32),
        ("tick_count", ctypes.c_uint32),
        ("ticks_since_reward", ctypes.c_uint32),
        ("boredom", ctypes.c_uint16),
        ("surprise", ctypes.c_uint16),
        ("last_sensors", SensorVec),
        ("predicted_next", SensorVec),
        ("last_action", ctypes.c_uint8),
        ("num_actions", ctypes.c_uint8),
        ("l1_weights", (ctypes.c_int16 * 256) * MAX_ACTIONS),
        ("pred_weights", (ctypes.c_int8 * 256) * 256),
        ("myelin", MyelinChain * MYELIN_SLOTS),
        ("active_chain_idx", ctypes.c_int8),
        ("active_chain_step", ctypes.c_uint8),
        ("trace", TraceStep * TRACE_LEN),
        ("trace_head", ctypes.c_uint8),
        ("l1_hits", ctypes.c_uint64),
        ("myelin_hits", ctypes.c_uint64),
        ("sys2_ram_hits", ctypes.c_uint64),
        ("babble_hits", ctypes.c_uint64),
        ("avg_prediction_acc", ctypes.c_float),
        ("l2_cache", Episode * L2_SLOTS),
        ("ram_archive", ctypes.c_void_p),
        ("ram_count", ctypes.c_uint32),
    ]


def inspect_mrph(filepath: str):
    with open(filepath, "rb") as f:
        magic_bytes = f.read(4)
        if len(magic_bytes) < 4:
            print("File is corrupted or empty.")
            return
        magic = struct.unpack("<I", magic_bytes)[0]
        if magic != MAGIC_HEADER:
            print(f"Invalid file signature: {hex(magic)}")
            return

        core_size = ctypes.sizeof(MorpheusCoreStruct)
        core_data = f.read(core_size)
        core = MorpheusCoreStruct.from_buffer_copy(core_data)

        # Read the long-term memory episode array from the tail of the file
        ram_episodes = []
        ep_size = ctypes.sizeof(Episode)
        for _ in range(core.ram_count):
            ep_bytes = f.read(ep_size)
            if len(ep_bytes) == ep_size:
                ram_episodes.append(Episode.from_buffer_copy(ep_bytes))

    print(f"=== BRAIN FILE ANALYSIS: {filepath} ===")
    print(f"Ticks lived:         {core.tick_count}")
    print(f"Current energy:      {core.energy:.2f}")
    print(f"Prediction accuracy: {core.avg_prediction_acc * 100:.1f}%")
    print(f"Curiosity (gene):    {core.curiosity_rate}%")
    print(f"L1 triggers:         {core.l1_hits}")
    print(f"Myelin triggers:     {core.myelin_hits}")
    print(f"RAM lookups:         {core.sys2_ram_hits} (archived episodes: {core.ram_count})")

    print("\n--- Top-5 Myelinated Chains (Myelin) ---")
    active_chains = [c for c in core.myelin if c.hits > 0]
    active_chains.sort(key=lambda c: -c.hits)
    for i, ch in enumerate(active_chains[:5]):
        seq = list(ch.actions[:ch.len])
        print(f"  #{i+1}: actions {seq} | hits: {ch.hits} | value: {ch.value}")

    print("\n--- Top-5 Long-Term Memories (RAM) ---")
    ram_episodes.sort(key=lambda e: -abs(e.value))
    for i, ep in enumerate(ram_episodes[:5]):
        kind = "REWARD" if ep.value > 0 else "INHIBITION/PAIN"
        print(f"  #{i+1} [{kind}]: action={ep.action} | value={ep.value} | hits={ep.hits}")


if __name__ == "__main__":
    inspect_mrph("../morpheus_brain.mrph")
