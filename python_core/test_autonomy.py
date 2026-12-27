if __name__ == "__main__":

    import ctypes
    import os

    lib_name = "./morpheus.dll" if os.name == "nt" else "../libmorpheus.so"
    lib = ctypes.CDLL(lib_name)

    SensorArray = ctypes.c_uint64 * 4

    lib.core_encode_raw.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
    lib.core_create.argtypes = [ctypes.c_uint8, ctypes.c_uint32]
    lib.core_create.restype = ctypes.c_void_p
    lib.core_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.core_save.restype = ctypes.c_bool
    lib.core_load.argtypes = [ctypes.c_char_p]
    lib.core_load.restype = ctypes.c_void_p

    lib.population_step_omp.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_bool,
    ]
    lib.population_evolve.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.core_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]


    POP_SIZE = 16
    PopArray = ctypes.c_void_p * POP_SIZE
    pop = PopArray(*[lib.core_create(8, 100 + i) for i in range(POP_SIZE)])
    actions_out = (ctypes.c_uint8 * POP_SIZE)()


    stream_patterns = [
        b"INFO: auth user=admin status=ok",
        b"INFO: read db_block=42 latency=2ms",
        b"INFO: cache hit key=session_99",
        b"WARN: high memory pressure 88%",
        b"ERR: connection timeout retry=1",
        b"INFO: recovery complete status=ok",
    ]

    sensors = SensorArray()

    for step in range(1, 4001):
        if step % 500 == 0:
            raw_bytes = b"CRITICAL: KERNEL PANIC SECTOR 0xFF"
        else:
            raw_bytes = stream_patterns[step % len(stream_patterns)]
        lib.core_encode_raw(raw_bytes, len(raw_bytes), sensors)
        lib.population_step_omp(pop, POP_SIZE, sensors, actions_out, True)

        if step % 500 == 0:
            lib.population_evolve(pop, POP_SIZE)
            en, acc = ctypes.c_float(), ctypes.c_float()
            l1, my, s2, bab = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
            lib.core_stats(pop[0], ctypes.byref(en), ctypes.byref(acc), ctypes.byref(l1), ctypes.byref(my), ctypes.byref(s2), ctypes.byref(bab))
            print(
                f"Step {step:4d} | PredAcc: {acc.value*100:5.1f}% | En: {en.value:6.1f} | "
                f"L1: {l1.value:4d} | Myelin: {my.value:4d} | RAM(Sys2): {s2.value:4d}"
            )

    if lib.core_save(pop[0], b"morpheus_brain.mrph"):
        print("Мозг успешно сохранен в morpheus_brain.mrph")
