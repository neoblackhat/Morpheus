if __name__ == "__main__":
    from morpheus_bridge import NativeBioAgent

    ACTIONS = ["step_1", "step_2", "step_3", "mode_alpha", "mode_beta", "emergency_reset", "bg_heartbeat", "idle"]

    organism = NativeBioAgent.spawn_from_dna("species.dna", actions=ACTIONS, seed=999)
    print("At birth (from DNA):", organism.stats())

    for tick in range(1, 2001):
        raw = f"ctx:ALPHA|proto:{tick % 3}|anomaly:{int(tick % 100 == 0)}|hb_due:{int(tick % 15 == 0)}"
        action, _ = organism.step(raw)

        if tick % 100 == 0:
            organism.feedback(10.0 if action == "emergency_reset" else -5.0)

    print("After 2000 ticks:", organism.stats())
    organism.save("local_memory.mrph")
