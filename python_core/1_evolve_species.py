if __name__ == "__main__":
    from morpheus_bridge import NativePopulation

    ACTIONS = ["step_1", "step_2", "step_3", "mode_alpha", "mode_beta", "emergency_reset", "bg_heartbeat", "idle"]

    pop = NativePopulation(pop_size=16, actions=ACTIONS, seed=42)

    for gen in range(1, 21):
        for tick in range(500):
            raw = f"ctx:ALPHA|proto:{tick % 3}|anomaly:{int(tick % 100 == 0)}|hb_due:{int(tick % 15 == 0)}"
            actions = pop.step_shared_stream(raw)

            for i, ag in enumerate(pop.agents):
                if tick % 100 == 0 and actions[i] == "emergency_reset":
                    ag.feedback(10.0)
                elif tick % 15 == 0 and actions[i] == "bg_heartbeat":
                    ag.feedback(2.0)

        best = pop.evolve()
        if gen % 5 == 0:
            print(f"Gen {gen:2d} | PredAcc: {best['pred_acc']}% | Energy: {best['energy']}")

    if pop.export_champion_dna("species.dna"):
        print("[OK] Species DNA exported to 'species.dna'")
