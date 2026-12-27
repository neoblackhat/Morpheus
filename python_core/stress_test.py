if __name__ == "__main__":


    import random
    from python_core.morpheus_bridge import NativeBioAgent
    ACTIONS = [
        "step_1", "step # 2. Размножение элиты с мутацией и наследованием C-памяти (Эффект Болдуина)_2", "step_3",
        "mode_alpha", "mode_beta",
        "emergency_reset",
        "bg_heartbeat",
        "idle",
    ]

    agent = NativeBioAgent(actions=ACTIONS, seed=2026, self_supervised=True)
    protocol_step = 0
    context_mode = "ALPHA"
    ticks_since_heartbeat = 0

    stats = {
        "chains_completed": 0,
        "anomalies_caught": 0,
        "anomalies_missed": 0,
        "heartbeats_ok": 0,
    }

    for tick in range(1, 30001):
        if tick % 1500 == 0:
            context_mode = "BETA" if context_mode == "ALPHA" else "ALPHA"

        ticks_since_heartbeat += 1
        is_anomaly = (tick % 250 == 0)
        need_heartbeat = (ticks_since_heartbeat >= 15)
        noise_token = f"noise_{random.randint(0, 9999)}"
        raw_stream = (
            f"ctx:{context_mode}|"
            f"proto:{protocol_step}|"
            f"anomaly:{int(is_anomaly)}|"
            f"hb_due:{int(need_heartbeat)}|"
            f"{noise_token}"
        )
        action, _ = agent.step(raw_stream)
        reward = 0.0
        if is_anomaly:
            if action == "emergency_reset":
                reward += 8.0
                stats["anomalies_caught"] += 1
            else:
                reward -= 6.0
                stats["anomalies_missed"] += 1
        elif need_heartbeat and action == "bg_heartbeat":
            reward += 1.5
            ticks_since_heartbeat = 0
            stats["heartbeats_ok"] += 1
        elif action == "bg_heartbeat" and not need_heartbeat:
            reward -= 0.5
        else:
            if context_mode == "ALPHA":
                expected = ["step_1", "step_2", "step_3"][protocol_step]
            else:
                expected = ["step_3", "step_2", "step_1"][protocol_step]

            if action == expected:
                reward += 1.0
                protocol_step += 1
                if protocol_step == 3:
                    reward += 5.0
                    stats["chains_completed"] += 1
                    protocol_step = 0
            else:
                reward -= 0.4
                protocol_step = 0

        agent.feedback(reward)

        if tick % 3000 == 0:
            s = agent.stats()
            print(
                f"Tick {tick:5d} [{context_mode:5s}] | En: {s['energy']:6.1f} | Pred: {s['pred_acc']:4.1f}% | "
                f"Chains: {stats['chains_completed']:3d} | Anom: {stats['anomalies_caught']}/{stats['anomalies_caught']+stats['anomalies_missed']} | "
                f"HB: {stats['heartbeats_ok']:3d} | L1: {s['l1_hits']:5d} | Myelin: {s['myelin_hits']:4d} | RAM: {s['ram_sys2_hits']:4d}"
            )
