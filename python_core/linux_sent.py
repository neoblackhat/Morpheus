import re
import subprocess
from morpheus_bridge import NativeBioAgent

ACTIONS = [
    "normal_routine",
    "warning_spike",
    "critical_alert",
]

RE_HEX = re.compile(r"0x[0-9a-fA-F]+")
RE_IP  = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
RE_NUM = re.compile(r"\b\d+\b")

def sanitize_log_line(line: str) -> str:
    parts = line.strip().split(maxsplit=3)
    msg = parts[3] if len(parts) == 4 else line.strip()

    msg = RE_HEX.sub("HEX", msg)
    msg = RE_IP.sub("IP_ADDR", msg)
    msg = RE_NUM.sub("NUM", msg)
    tokens = re.findall(r"[a-zA-Z0-9_.-]+", msg.lower())
    return "|".join(tokens[:16])

def run_linux_sentinel():
    try:
        brain = NativeBioAgent.load("../linux_sentinel.mrph", actions=ACTIONS, self_supervised=True)
        print("[OK] Загружен сохранённый профиль поведения системы из 'linux_sentinel.mrph'")
    except FileNotFoundError:
        brain = NativeBioAgent(actions=ACTIONS, seed=42, self_supervised=True)
        print("[INIT] Создан новый организм. Начинаю изучение нормального ритма Linux...")
    proc = subprocess.Popen(
        ["journalctl", "-f", "-n", "100", "--no-pager"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )

    line_count = 0
    prev_pred_acc = 0.0

    try:
        for raw_line in proc.stdout:
            clean_tokens = sanitize_log_line(raw_line)
            if not clean_tokens:
                continue

            line_count += 1
            action, _ = brain.step(clean_tokens)
            st = brain.stats()
            acc_drop = prev_pred_acc - st["pred_acc"]
            prev_pred_acc = st["pred_acc"]

            if line_count <= 80:
                brain.imitate(clean_tokens, "normal_routine", strength=1.5)
                if line_count % 20 == 0:
                    print(f"[Прогрев {line_count}/80] Точность прогноза фона: {st['pred_acc']}%")
                continue

            if acc_drop > 1.2:
                print(
                    f"\n[!] АНОМАЛИЯ (такт {line_count} | PredAcc: {st['pred_acc']}% | падение: -{acc_drop:.1f}%)\n"
                    f"    Сырой лог: {raw_line.strip()[:120]}\n"
                    f"    Токены:    {clean_tokens[:100]}"
                )
            else:
                if line_count % 3 == 0:
                    brain.imitate(clean_tokens, "normal_routine", strength=0.4)

            if line_count % 500 == 0:
                brain.sleep()
                brain.save("linux_sentinel.mrph")
                print(
                    f"[Статус {line_count} логов] Энергия: {st['energy']} | Прогноз: {st['pred_acc']}% | "
                    f"L1: {st['l1_hits']} | Myelin: {st['myelin_hits']} | RAM: {st['ram_sys2_hits']}"
                )

    except KeyboardInterrupt:
        print("\n[STOP] Остановка. Сон и сохранение опыта на диск...")
        brain.sleep()
        brain.save("linux_sentinel.mrph")
        proc.terminate()

if __name__ == "__main__":
    run_linux_sentinel()
