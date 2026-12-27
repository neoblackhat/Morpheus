if __name__ == "__main__":
    from python_core.morpheus_bridge import NativeBioAgent

    ALPHABET = list(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя.,!?-\n")
    char_to_idx = {ch: i for i, ch in enumerate(ALPHABET)}

    brain = NativeBioAgent(actions=ALPHABET, seed=42, self_supervised=False)
    training_pairs = [
        ("жи ши пиши ", "с буквой и.\n"),
        ("ча ща пиши ", "с буквой а.\n"),
        ("чу щу пиши ", "с буквой у.\n"),
        ("привет! ", "как дела? хорошо!\n"),
        ("кто ты? ", "я живой процессор морфеус.\n"),
        ("что ты умеешь? ", "я умею читать и писать сам.\n"),
        ("жи ши пиши ", "с буквой и.\n"),
    ]

    def build_context_stream(q_anchor, history_chars, ans_words):
        last_1 = history_chars[-1] if len(history_chars) >= 1 else " "
        last_2 = "".join(history_chars[-2:]) if len(history_chars) >= 2 else "  "
        last_3 = "".join(history_chars[-3:]) if len(history_chars) >= 3 else "   "
        a_last = ans_words[-1] if ans_words else "start"
        return f"q1:{q_anchor}|q2:{q_anchor}|c1:{last_1}|c2:{last_2}|c3:{last_3}|aw:{a_last}"

    print("=== ЭТАП 1: Обучение чтению, грамматике и удержанию контекста ===")
    for epoch in range(1, 26):
        correct_chars = 0
        total_chars = 0

        for prompt, answer in training_pairs:
            q_words = [w.strip(".,!?-") for w in prompt.split() if w.strip(".,!?-")]
            q_anchor = "_".join(q_words) if q_words else "none"

            history = list("\n\n" + prompt)
            ans_words = []
            curr_word = ""

            for target_char in answer:
                if target_char not in char_to_idx:
                    continue

                stream = build_context_stream(q_anchor, history, ans_words)

                predicted_char, _ = brain.step(stream)
                if predicted_char == target_char:
                    correct_chars += 1

                brain.imitate(stream, target_char, strength=3.5)

                history.append(target_char)
                if target_char.isalpha():
                    curr_word += target_char
                elif curr_word:
                    ans_words.append(curr_word)
                    curr_word = ""
                total_chars += 1

        if epoch % 5 == 0:
            acc = (correct_chars / total_chars) * 100
            st = brain.stats()
            print(
                f"Эпоха {epoch:2d} | Точность письма: {acc:5.1f}% | "
                f"L1: {st['l1_hits']:5d} | Myelin (слоги): {st['myelin_hits']:4d} | RAM: {st['ram_sys2_hits']:4d}"
            )

    print("\n=== ЭТАП 2: Самостоятельная генерация текста (CPU пишет сам) ===")
    brain.set_curiosity(0)

    for prompt, _ in training_pairs:
        q_words = [w.strip(".,!?-") for w in prompt.split() if w.strip(".,!?-")]
        q_anchor = "_".join(q_words) if q_words else "none"

        history = list("\n\n" + prompt)
        ans_words = []
        curr_word = ""
        generated = ""

        for _ in range(45):
            stream = build_context_stream(q_anchor, history, ans_words)
            next_char, _ = brain.step(stream)
            generated += next_char
            history.append(next_char)

            if next_char.isalpha():
                curr_word += next_char
            elif curr_word:
                ans_words.append(curr_word)
                curr_word = ""

            if next_char == "\n":
                break

        print(f"Вход:  '{prompt}'")
        print(f"Ответ: '{generated.strip()}'\n")
    brain.save("language_brain.mrph")
    brain.export_dna("language_species.dna")
    print("[OK] Мозг сохранён в 'language_brain.mrph', ДНК вида — в 'language_species.dna'")
