import re
import time
from pathlib import Path
from python_core.morpheus_bridge import NativeBioAgent

ALPHABET = list(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.,!?-:;()«»\"\n")
char_to_idx = {ch: i for i, ch in enumerate(ALPHABET)}

STOP_WORDS = {
    "а", "и", "в", "на", "с", "о", "у", "к", "по", "что", "как", "ли", "же",
    "не", "но", "да", "за", "из", "от", "до", "для", "он", "она", "они", "мы",
    "вы", "ты", "я", "это", "так", "все", "его", "ее", "их", "был", "была", "были"
}

def extract_keywords(text: str):
    words = re.findall(r"[а-яёa-z0-9]+", text.lower())
    return [w[:5] for w in words if len(w) >= 3 and w not in STOP_WORDS][:5]

def build_stream(topic_kw, history_chars, ans_words, curr_word):
    last_1 = history_chars[-1] if len(history_chars) >= 1 else " "
    last_2 = "".join(history_chars[-2:]) if len(history_chars) >= 2 else "  "
    last_3 = "".join(history_chars[-3:]) if len(history_chars) >= 3 else "   "
    a_last = ans_words[-1][:4] if ans_words else "start"
    wb = int(last_1 == " ")

    kw_tokens = "|".join(f"qw:{w}" for w in topic_kw)
    return (
        f"{kw_tokens}|c1:{last_1}|c2:{last_2}|c3:{last_3}|"
        f"aw:{a_last}|wb:{wb}|cl:{len(curr_word)}"
    )


def learn_chapter(brain: NativeBioAgent, text: str, chapter_name: str, epochs: int = 12):
    clean_text = re.sub(r"\s+", " ", text.lower())
    sentences = [s.strip() + "\n" for s in re.split(r"(?<=[.!?])\s+", clean_text) if len(s.strip()) > 8]

    print(f"\n=== Чтение: '{chapter_name}' ({len(sentences)} предложений) ===")
    t0 = time.perf_counter()
    chars_processed = 0

    for ep in range(1, epochs + 1):
        for sent in sentences:
            topic_kw = extract_keywords(sent)
            history = ["\n", "\n", ">"]
            ans_words = []
            curr_word = ""

            for ch in sent:
                if ch not in char_to_idx:
                    continue
                stream = build_stream(topic_kw, history, ans_words, curr_word)
                brain.imitate(stream, ch, strength=3.5)

                history.append(ch)
                if ch.isalnum():
                    curr_word += ch
                elif curr_word:
                    ans_words.append(curr_word)
                    curr_word = ""
                chars_processed += 1
    brain.sleep()

    dt = time.perf_counter() - t0
    st = brain.stats()
    print(f"[Готово] Прочитано {chars_processed} симв. за {dt:.3f} сек ({int(chars_processed/dt)} симв/сек)")
    print(f"[После сна] Память очищена, инварианты закреплены. Статистика: {st}")


def ask_brain(brain: NativeBioAgent, query: str) -> str:
    brain.set_curiosity(0)
    topic_kw = extract_keywords(query)
    history = ["\n", "\n", ">"]
    ans_words = []
    curr_word = ""
    generated = ""

    for _ in range(100):
        stream = build_stream(topic_kw, history, ans_words, curr_word)
        ch, _ = brain.step(stream)

        generated += ch
        history.append(ch)
        if len(generated) >= 6 and generated[-3:] == generated[-6:-3]:
            generated = generated[:-3].rstrip() + "."
            break


        if ch.isalnum():
            curr_word += ch
        elif curr_word:
            ans_words.append(curr_word)
            curr_word = ""

        if ch == "\n":
            break

    return generated.strip()


if __name__ == "__main__":
    brain = NativeBioAgent(actions=ALPHABET, seed=42, self_supervised=False)

    chapter_1 = """
    Процессор морфеус работает без нейросетей и матриц с плавающей точкой.
    Быстрые инстинкты хранятся в кэше первого уровня.
    Во время сна гиппокамп очищается, а важные навыки блокируются от забывания.
    Для работы ядра видеокарта совсем не нужна.
    """
    chapter_2 = """
    Маленький принц жил на крошечной планете размером с дом.
    Каждое утро он прочищал три вулкана и выпалывал ростки баобабов.
    На его планете росла прекрасная капризная роза с четырьмя шипами.
    Лис научил принца, что мы в ответе за тех, кого приручили.
    """


    learn_chapter(brain, chapter_1, "Глава 1: Архитектура Морфеус", epochs=10)


    learn_chapter(brain, chapter_2, "Глава 2: Маленький принц", epochs=10)

    external_book = Path("book.txt")
    if external_book.exists():
        learn_chapter(brain, external_book.read_text(encoding="utf-8"), "Глава 3: Внешний файл book.txt", epochs=6)

    print("\n================ ЭКЗАМЕН НА НЕЗАБЫВАНИЕ ================")
    questions = [
        "как работает процессор морфеус? ",
        "что происходит во время сна? ",
        "нужна ли для работы ядра видеокарта? ",
        "где жил маленький принц? ",
        "что он делал каждое утро? ",
        "какая роза росла на планете? ",
        "чему научил лис? ",
    ]

    for q in questions:
        print(f"Q: {q}\nA: {ask_brain(brain, q)}\n")

    brain.save("lifelong_brain.mrph")
    print("[OK] Мозг с пожизненным опытом сохранён в 'lifelong_brain.mrph'")
