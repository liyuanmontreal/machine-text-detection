from datasets import load_dataset
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_human_and_machine_texts_turingbench():
    print("🔹 Loading TuringBench dataset ...")
    ds = load_dataset("turingbench/turingbench", split="train")
    print("✅ Columns:", ds.column_names)
    print("✅ Example:", ds[0])

    # 文本字段为 'Generation'，标签为 'label'
    text_field = "Generation"
    label_field = "label"

    human = []
    machine = []

    for x in ds:
        label_value = str(x[label_field]).lower().strip()
        text_value = x.get(text_field, "").strip()
        if not text_value:
            continue

        if label_value == "human":
            human.append(text_value)
        else:
            machine.append(text_value)

    print(f"✅ Loaded {len(human)} human and {len(machine)} machine samples.")
    if len(human) == 0 or len(machine) == 0:
        raise ValueError("❌ No samples found — please verify dataset structure.")

    return human[:1000], machine[:1000]


def build_dataset(human_texts, machine_texts, domain="turingbench"):
    data = []
    for t in human_texts:
        data.append({"text": t.strip(), "label": 0, "domain": domain})
    for t in machine_texts:
        data.append({"text": t.strip(), "label": 1, "domain": domain})
    return data


def main():
    human, machine = load_human_and_machine_texts_turingbench()
    data = build_dataset(human, machine)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train, test = train_test_split(data, test_size=0.2, random_state=42)

    with open("data/processed/turing_train.jsonl", "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\\n")
    with open("data/processed/turing_test.jsonl", "w", encoding="utf-8") as f:
        for ex in test:
            f.write(json.dumps(ex, ensure_ascii=False) + "\\n")

    print(f"✅ Saved {len(train)} train and {len(test)} test samples.")


if __name__ == "__main__":
    main()
