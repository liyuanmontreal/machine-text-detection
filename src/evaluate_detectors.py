
import sys,os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, shutil, re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_curve, auc
from tqdm import tqdm

from src.detectors.perplexity_lm import PerplexityDetector
from src.detectors.stylistic_clf import StylisticDetector

# ======================================================
#  自动检测 + 尝试修复 JSONL/JSON 数据
# ======================================================
def auto_fix_jsonl(path="data/processed/turing_test.jsonl", limit=200):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"❌ File not found: {path}")

    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        raise ValueError(f"❌ File is empty: {path}")

    backup_path = p.with_suffix(".bak")
    shutil.copy(p, backup_path)
    print(f"📦 Backed up original file as {backup_path}")

    # Step 1: 尝试解析成 JSON array
    data = []
    if text.startswith("["):
        try:
            arr = json.loads(text)
            print(f"✅ Detected JSON array format ({len(arr)} records)")
            data = arr
        except Exception as e:
            print(f"⚠️ Failed to parse JSON array: {e}")

    # Step 2: 尝试逐行 JSONL 解析
    if not data:
        lines = re.split(r"(?:\\r?\\n)+", text)
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line or len(line) < 5:
                continue
            try:
                obj = json.loads(line)
                data.append(obj)
            except Exception:
                # 尝试补全右括号或截断
                if "{" in line and "}" not in line:
                    fix_line = line + "}"
                elif "}" in line:
                    fix_line = line[: line.rfind("}") + 1]
                else:
                    fix_line = line
                try:
                    obj = json.loads(fix_line)
                    data.append(obj)
                except Exception:
                    continue

    # Step 3: 若仍然没解析出，尝试提取 {...} 模式
    if not data:
        matches = re.findall(r"\{.*?\}", text)
        for m in matches:
            try:
                obj = json.loads(m)
                data.append(obj)
            except Exception:
                continue

    if not data:
        raise ValueError("❌ No valid JSON objects could be recovered!")

    # Step 4: 保存修复结果为标准 JSONL
    with open(p, "w", encoding="utf-8") as f:
        for d in data[:limit]:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"✅ Recovered {len(data)} records. Saved fixed JSONL to {p}")
    texts = [d.get("text") or d.get("Generation") or d.get("generation") or "" for d in data]
    labels = np.array([int(d.get("label", 0)) for d in data])
    return texts[:limit], labels[:limit]


# ======================================================
#  检测器评估
# ======================================================
def evaluate_perplexity(texts, labels, threshold=50.0):
    print("\n🔹 Evaluating Perplexity Detector ...")
    detector = PerplexityDetector("gpt2")
    preds = []
    for t in tqdm(texts, desc="Computing perplexity"):
        try:
            preds.append(detector.predict(t, threshold=threshold))
        except Exception:
            preds.append(0)
    acc = accuracy_score(labels, preds)
    print(f"✅ Perplexity Detector Accuracy: {acc:.3f}")
    return preds


def evaluate_stylistic(texts, labels):
    print("\n🔹 Evaluating Stylistic Detector ...")
    detector = StylisticDetector()
    split = len(texts) // 2
    detector.fit(texts[:split], labels[:split])
    probs = detector.predict_proba(texts[split:])
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels[split:], preds)
    print(f"✅ Stylistic Detector Accuracy: {acc:.3f}")
    fpr, tpr, _ = roc_curve(labels[split:], probs)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


# ======================================================
#  主入口
# ======================================================
def main():
    try:
        texts, labels = auto_fix_jsonl(limit=200)
    except Exception as e:
        print(f"❌ Failed to load/repair dataset: {e}")
        return

    if not texts or not labels.any():
        print("⚠️ No valid samples after repair.")
        return

    evaluate_perplexity(texts, labels)
    fpr, tpr, roc_auc = evaluate_stylistic(texts, labels)

    # 绘制 ROC

    # 保存 ROC 曲线
    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)
    fig_path = result_dir / "roc_curve.png"

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"Stylistic (AUC={roc_auc:.2f})", lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Machine Text Detection")
    plt.legend()
    plt.tight_layout()    
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"📈 ROC curve saved to: {fig_path.resolve()}")


if __name__ == "__main__":
    main()
