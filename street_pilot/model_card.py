"""Score the app model on data/test and write web/model_info.json (numbers shown in the web app).

usage: python street_pilot/model_card.py
"""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from street_pilot.train import StreetClassifier, open_photo  # noqa: E402

CHECKPOINT = ROOT / "street_pilot" / "resnet18_street_final.pt"
DATA = ROOT / "data"
OUT = ROOT / "web" / "model_info.json"
# Confidence bands for "how often is the model right when it is this sure?".
BANDS = [(0.95, 1.01, "95% 이상"), (0.80, 0.95, "80~95%"), (0.65, 0.80, "65~80%"), (0.50, 0.65, "65% 미만")]
# Improvement steps (online test, 200 photos): results/결과요약.md, experiments 1, 3, 4 (3-seed means) and the app model.
STEPS = [
    {"label": "실험 1 · 모델 비교", "detail": "ResNet-18 파인튜닝, 학습 327장씩", "acc": 0.668},
    {"label": "실험 3 · 데이터 2배", "detail": "학습 740장씩", "acc": 0.760},
    {"label": "실험 4 · 학습 방식", "detail": "320px + 학습률 스케줄 + TTA", "acc": 0.810},
    {"label": "앱 모델", "detail": "실험 4 승자, 시드 427", "acc": 0.825},
]


def count(folder):
    files = [p for p in folder.iterdir() if p.is_file()]
    own = sum(p.name.startswith("own_") for p in files)
    return {"total": len(files), "online": len(files) - own, "own": own}


def main():
    torch.set_num_threads(4)
    classifier = StreetClassifier(CHECKPOINT)
    rows = []
    for country in ("korea", "japan"):
        for path in sorted((DATA / "test" / country).iterdir()):
            scores = classifier.predict(open_photo(path))
            predicted = max(scores, key=scores.get)
            rows.append({"country": country, "own": path.name.startswith("own_"),
                         "confidence": scores[predicted], "correct": predicted == country})
            print(f"\r{len(rows)} photos", end="", flush=True)
    print()

    def acc(subset):
        return {"n": len(subset), "correct": sum(r["correct"] for r in subset),
                "acc": sum(r["correct"] for r in subset) / len(subset)}

    info = {
        "model": {"name": "ResNet-18 파인튜닝", "pretrained": "ImageNet", "image_size": 320,
                  "resize_size": classifier.transform.resize_size[0], "tta": classifier.tta},
        "train": {c: count(DATA / "train" / c) for c in ("korea", "japan")},
        "test": {c: count(DATA / "test" / c) for c in ("korea", "japan")},
        "accuracy": {
            "all": acc(rows),
            "korea": acc([r for r in rows if r["country"] == "korea"]),
            "japan": acc([r for r in rows if r["country"] == "japan"]),
            "online": acc([r for r in rows if not r["own"]]),
            "own": acc([r for r in rows if r["own"]]),
        },
        "bands": [{"label": label, "min": lo, "max": min(hi, 1.0), **acc([r for r in rows if lo <= r["confidence"] < hi])}
                  for lo, hi, label in BANDS],
        "steps": STEPS,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info["accuracy"], ensure_ascii=False))
    print(json.dumps(info["bands"], ensure_ascii=False))


if __name__ == "__main__":
    main()
