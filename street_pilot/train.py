"""Train a Korean/Japanese street photo baseline with a city-held-out test."""
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
COUNTRIES = ("japan", "korea")
COUNTRY_NAMES = {"korea": "한국 거리", "japan": "일본 거리"}
BASE_CHECKPOINT = ROOT / "resnet18_street.pt"


def open_photo(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_tensor(path):
    return WEIGHTS.transforms()(open_photo(path))


class StreetClassifier:
    def __init__(self, checkpoint_path=BASE_CHECKPOINT):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.countries = checkpoint["countries"]
        self.model = resnet18(weights=None, num_classes=len(self.countries))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.transform = WEIGHTS.transforms()

    @torch.inference_mode()
    def predict(self, image):
        scores = self.model(self.transform(image).unsqueeze(0)).softmax(1)[0].tolist()
        return dict(zip(self.countries, scores, strict=True))

    def explain(self, image):
        """Return class scores and Grad-CAM over the model's input crop."""
        pixels = self.transform(image).unsqueeze(0).requires_grad_(True)
        activations = []
        hook = self.model.layer4.register_forward_hook(
            lambda _module, _input, output: activations.append(output)
        )
        try:
            logits = self.model(pixels)
        finally:
            hook.remove()
        winner = int(logits.detach().argmax(1)[0])
        activation = activations[0]
        gradient = torch.autograd.grad(logits[0, winner], activation)[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heat = (weights * activation).sum(dim=1)[0].relu().detach()
        span = heat.max() - heat.min()
        heat = (255 * (heat - heat.min()) / span.clamp_min(1e-8)).to(torch.uint8)
        mask = Image.frombytes("L", (heat.shape[1], heat.shape[0]), bytes(heat.flatten().tolist()))
        crop = self.transform.resize_size[0]
        size = self.transform.crop_size[0]
        photo = TF.center_crop(TF.resize(image, crop, interpolation=self.transform.interpolation), size)
        mask = mask.resize(photo.size, Image.Resampling.BILINEAR)
        colors = ImageOps.colorize(mask, "#2459cc", "#ff5633", mid="#ffd761")
        overlay = Image.composite(colors, photo, mask.point(lambda value: int(value * .72)))
        scores = dict(zip(self.countries, logits.detach().softmax(1)[0].tolist(), strict=True))
        return scores, overlay


def train(weights_path, sources_path, checkpoint_path, metrics_path):
    records = json.loads(sources_path.read_text())
    groups = {split: [row for row in records if row["file"].startswith(f"{split}/")]
              for split in ("train", "test")}
    assert {r["city"] for r in groups["train"]}.isdisjoint(r["city"] for r in groups["test"])
    torch.manual_seed(425)
    backbone = resnet18(weights=None if weights_path else WEIGHTS)
    if weights_path:
        backbone.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    feature_count = backbone.fc.in_features
    backbone.fc = nn.Identity()
    backbone.eval()

    @torch.no_grad()
    def features(rows):
        images = torch.stack([image_tensor(ROOT / "candidates" / row["file"]) for row in rows])
        return torch.cat([backbone(batch) for batch in images.split(16)])

    rows = groups["train"]
    x = features(rows)
    target = torch.tensor([COUNTRIES.index(row["file"].split("/")[1]) for row in rows])
    head = nn.Linear(feature_count, 2)
    counts = target.bincount(minlength=2)
    loss_fn = nn.CrossEntropyLoss(weight=len(target) / (2 * counts))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.03)
    for epoch in range(30):
        for batch in torch.randperm(len(target)).split(12):
            optimizer.zero_grad()
            loss = loss_fn(head(x[batch]), target[batch])
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/30", flush=True)

    rows = groups["test"]
    with torch.no_grad():
        scores = head(features(rows)).softmax(1)
    report = evaluation_report(groups, scores)
    backbone.fc = head
    torch.save({"state_dict": backbone.state_dict(), "countries": COUNTRIES}, checkpoint_path)
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print({key: val for key, val in report.items() if key != "predictions"})


def evaluation_report(groups, scores):
    predictions = []
    for row, score in zip(groups["test"], scores, strict=True):
        predictions.append({
            **row,
            "actual": row["file"].split("/")[1],
            "predicted": COUNTRIES[int(score.argmax())],
            "korea_score": float(score[1]),
        })
    by_country = {country: {
        "correct": sum(r["actual"] == r["predicted"] == country for r in predictions),
        "total": sum(r["actual"] == country for r in predictions),
    } for country in COUNTRIES}
    return {"training_images": len(groups["train"]),
              "cities_by_split": {split: dict(Counter(r["city"] for r in rows))
                                  for split, rows in groups.items()},
              "test_by_country": by_country,
              "test_correct": sum(r["correct"] for r in by_country.values()),
              "test_total": len(predictions), "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=Path)
    mode.add_argument("--image", type=Path, help="Classify a photo with the saved model")
    parser.add_argument("--sources", type=Path, default=ROOT / "sources.json")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--metrics", type=Path, default=ROOT / "metrics.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.image:
        for country, score in StreetClassifier(args.checkpoint).predict(open_photo(args.image)).items():
            print(f"{COUNTRY_NAMES[country]} {score:.1%}")
    else:
        train(args.weights, args.sources, args.checkpoint, args.metrics)


if __name__ == "__main__":
    main()
