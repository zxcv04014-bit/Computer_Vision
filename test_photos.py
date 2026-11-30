"""Open a local photo and classify it as a Korean or Japanese street."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import torch

from street_pilot.train import COUNTRY_NAMES, StreetClassifier, open_photo

STREET_CHECKPOINT = Path(__file__).resolve().parent / "street_pilot" / "resnet18_street_v2.pt"


class StreetWindow:
    def __init__(self, window, classifier):
        self.window = window
        self.classifier = classifier
        self.preview_image = None

        window.title("한국 · 일본 거리 판별")
        window.geometry("660x620")
        window.minsize(600, 565)
        frame = ttk.Frame(window, padding=24)
        frame.pack(fill="both", expand=True)

        header = ttk.Frame(frame)
        header.pack(fill="x")
        ttk.Label(header, text="한국 · 일본 거리 판별",
                  font=("TkDefaultFont", 22, "bold")).pack(side="left")
        ttk.Button(header, text="사진 열기…", command=self.choose_photo).pack(side="right")

        self.preview = ttk.Label(frame, text="거리 사진을 선택하세요", anchor="center")
        self.preview.pack(fill="both", expand=True, pady=16)

        self.result = ttk.Label(frame, font=("TkDefaultFont", 18, "bold"))
        self.result.pack(anchor="w")

        scores = ttk.Frame(frame)
        scores.pack(fill="x", pady=(8, 0))
        scores.columnconfigure(0, weight=1, uniform="scores")
        scores.columnconfigure(1, weight=1, uniform="scores")
        self.score_rows = {}
        for column, country in enumerate(("korea", "japan")):
            panel = ttk.Frame(scores, padding=(0, 0, 16, 0))
            panel.grid(row=0, column=column, sticky="ew")
            label = ttk.Label(panel, text=COUNTRY_NAMES[country])
            label.pack(anchor="w")
            bar = ttk.Progressbar(panel, maximum=100, mode="determinate")
            bar.pack(fill="x", pady=(4, 0))
            self.score_rows[country] = label, bar

        self.filename = ttk.Label(frame, wraplength=535)
        self.filename.pack(anchor="w", pady=(10, 0))

    def choose_photo(self):
        selected = filedialog.askopenfilename(
            parent=self.window,
            title="거리 사진 열기",
            filetypes=[("사진", ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tiff")),
                       ("모든 파일", "*")],
        )
        if selected:
            self.show_photo(Path(selected))

    def show_photo(self, path):
        try:
            image = open_photo(path)
            scores = self.classifier.predict(image)
        except (OSError, Image.DecompressionBombError, RuntimeError) as error:
            messagebox.showerror("사진을 분류할 수 없어요", str(error), parent=self.window)
            return

        image.thumbnail((560, 330), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.preview_image, text="")
        predicted = max(scores, key=scores.__getitem__)
        self.result.configure(text=f"{COUNTRY_NAMES[predicted]}로 예측")
        for country, (label, bar) in self.score_rows.items():
            label.configure(text=f"{COUNTRY_NAMES[country]}  {scores[country]:.1%}")
            bar.configure(value=100 * scores[country])
        self.filename.configure(text=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Classify a photo without opening the window")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.image:
        classifier = StreetClassifier(STREET_CHECKPOINT)
        for country, score in classifier.predict(open_photo(args.image)).items():
            print(f"{COUNTRY_NAMES[country]} {score:.1%}")
        return

    window = tk.Tk()
    try:
        classifier = StreetClassifier(STREET_CHECKPOINT)
    except (OSError, RuntimeError, ValueError) as error:
        window.withdraw()
        messagebox.showerror("거리 분류 모델을 열 수 없어요", str(error), parent=window)
        window.destroy()
        raise SystemExit(1) from error
    StreetWindow(window, classifier)
    window.mainloop()


if __name__ == "__main__":
    main()
