"""K or J? Local street-photo classification and explanation."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import torch

from street_pilot.train import COUNTRY_NAMES, StreetClassifier, open_photo

STREET_CHECKPOINT = Path(__file__).resolve().parent / "street_pilot" / "resnet18_street_final.pt"
BACKGROUND = "#1a2233"
PANEL = "#232f44"
IMAGE_BACKGROUND = "#111a2a"
TRACK = "#3a475e"
TEXT = "#f4f7ff"
MUTED = "#bbc9df"
AMBER = "#f4ad54"
COUNTRY_COLORS = {"korea": "#689dff", "japan": "#ff686f"}
MIN_SCORE = .65


def label(parent, text="", *, background=PANEL, color=TEXT, size=12, weight="normal", family="TkDefaultFont", **options):
    return tk.Label(parent, text=text, bg=background, fg=color, font=(family, size, weight),
                    borderwidth=0, **options)


class StreetWindow:
    def __init__(self, window, classifier):
        self.window = window
        self.classifier = classifier
        self.preview_image = None
        self.heatmap_image = None

        window.title("K or J? · 한국·일본 거리 판별")
        window.geometry("1000x650")
        window.minsize(890, 625)
        window.configure(bg=BACKGROUND)
        window.bind("<Command-o>", self.choose_photo)
        window.bind("<Control-o>", self.choose_photo)
        shell = tk.Frame(window, bg=BACKGROUND, padx=30, pady=22)
        shell.pack(fill="both", expand=True)

        header = tk.Frame(shell, bg=BACKGROUND)
        header.pack(fill="x", pady=(0, 18))
        title = tk.Frame(header, bg=BACKGROUND)
        title.pack(side="left")
        label(title, "K or J?", background=BACKGROUND, size=36, weight="bold", family="Georgia").pack(anchor="w")
        label(title, "한국·일본 거리 사진 판별", background=BACKGROUND, color=MUTED).pack(anchor="w", pady=(3, 0))
        ttk.Button(header, text="사진 열기…", command=self.choose_photo).pack(side="right", pady=13)

        body = tk.Frame(shell, bg=BACKGROUND)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2, minsize=330)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=PANEL, padx=16, pady=15)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        label(left, "입력 사진", size=15, weight="bold").pack(anchor="w", pady=(0, 9))
        self.preview = label(left, "거리 사진을 열어 주세요", background=IMAGE_BACKGROUND,
                             color=MUTED, anchor="center")
        self.preview.pack(expand=True, fill="both")
        self.filename = label(left, "JPG · PNG · WebP", color=MUTED, anchor="w")
        self.filename.pack(fill="x", pady=(9, 0))

        right = tk.Frame(body, bg=PANEL, padx=18, pady=15)
        right.grid(row=0, column=1, sticky="nsew")
        label(right, "판정 결과", color=MUTED, size=12, weight="bold").pack(anchor="w")
        self.result = label(right, "사진 선택 대기 중", size=22, weight="bold")
        self.result.pack(anchor="w", pady=(3, 11))
        self.score_rows = {}
        for country in ("korea", "japan"):
            row = tk.Frame(right, bg=PANEL)
            row.pack(fill="x", pady=(0, 9))
            country_label = label(row, COUNTRY_NAMES[country], color=COUNTRY_COLORS[country], weight="bold")
            country_label.pack(side="left")
            score = label(row, "—", weight="bold")
            score.pack(side="right")
            bar = tk.Canvas(right, height=7, background=TRACK, highlightthickness=0)
            bar.pack(fill="x", pady=(0, 10))
            bar.bind("<Configure>", lambda event, name=country: self.draw_bar(name))
            self.score_rows[country] = (score, bar)
        self.scores = {}

        heat_header = tk.Frame(right, bg=PANEL)
        heat_header.pack(fill="x", pady=(7, 7))
        label(heat_header, "Grad-CAM 히트맵", size=14, weight="bold").pack(side="left")
        self.heatmap = label(right, "판정 후 표시됩니다", background=IMAGE_BACKGROUND,
                             color=MUTED, anchor="center")
        self.heatmap.pack(fill="both", expand=True)
        label(right, "따뜻한 색일수록 예측에 더 크게 기여한 영역입니다.",
              color=MUTED, size=10, wraplength=300, justify="left").pack(anchor="w", pady=(7, 0))

        self.note = label(shell, "", background=BACKGROUND, color=MUTED, size=11, anchor="w")
        self.note.pack(fill="x", pady=(10, 0))

    def draw_bar(self, country):
        _label, bar = self.score_rows[country]
        bar.delete("score")
        bar.create_rectangle(0, 0, bar.winfo_width() * self.scores.get(country, 0), 7,
                             fill=COUNTRY_COLORS[country], width=0, tags="score")

    def choose_photo(self, _event=None):
        selected = filedialog.askopenfilename(
            parent=self.window, title="거리 사진 열기",
            filetypes=[("사진", ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tiff")),
                       ("모든 파일", "*")],
        )
        if selected:
            self.show_photo(Path(selected))

    def show_photo(self, path):
        try:
            image = open_photo(path)
            scores, overlay = self.classifier.explain(image)
        except (OSError, Image.DecompressionBombError, RuntimeError) as error:
            messagebox.showerror("사진을 분류할 수 없어요", str(error), parent=self.window)
            return

        self.window.update_idletasks()
        image.thumbnail((max(self.preview.winfo_width(), 460), max(self.preview.winfo_height(), 355)),
                        Image.Resampling.LANCZOS)
        overlay.thumbnail((190, 190), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        self.heatmap_image = ImageTk.PhotoImage(overlay)
        self.preview.configure(image=self.preview_image, text="")
        self.heatmap.configure(image=self.heatmap_image, text="")
        predicted = max(scores, key=scores.__getitem__)
        is_uncertain = scores[predicted] < MIN_SCORE
        self.result.configure(text="판단 보류" if is_uncertain else COUNTRY_NAMES[predicted],
                              fg=AMBER if is_uncertain else COUNTRY_COLORS[predicted])
        self.note.configure(text="두 나라 중 높은 예측 점수가 65% 미만입니다." if is_uncertain else "")
        self.scores = scores
        for country, (score, _) in self.score_rows.items():
            score.configure(text=f"{scores[country]:.1%}")
            self.draw_bar(country)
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
