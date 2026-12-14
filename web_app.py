"""K or J? local web app.

Runs only on this computer (127.0.0.1): photos are never sent anywhere else.
usage: python web_app.py [--port 8765] [--no-browser]
"""
import argparse
import base64
import io
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps
import torch

from street_pilot.train import StreetClassifier

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
CHECKPOINT = ROOT / "street_pilot" / "resnet18_street_final.pt"
MAX_BYTES = 40 * 2**20
HEIC_HINT = "아이폰 HEIC 사진은 열 수 없어요. JPG로 바꾸거나 카카오톡 등으로 보낸 사진을 넣어 주세요."


def data_url(image, kind):
    buffer = io.BytesIO()
    if kind == "jpeg":
        image.save(buffer, "JPEG", quality=90)
    else:
        image.save(buffer, "PNG")
    return f"data:image/{kind};base64," + base64.b64encode(buffer.getvalue()).decode()


class Analyzer:
    def __init__(self, checkpoint):
        self.classifier = StreetClassifier(checkpoint)
        self.lock = threading.Lock()

    def analyze(self, raw):
        with Image.open(io.BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        start = time.perf_counter()
        with self.lock:
            scores, crop, mask = self.classifier.explain_parts(image)
        seconds = time.perf_counter() - start
        heat = ImageOps.colorize(mask, "#2459cc", "#ff5633", mid="#ffd761").convert("RGBA")
        heat.putalpha(mask.point(lambda value: min(255, int(value * 1.15))))
        predicted = max(scores, key=scores.get)
        return {"scores": scores, "predicted": predicted, "confidence": scores[predicted],
                "seconds": seconds, "size": image.size,
                "crop": data_url(crop, "jpeg"), "heat": data_url(heat, "png")}


class Handler(SimpleHTTPRequestHandler):
    analyzer = None
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, *_args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/analyze":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BYTES:
            self.send_json({"error": "사진 파일이 비어 있거나 너무 커요 (40MB 이하)."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        raw = self.rfile.read(length)
        try:
            result = self.analyzer.analyze(raw)
        except (OSError, Image.DecompressionBombError, ValueError):
            self.send_json({"error": "이 파일은 사진으로 열 수 없어요. JPG·PNG·WebP를 넣어 주세요. " + HEIC_HINT},
                           HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        self.send_json(result)


def serve(port, open_browser):
    torch.set_num_threads(4)
    print("모델을 불러오는 중…", flush=True)
    Handler.analyzer = Analyzer(CHECKPOINT)
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"{port}~{port + 19}번 포트를 모두 쓸 수 없어요.")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"K or J? 실행 중: {url}  (끝내려면 이 창을 닫거나 Ctrl+C)", flush=True)
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    args = parser.parse_args()
    serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
