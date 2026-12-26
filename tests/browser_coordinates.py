"""Run via python tests/browser_coordinates.py with Playwright Chromium installed."""
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright


def test_coordinates():
    root = Path(__file__).resolve().parents[1] / "web"
    preview = BytesIO()
    Image.new("RGB", (1600, 800), "grey").save(preview, "PNG")

    def serve(route):
        url = urlsplit(route.request.url)
        if url.hostname != "localhost":
            route.abort()
        elif url.path.startswith("/api/"):
            route.fulfill(json={})
        elif url.path.endswith(".png"):
            route.fulfill(content_type="image/png", body=preview.getvalue())
        else:
            file = root / (url.path.lstrip("/") or "index.html")
            route.fulfill(path=file) if file.is_file() else route.abort()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chromium")
        page = browser.new_page()
        page.route("**/*", serve)
        page.goto("http://localhost/")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        result = page.evaluate("""async () => {
          const roi = {name: 'R1', x: 700, y: 500, width: 1600, height: 800};
          state.session = {width: 4000, height: 2000, rois: [roi],
            image_urls: {original: '/source.png', binary: '/roi.png'}};
          state.activeRoiName = 'R1';
          const read = async view => {
            await loadView(view, {fit: true});
            const rect = els.interactionCanvas.getBoundingClientRect();
            const point = canvasPoint({clientX: rect.left + rect.width/2, clientY: rect.top + rect.height/2});
            const canvas = originalToCanvas(point);
            return [point.x, point.y, canvas.x / state.renderWidth, canvas.y / state.renderHeight];
          };
          return [await read('original'), await read('binary')];
        }""")
        assert result == [[2000, 1000, .5, .5], [1500, 900, .5, .5]], result
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    test_coordinates()
