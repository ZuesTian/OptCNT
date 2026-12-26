"""Exercise real OptCNT server and UI through a local-only TestClient transport."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run():
    with TemporaryDirectory(prefix="opt-review-") as work:
        os.environ["OPTCNT_DATA_DIR"] = work
        from src.webapp.app import create_app
        with TestClient(create_app()) as client, sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 920})
            errors = []
            analysis = []
            def serve(route):
                req = route.request
                u = urlsplit(req.url)
                if u.hostname != "localhost":
                    return route.abort()
                resp = client.request(req.method, u.path+("?" + u.query if u.query else ""),
                                      content=req.post_data_buffer, headers={
                                          name: val for name, val in req.headers.items()
                                          if name in ("content-type", "accept")})
                if not resp.is_success:
                    errors.append((resp.status_code, u.path.split("/")[-1]))
                if u.path.endswith("/analyze") and resp.is_success:
                    analysis.append(resp.json())
                route.fulfill(status=resp.status_code, body=resp.content, headers={
                    name: val for name, val in resp.headers.items()
                    if name in ("content-type", "content-disposition", "cache-control")})

            page.route("**/*", serve)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(18000)
            page.goto("http://localhost/")
            page.click("#opticalDemo")
            expect(page.locator("#scaleStatusTitle")).to_contain_text("已应用手动", timeout=15000)
            page.click("#analyzeButton")
            tab = page.locator('[data-result-tab="orientation"]')
            tab.click(timeout=30000)
            expect(page.locator("#roseTable tr")).to_have_count(18)
            report = analysis[-1]["optical_review"]
            assert analysis[-1]["scale_status"]["exclusion_enabled"]
            print("Sample", report["all"]["n"], report["all"]["axis_n"], report["edge_n"],
                  report["all"]["by_object"]["factor"], report["all"]["by_object"]["angle_deg"])
            assert report["all"]["axis_n"] >= 10 and report["edge_n"] > 0
            assert report["all"]["by_object"]["factor"] > .7
            assert report["all"]["length_um"]["median_ci95"]
            assert page.locator("#opticalRose .opt-sector").count() > 0
            page.select_option("#opticalWeight", "by_length")
            page.select_option("#opticalCohort", "interior")
            expect(page.locator("#axisCount")).to_contain_text(str(report["interior"]["axis_n"]) + " /")
            page.fill("#opticalError", "-1")
            expect(page.locator("#exportOpticalReview")).to_be_disabled()
            page.fill("#opticalError", "8")
            with page.expect_download() as downloaded:
                page.click("#exportOpticalReview")
            data = downloaded.value.path().read_text(encoding="utf-8-sig")
            assert '"interior","by_length"' in data and "factor_2d" in data and "median_ci95_low" in data
            for width in (1400, 960, 390, 320):
                page.set_viewport_size({"width": width, "height": 920})
                if width == 390:
                    page.locator("[data-theme-toggle]").first.click()
                page.locator(".opt-filter").evaluate("e=>e.scrollIntoView({block:'start'})")
                page.wait_for_timeout(300)
                if os.getenv("OPTCNT_REVIEW_SHOTS"):
                    page.screenshot(path=Path(os.environ["OPTCNT_REVIEW_SHOTS"]) / f"opt{width}.png")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), width
            page.set_viewport_size({"width": 1400,"height": 920})
            page.locator('[data-drawer="calibration"]').click()
            page.fill("#scalePixelsInput", "120")
            expect(page.locator("#resultsDashboard")).to_be_hidden()
            page.click("#analyzeButton")
            assert len(analysis) == 1 and not errors, errors
            print("Review, export, scale invalidation and all four widths OK")
            browser.close()


if __name__ == "__main__":
    run()
