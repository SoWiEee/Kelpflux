"""Run with uv run --no-project --with playwright python gui/check_browser.py."""

from pathlib import Path

from playwright.sync_api import sync_playwright


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome")
    for width in (390, 1440):
        page = browser.new_page(viewport={"width": width, "height": 850})
        page.goto((Path(__file__).parent / "index.html").resolve().as_uri())
        page.evaluate("""() => {
          monitor.jobs = Array.from({length: 98}, (_, i) => ({
            id: String(i), state: "PENDING", mpsRequested: 25
          }));
          renderPendingJobs(monitor.jobs);
        }""")
        tiles = page.locator(".pending-job")
        toggle = page.locator("#pending-toggle")
        assert tiles.count() == 6
        toggle.click()
        assert tiles.count() == 98
        page.evaluate("renderPendingJobs(monitor.jobs)")
        assert tiles.count() == 98
        toggle.click()
        assert tiles.count() == 6
        button = page.locator(".data-boundary button")
        button.focus()
        assert page.locator(".data-boundary-popover").is_visible()
        button.press("Escape")
        assert not page.locator(".data-boundary-popover").is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not page.locator(".job-history").evaluate("e => e.open")
        page.close()
    browser.close()
print("Desktop and mobile GUI checks passed.")
