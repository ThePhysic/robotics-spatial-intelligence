"""Exercise the local or hosted flagship replay using Playwright."""

import argparse

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--chromium")
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium, headless=True)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        response = page.goto(args.url)
        assert response.ok
        page.wait_for_function("document.querySelector('#frame').naturalWidth > 0")
        if args.static:
            check_static(page)
        else:
            check_local(page)
        assert not errors, errors
        print(f"Chrome {browser.version}: replay verification passed")
        browser.close()


def check_local(page):
    hi = int(page.evaluate("fetch('./info').then(r=>r.json()).then(v=>v.end)"))
    for t, state, missing in [
        (2_000_000_000, "lost", True),
        (2_430_000_000, "relocalized", False),
    ]:
        page.locator("#time").evaluate(
            "(el,v)=>{el.value=v;el.dispatchEvent(new Event('input'))}",
            round(t * 10000 / hi),
        )
        page.wait_for_function(
            "s=>document.querySelector('#status').textContent === s", arg=state
        )
        if missing:
            page.locator("#frame").wait_for(state="hidden")
        else:
            page.locator("#frame").wait_for(state="visible")


def check_static(page):
    page.get_by_role("button", name="Camera outage").click()
    assert page.locator("#stamp").inner_text() == "1.8 s"
    assert page.locator("#status").inner_text() == "lost"
    assert page.locator("#missing").inner_text() == "Camera observation missing"
    assert page.locator("#frame").is_hidden()

    page.get_by_role("button", name="Tracking recovered").click()
    assert page.locator("#stamp").inner_text() == "2.4 s"
    assert page.locator("#status").inner_text() == "relocalized"
    page.wait_for_function("document.querySelector('#frame').naturalWidth === 320")
    assert "m/s²" in page.locator("#accel").inner_text()
    assert "ms" in page.locator("#processing").inner_text()

    loops = page.get_by_role("button", name="Verified loop")
    assert loops.count() == 4
    loops.first.click()
    assert page.locator("#stamp").inner_text() == "17.4 s"
    assert "2.4 s" in page.locator("#event-detail").inner_text()
    page.wait_for_function(
        "document.querySelector('#frame').src.endsWith('17400000000.webp')"
    )
    page.get_by_role("slider").press("End")
    assert page.locator("#stamp").inner_text() == "23.5 s"
    page.get_by_role("button", name="Play", exact=True).click()
    page.wait_for_function("Number(document.querySelector('#time').value) > 1")
    page.get_by_role("button", name="Pause", exact=True).click()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


if __name__ == "__main__":
    main()
