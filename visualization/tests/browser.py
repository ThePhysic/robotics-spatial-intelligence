"""Exercise the browser subset on the flagship replay server using Playwright."""

import argparse

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium, headless=True)
        page = browser.new_page()
        page.goto(args.url)
        page.wait_for_function("document.querySelector('#frame').naturalWidth > 0")
        hi = int(page.evaluate("fetch('/info').then(r=>r.json()).then(v=>v.end)"))
        for t, state, missing in [
            (2_000_000_000, "lost", True),
            (2_430_000_000, "relocalized", False),
        ]:
            page.locator("#time").evaluate(
                "(el,v)=>{el.value=v;el.dispatchEvent(new Event('input'))}",
                round(t * 10000 / hi),
            )
            page.wait_for_function(
                "s=>document.querySelector('#status').textContent.startsWith(s+' ·')",
                arg=state,
            )
            assert page.locator("#frame").is_hidden() == missing
        print(
            f"Chrome {browser.version}: RGB decode, timeline seek, missing frame and relocalization passed"
        )
        browser.close()


if __name__ == "__main__":
    main()
