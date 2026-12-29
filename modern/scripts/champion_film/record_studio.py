"""Record the Studio chapter on an isolated local copy of the study archive."""

import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18272)
    parser.add_argument(
        "--capture",
        action="store_true",
        required=True,
        help="Run one 60-step CPU check and write the Studio stills",
    )
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[3] / "out/champions/documentary/stills"
    folder.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as api:
        b = api.chromium.launch(
            channel="chrome", headless=True, args=["--disable-background-timer-throttling"]
        )
        p = b.new_page(viewport={"width": 1600, "height": 960}, device_scale_factor=1.6)
        p.set_default_timeout(30000)
        p.goto(f"http://127.0.0.1:{args.port}")
        p.locator("#kT span").filter(has_text="6.63").wait_for(timeout=70000)

        def shot(name, wait=400):
            p.wait_for_timeout(wait)
            p.screenshot(path=folder / (name + ".png"))
            print(
                name, p.locator("#kT").inner_text(), p.locator("#sbStatus").inner_text(), flush=True
            )

        shot("workbench")
        p.locator("#inspTabs button").nth(1).click()
        p.locator("[data-view=cad]").click()
        shot("cad")
        p.locator("#inspTabs button").nth(2).click()
        shot("magnet")
        p.locator("#inspTabs button").nth(0).click()
        p.locator("[data-view=dual]").click()
        p.mouse.move(795, 328)
        p.mouse.click(795, 328)
        shot("probe")
        p.keyboard.press("Escape")
        for vol in [425, 450, 475, 500]:
            p.locator("#n_v_anode_v").fill(str(vol))
            p.locator("#n_v_anode_v").press("Enter")
            p.mouse.move(95, 128)
            shot("vol" + str(vol), 1200)
        p.locator("#btnReset").click()
        p.locator("#kT span").filter(has_text="6.63").wait_for()
        p.locator("#btnPicCfg").click()
        shot("configure")
        if (
            p.locator("#simDevice").input_value() != "cpu"
            or not p.locator("#simQuick").is_checked()
            or p.locator("#simSteps").inner_text().strip() != "60"
        ):
            raise RuntimeError("Studio capture requires the 60-step local CPU quick case")
        p.locator("#runPlan").click()
        shot("launched", 300)
        p.locator("#btnStop:disabled").wait_for(state="attached", timeout=80000)
        p.locator("[data-t=validation]").click()
        shot("quick", 900)
        archive = (
            p.locator("#historySelect option")
            .filter(has_text=re.compile(r"Archive.*cv2_v3p_05"))
            .first
        )
        archive.wait_for(state="attached")
        p.locator("#historySelect").select_option(archive.get_attribute("value"))
        p.locator("#reportView").get_by_text("Archived campaign metrics").first.wait_for()
        shot("compare", 1000)
        if "12.014" not in p.locator("#reportView").inner_text():
            raise ValueError("Expected the original Design 05 archive")
        p.locator("#reportView").evaluate("e=>e.scrollTop=e.scrollHeight")
        shot("maps", 550)
        b.close()


if __name__ == "__main__":
    main()
