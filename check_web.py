"""Run against the locally built UI served at 127.0.0.1:8000."""
import os

from playwright.sync_api import sync_playwright


def smoke():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(12000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:8000/")
        def click(name):
            page.get_by_role("button", name=name, exact=True).click()
        page.locator("canvas.halftone").wait_for()
        page.wait_for_function("document.documentElement.classList.contains('lenis')")
        canvas = page.locator("canvas.halftone")
        def pixels():
            return canvas.evaluate("el=>el.toDataURL()")
        first = pixels()
        page.mouse.move(180,530)
        page.wait_for_function("initial=>document.querySelector('canvas.halftone').toDataURL()!==initial",arg=first)
        page.mouse.move(640,60)
        click("Pause animation")
        if os.getenv("PREVIEW"):
            page.screenshot(path="/tmp/azure.png")
        stopped = pixels()
        page.mouse.move(200,450)
        page.evaluate("()=>new Promise(done=>setTimeout(done,250))")
        assert stopped == pixels()
        click("Play animation")
        page.mouse.wheel(0,410)
        page.wait_for_function("window.scrollY>120")
        page.evaluate("window.scrollTo(0,0)")
        click("Open prediction lab ↗")
        click("Predict →")
        page.get_by_text("35.37 K", exact=True).wait_for()
        if os.getenv("PREVIEW"):
            page.screenshot(path="/tmp/lab.png")
        page.get_by_label("Chemical formula").fill("HgBa2Ca2Cu3O8")
        click("Predict →")
        page.get_by_text("Seen in training", exact=True).wait_for()
        page.get_by_text("8.34 K", exact=True).wait_for()
        assert page.locator(".fraction").count() == 5
        assert page.locator("figure svg g rect[fill=transparent]").count() == 95
        page.mouse.move(0,0)
        page.locator(".evidence summary").click()
        assert "135.7 K" in page.locator(".readings").inner_text()
        page.locator(".evidence summary").click()
        page.evaluate("window.scrollTo(0,0)")
        if os.getenv("PREVIEW"):
            page.screenshot(path="/tmp/hg-panel.png", full_page=True)
        with page.expect_download() as download:
            click("Export prediction ↓")
        import json
        assert json.loads(download.value.path().read_text())["evidence"]["training_count"] == 21
        page.get_by_label("Chemical formula").fill("MgB7")
        assert page.locator(".evidence").count() == 0
        click("Predict →")
        page.get_by_text("New ratio · familiar element set").wait_for()
        page.get_by_label("Chemical formula").fill("B0")
        click("Predict →")
        page.get_by_role("alert").wait_for()
        click("Clear")
        page.locator("summary").first.click()
        click("Nb")
        assert page.locator("#formula").input_value() == "Nb"
        click("Materials")
        page.get_by_text("21,263 matching observations").wait_for()
        click("Next")
        page.get_by_text("Page 2").wait_for()
        page.get_by_label("Search formulas").fill("Mg1B2")
        page.locator(".row").first.wait_for()
        page.get_by_text("Open in lab").first.click()
        page.locator("#formula").wait_for()
        assert "Mg1B2" in page.locator("#formula").input_value()
        click("Research")
        page.locator(".js-plotly-plot .barlayer").wait_for()
        page.mouse.move(0,0)
        if os.getenv("PREVIEW"): page.screenshot(path="/tmp/stats.png", full_page=True)
        assert page.locator("tbody tr").count() == 7
        page.get_by_label("Test split").select_option("Random rows")
        page.get_by_text("9.00", exact=True).wait_for()
        with page.expect_download():
            click("Export research JSON ↓")
        page.set_viewport_size({"width":390, "height":844})
        for tab in ["Research", "Materials", "Prediction lab"]:
            click(tab)
            if tab == "Materials":
                page.locator(".row button").first.wait_for()
            if tab == "Prediction lab":
                page.locator(".evidence").wait_for()
            if os.getenv("PREVIEW"): page.screenshot(path="/tmp/" + tab + ".png")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), tab
        click("Home")
        page.locator("canvas.halftone").wait_for()
        click("Pause animation")
        if os.getenv("PREVIEW"):
            page.screenshot(path="/tmp/azure-mobile.png")
        page.emulate_media(reduced_motion="reduce")
        page.get_by_text("Play animation").wait_for(state="hidden")
        page.wait_for_function("!document.documentElement.classList.contains('lenis')")
        assert not errors, errors
        browser.close()
        print("Browser checks passed")


if __name__ == "__main__":
    smoke()
