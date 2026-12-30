from playwright.sync_api import sync_playwright
import time, os

os.makedirs("screenshots", exist_ok=True)

pages = [
    ("home",       "http://localhost:8501",                      None),
    ("embed",      "http://localhost:8501",                      "🔒 Embed Watermark"),
    ("detect",     "http://localhost:8501",                      "🔍 Detect / Verify"),
    ("training",   "http://localhost:8501",                      "📊 Training Metrics"),
    ("robustness", "http://localhost:8501",                      "⚔️ Robustness Test"),
]

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx     = browser.new_context(viewport={"width": 1400, "height": 900})
    page    = ctx.new_page()

    # Load home first and wait for app to render
    page.goto("http://localhost:8501", wait_until="networkidle", timeout=30000)
    time.sleep(3)
    page.screenshot(path="screenshots/01_home.png", full_page=True)
    print("OK Home page captured")

    nav_items = [
        ("🔒 Embed Watermark",   "embed"),
        ("🔍 Detect / Verify",   "detect"),
        ("📊 Training Metrics",  "training"),
        ("⚔️ Robustness Test",   "robustness"),
    ]

    for label, name in nav_items:
        try:
            page.goto("http://localhost:8501", wait_until="networkidle", timeout=15000)
            time.sleep(1.5)
            # Click the radio button in sidebar
            page.get_by_text(label, exact=True).first.click()
            time.sleep(3)

            # For pages with demo toggles, click the action button
            if name == "embed":
                try:
                    page.get_by_text("Embed Watermark", exact=False).last.click()
                    time.sleep(2)
                except: pass
            elif name == "detect":
                try:
                    page.get_by_text("Run Detection", exact=False).first.click()
                    time.sleep(2)
                except: pass
            elif name == "robustness":
                try:
                    page.get_by_text("Run Robustness Test", exact=False).first.click()
                    time.sleep(2)
                except: pass

            page.screenshot(path=f"screenshots/0{nav_items.index((label,name))+2}_{name}.png", full_page=True)
            print(f"OK {label} captured")
        except Exception as e:
            print(f"WARN {label}: {e}")

    browser.close()
print("Done.")
