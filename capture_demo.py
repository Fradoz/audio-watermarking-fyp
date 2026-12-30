"""Capture backup screenshots of every AudioSeal page in its demo state."""
import os, sys, time
from playwright.sync_api import sync_playwright

PROJ = sys.argv[1]
DEMO = os.path.join(PROJ, "demo_files")
OUT = os.path.join(PROJ, "screenshots", "demo_backup")
os.makedirs(OUT, exist_ok=True)
URL = "http://localhost:8501"
F = lambda n: os.path.join(DEMO, n)

def wait_idle(page, extra=1.0, timeout=60):
    """Wait until Streamlit is no longer running a script."""
    time.sleep(0.8)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(extra)

def shot(page, name):
    h = page.evaluate("""() => {
        const m = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main') || document.body;
        let h = m.scrollHeight;
        document.querySelectorAll('[data-testid="stMainBlockContainer"], .block-container').forEach(e => h = Math.max(h, e.scrollHeight + 120));
        return h; }""")
    page.set_viewport_size({"width": 1400, "height": max(900, min(int(h) + 40, 12000))})
    time.sleep(1.2)
    p = os.path.join(OUT, name + ".png")
    page.screenshot(path=p, full_page=True)
    page.set_viewport_size({"width": 1400, "height": 900})
    print("OK", name, h)

def nav(page, label):
    page.goto(URL, wait_until="networkidle", timeout=60000)
    wait_idle(page, 2)
    page.locator('[data-testid="stSidebar"] label').filter(has_text=label).first.click()
    wait_idle(page, 1.5)

def upload(page, path, idx=0):
    page.locator('input[type=file]').nth(idx).set_input_files(path)
    wait_idle(page, 1.5)

def click_btn(page, text, extra=2):
    page.locator("button").filter(has_text=text).last.click()
    wait_idle(page, extra, timeout=180)

def tab(page, text):
    page.locator('[data-testid="stTab"]').filter(has_text=text).first.click()
    wait_idle(page, 1)

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    page = b.new_context(viewport={"width": 1400, "height": 900}).new_page()

    page.goto(URL, wait_until="networkidle", timeout=90000)
    page.wait_for_selector("text=Model Status", timeout=90000)
    wait_idle(page, 2)
    shot(page, "01_home")

    nav(page, "Embed Watermark")
    upload(page, F("1_clean_blues00007.wav"))
    click_btn(page, "Embed Watermark", 3)
    page.wait_for_selector("text=Watermark embedded successfully", timeout=120000)
    wait_idle(page, 2)
    shot(page, "02_embed")

    nav(page, "Detect / Verify")
    upload(page, F("4_watermarked_trimmed_8s.mp3"))
    click_btn(page, "Run Detection")
    shot(page, "03_detect_trimmed_mp3")

    nav(page, "Detect / Verify")
    upload(page, F("1_clean_blues00007.wav"))
    click_btn(page, "Run Detection")
    shot(page, "04_detect_clean_no_watermark")

    nav(page, "Detect / Verify")
    tab(page, "Verify Ownership")
    upload(page, F("3_watermarked_owner2024_128k.mp3"), page.locator('input[type=file]').count() - 1)
    box = page.locator('input[aria-label="Claimed Owner ID"]').last
    box.fill("2025"); box.press("Enter"); wait_idle(page, 1)
    click_btn(page, "Verify Ownership")
    shot(page, "05_verify_false_claim_rejected")

    nav(page, "Training Metrics")
    wait_idle(page, 2)
    shot(page, "06_training_metrics")

    nav(page, "Robustness Test")
    upload(page, F("2_watermarked_owner2024.wav"))
    click_btn(page, "Run Robustness Test", 3)
    page.wait_for_selector("text=Watermark found under", timeout=180000)
    wait_idle(page, 2)
    shot(page, "07_robustness")

    nav(page, "Spectrogram Analysis")
    upload(page, F("1_clean_blues00007.wav"))
    click_btn(page, "Analyse Spectrogram", 3)
    page.wait_for_selector("text=Watermark Energy Distribution", timeout=120000)
    wait_idle(page, 2)
    shot(page, "08_spectrogram_watermark")

    nav(page, "Spectrogram Analysis")
    page.locator("label").filter(has_text="Inspect only").first.click(); wait_idle(page, 1)
    upload(page, F("6_ctf_message.wav"))
    wait_idle(page, 2)
    shot(page, "09_spectrogram_inspect_ctf")

    nav(page, "Logo Watermark")
    upload(page, F("1_clean_blues00007.wav"))
    click_btn(page, "Embed Logo Watermark", 3)
    page.wait_for_selector("text=Logo watermark embedded successfully", timeout=120000)
    wait_idle(page, 2)
    shot(page, "10_logo_embed")

    nav(page, "Logo Watermark")
    tab(page, "Detect Logo")
    upload(page, F("5_logo_watermarked.wav"), page.locator('input[type=file]').count() - 1)
    click_btn(page, "Detect Logo Watermark", 3)
    page.wait_for_selector("text=Logo watermark detected", timeout=120000)
    wait_idle(page, 2)
    shot(page, "11_logo_detect")

    b.close()
print("ALL DONE")
