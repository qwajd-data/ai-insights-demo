"""One screenshot per page of the running app (dev only; needs playwright + system Chrome).
Usage: python scripts/screenshots.py http://localhost:8765 /path/to/output-dir
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../lucidpath-demos-screenshots")
OUT.mkdir(parents=True, exist_ok=True)
PAGES = [("01-home", "", "Live demos"), ("02-report-automation", "report-automation", "Executive summary"),
         ("03-predictive-ml", "predictive-ml", "Clinic No-Show"), ("04-private-assistant", "private-assistant", "Private AI Assistant")]

with sync_playwright() as p:
    try:
        b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    except Exception:
        b = p.chromium.launch(args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1440, "height": 1000})
    for name, path, wait_text in PAGES:
        page.goto(f"{URL}/{path}")
        page.wait_for_selector(f"text={wait_text}", timeout=90000)
        page.wait_for_timeout(4000 if "assistant" in path or "ml" in path else 2500)
        page.screenshot(path=str(OUT / f"{name}.png"))
        print("saved", name)
    b.close()
