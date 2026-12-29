"""Take pictures of the web app for the report. Needs playwright."""
import os

from playwright.sync_api import sync_playwright

from make_data import HERE

NAMES = [("content", 660), ("needs", 1250), ("unusual", 900), ("audience", 1330), ("next", 1130), ("try", 1190), ("accuracy", 1200)]
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport=dict(width=1100, height=900), device_scale_factor=1.5)
    page.goto("file://" + os.path.join(HERE, "index.html"))
    for i, (name, h) in enumerate(NAMES):
        page.click(f'nav button[data-i="{i}"]')
        full = page.evaluate("document.documentElement.scrollHeight")
        page.screenshot(path=os.path.join(HERE, "screenshots", f"app_{name}.png"), full_page=True, clip=dict(x=0, y=0, width=1100, height=min(h, full)))
    page.click('nav button[data-i="4"]')
    page.select_option("#fb", "2")
    page.screenshot(path=os.path.join(HERE, "screenshots", "app_brand_c.png"), full_page=True, clip=dict(x=0, y=0, width=1100, height=720))
    b.close()
print("Pictures saved.")
