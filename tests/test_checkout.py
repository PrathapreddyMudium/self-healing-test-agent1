"""Checkout smoke test.

This targets the checkout page's submit flow. If the frontend team
renames or restructures the submit button, this test breaks — that's
the exact scenario the self-healing agent is built to fix.
"""
import os
from playwright.sync_api import sync_playwright

TARGET_URL = os.getenv("TARGET_URL", "http://localhost:8000")


def test_checkout_submit_shows_success_message():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(TARGET_URL)

        page.fill("#email", "shopper@example.com")
        page.fill("#card-number", "4242424242424242")
        page.click('[data-testid=\"submit-order\"]', timeout=5000)

        success = page.locator("#success-message")
        success.wait_for(state="visible", timeout=3000)
        assert "Order placed successfully" in success.inner_text()

        browser.close()
