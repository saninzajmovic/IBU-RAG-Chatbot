"""Collect the IBU website: read the XML sitemap, render every page with a
headless browser and convert its main content to Markdown (Chapter 3)."""

from __future__ import annotations

import asyncio
import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import html2text
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

SITEMAP_NAMESPACE = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}
BOILERPLATE_TAGS = ["header", "footer", "nav", "script", "style"]
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def parse_sitemap(xml_data: bytes) -> list[str]:
    """Return the unique ``<loc>`` URLs of a sitemap, in their original order."""
    root = ET.fromstring(xml_data)
    links = [elem.text.strip() for elem in root.findall(".//ns:loc", SITEMAP_NAMESPACE) if elem.text]
    return list(dict.fromkeys(links))


def fetch_sitemap_urls(sitemap_url: str) -> list[str]:
    with urlopen(sitemap_url) as response:
        return parse_sitemap(response.read())


def _make_converter() -> html2text.HTML2Text:
    converter = html2text.HTML2Text()
    converter.ignore_links = False  # links carry useful context
    converter.ignore_images = True  # images only cost tokens
    converter.body_width = 0        # never wrap lines mid-sentence
    return converter


def html_to_markdown(html: str) -> str:
    """Strip site-wide boilerplate and convert the main content to Markdown."""
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(BOILERPLATE_TAGS):
        element.decompose()
    main_content = soup.find("main") or soup.find("article") or soup.find("body") or soup
    return _make_converter().handle(str(main_content)).strip()


async def _scrape_page(context, url: str, semaphore: asyncio.Semaphore, timeout_ms: int) -> dict:
    async with semaphore:
        page = await context.new_page()
        try:
            # The site hydrates content client-side, so wait for the network to settle.
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            markdown = html_to_markdown(await page.content())
            logger.info("Scraped %s (%d chars)", url, len(markdown))
            return {"url": url, "markdown": markdown, "status": "success"}
        except Exception as exc:  # noqa: BLE001 - one bad page must not stop the whole crawl
            logger.warning("Failed to scrape %s: %s", url, exc)
            return {"url": url, "markdown": "", "status": "failed"}
        finally:
            await page.close()


async def scrape_pages(urls: list[str], concurrency: int = 5, timeout_ms: int = 30_000) -> list[dict]:
    """Render and convert every URL, at most ``concurrency`` pages at a time."""
    from playwright.async_api import async_playwright

    semaphore = asyncio.Semaphore(concurrency)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=True, args=["--disable-blink-features=AutomationControlled"]
        )
        context = await browser.new_context(user_agent=USER_AGENT)
        try:
            tasks = [_scrape_page(context, url, semaphore, timeout_ms) for url in urls]
            return await asyncio.gather(*tasks)
        finally:
            await browser.close()


def save_dataset(pages: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dataset(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def scrape_site(sitemap_url: str, output_path: Path, concurrency: int = 5, limit: int | None = None) -> list[dict]:
    urls = fetch_sitemap_urls(sitemap_url)
    if limit:
        urls = urls[:limit]
    logger.info("Found %d URLs in the sitemap", len(urls))
    pages = asyncio.run(scrape_pages(urls, concurrency=concurrency))
    save_dataset(pages, output_path)
    return pages
