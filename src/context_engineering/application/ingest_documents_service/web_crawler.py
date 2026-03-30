"""Async Playwright web crawler for the Prime Lands website.

Highlights:
- Page-type-aware extraction for property detail pages
- Better noise removal (header/footer/forms/modals)
- Internal link normalization with pagination preservation
- Structured media extraction: maps, videos, brochure PDFs, floor-plan assets
- 404 filtering and stronger quality checks
"""

import asyncio
import concurrent.futures
import logging
import platform
import re
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Set
from urllib.parse import parse_qs, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
from playwright.async_api import Browser, Page, async_playwright

from context_engineering.config import (
    CRAWL_BASE_URL,
    CRAWL_DELAY_SECONDS,
    CRAWL_EXCLUDE_PATTERNS,
    CRAWL_MAX_DEPTH,
    CRAWL_MAX_PAGES,
    CRAWL_PROPERTY_FIELDS,
)

logger = logging.getLogger(__name__)

_MIN_CONTENT_LENGTH = 350

_NOISE_LINE_PATTERN = re.compile(
    r"^(home|portfolio properties|contact us|"
    r"prime residencies|group of companies|ai assistant|hi, i'm prime bee|"
    r"filters|districts|popular cities|name|phone number|email address|message|send|"
    r"type here|all districts|show more|open chat)$",
    re.I,
)

_NOISE_HEADINGS = {"Thank You!", "Failed"}

_CRAWL_FILE_EXTENSIONS = re.compile(
    r"\.(jpg|jpeg|png|gif|pdf|zip|exe|svg|ico|webp|mp4|mp3|css|js)$", re.I
)

_SIGNAL_TEXT_PATTERN = re.compile(
    r"(lkr|usd|per unit|per perch|starting price|"
    r"bedroom|bathroom|sq\s*\.?\s*ft|square feet|"
    r"on[ -]?going|completed|projects?|districts? covered|years? of trust|"
    r"satisfied customers|land projects?|apartments?|houses?|lands?|"
    r"location|hotline|about this property|about the project|payment plan|facilities|floor plans?)",
    re.I,
)

_MOJIBAKE_REPLACEMENTS = {
    "â€“": "\u2013",
    "â€”": "\u2014",
    "â€™": "\u2019",
    "â€œ": "\u201c",
    "â€\x9d": "\u201d",
    "â€¦": "\u2026",
    "\xa0": " ",
    "Â ": " ",
    "Â": "",
}


class PrimeLandsWebCrawler:
    """Async Playwright crawler for https://www.primelands.lk."""

    def __init__(
        self,
        base_url: str = CRAWL_BASE_URL,
        max_depth: int = CRAWL_MAX_DEPTH,
        max_pages: int = CRAWL_MAX_PAGES,
        exclude_patterns: Optional[List[str]] = None,
        request_delay: float = CRAWL_DELAY_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.base_host = urlparse(self.base_url).netloc.lower()
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.exclude_patterns: List[str] = (
            exclude_patterns if exclude_patterns is not None else CRAWL_EXCLUDE_PATTERNS
        )
        self.request_delay = request_delay
        self.visited: Set[str] = set()
        self.documents: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # URL helpers
    # ------------------------------------------------------------------

    def _normalize_url(
        self,
        url: str,
        current_url: Optional[str] = None,
        keep_page_query: bool = True,
    ) -> str:
        """Normalize URL for dedupe/crawling."""
        if not url:
            return ""

        raw = url.strip()
        if raw.startswith("#"):
            return ""
        if raw.lower().startswith(("mailto:", "tel:", "javascript:", "data:")):
            return ""

        absolute = urljoin(current_url or self.base_url, raw)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"}:
            return ""

        path = re.sub(r"/{2,}", "/", parsed.path or "/")
        if path != "/":
            path = path.rstrip("/")

        query = ""
        if keep_page_query and parsed.query:
            params = parse_qs(parsed.query)
            page_values = params.get("page", [])
            if page_values and re.fullmatch(r"\d+", page_values[0]):
                query = f"page={page_values[0]}"

        return urlunparse(
            (parsed.scheme.lower(), parsed.netloc.lower(), path, "", query, "")
        )

    def _is_internal(self, url: str) -> bool:
        parsed = urlparse(url)
        return parsed.netloc.lower() == self.base_host

    def _absolutize_url(self, url: str, current_url: Optional[str] = None) -> str:
        """Resolve a URL while preserving full query string for media references."""
        if not url:
            return ""
        raw = url.strip()
        if raw.startswith("#"):
            return ""
        if raw.lower().startswith(("mailto:", "tel:", "javascript:", "data:")):
            return ""

        absolute = urljoin(current_url or self.base_url, raw)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"}:
            return ""
        path = re.sub(r"/{2,}", "/", parsed.path or "/")
        if path != "/":
            path = path.rstrip("/")
        return urlunparse(
            (parsed.scheme.lower(), parsed.netloc.lower(), path, "", parsed.query, "")
        )

    def should_crawl(self, url: str) -> bool:
        """Determine whether a URL should be fetched."""
        normalized = self._normalize_url(url)
        if not normalized:
            return False
        if normalized in self.visited:
            return False
        if not self._is_internal(normalized):
            return False

        lowered = normalized.lower()
        for pattern in self.exclude_patterns:
            if pattern.lower() in lowered:
                return False

        parsed = urlparse(normalized)
        if _CRAWL_FILE_EXTENSIONS.search(parsed.path):
            return False
        if re.search(r"/(inquire_now|brochure_form|get-floor-plans)(/|$)", parsed.path, re.I):
            return False
        return True

    # ------------------------------------------------------------------
    # Generic extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        value = text or ""
        for bad, good in _MOJIBAKE_REPLACEMENTS.items():
            value = value.replace(bad, good)
        return re.sub(r"\s+", " ", value).strip()

    @staticmethod
    def _dedupe_preserve(items: List[str]) -> List[str]:
        seen: Set[str] = set()
        deduped: List[str] = []
        for item in items:
            if not item or item in seen:
                continue
            seen.add(item)
            deduped.append(item)
        return deduped

    @staticmethod
    def _is_useful_image_hint(text: str) -> bool:
        t = re.sub(r"\s+", " ", (text or "")).strip()
        if not t:
            return False
        if len(t) < 3:
            return False

        lower = t.lower()
        if lower in {
            "left",
            "right",
            "prev",
            "next",
            "logo",
            "icon",
            "image",
            "banner",
            "vector",
            "open chat",
        }:
            return False

        ext_match = re.fullmatch(r"([a-z0-9_\- ]+)\.(png|jpe?g|webp|svg|gif)", lower)
        if ext_match:
            stem = ext_match.group(1).replace(" ", "")
            if re.search(r"\d{3,4}x\d{3,4}", stem):
                return False
            if re.fullmatch(r"\d{6,}[a-z0-9_\-]*", stem):
                return False
            if any(
                token in stem
                for token in (
                    "logo",
                    "icon",
                    "thumb",
                    "thumbnail",
                    "vector",
                    "left",
                    "right",
                    "bg",
                    "black",
                    "white",
                    "vec",
                    "frame",
                    "artboard",
                    "bedroom",
                    "bathroom",
                )
            ):
                return False

        alnum = re.sub(r"[^a-z0-9]+", "", lower)
        if len(re.findall(r"[0-9]", alnum)) >= 8 and len(re.findall(r"[a-z]", alnum)) < 8:
            return False
        return True

    @staticmethod
    def _is_signal_text(text: str) -> bool:
        value = re.sub(r"\s+", " ", (text or "")).strip()
        if not value:
            return False
        if _NOISE_LINE_PATTERN.match(value):
            return False
        if _SIGNAL_TEXT_PATTERN.search(value):
            return True
        if re.fullmatch(r"\d[\d,+ ]*", value):
            return True
        if len(value) <= 60 and value.isupper():
            return True
        return False

    def _detect_language(self, url: str) -> str:
        for lang in ("en", "sin", "tam"):
            if url.endswith(f"/{lang}"):
                return lang
        return "unknown"

    def _detect_page_type(self, url: str) -> str:
        parsed = urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            return "homepage"

        lang = parts[-1] if parts[-1] in {"en", "sin", "tam"} else None
        core = parts[:-1] if lang else parts
        if not core:
            return "homepage"

        section = core[0]
        if section in {"land", "house", "apartment", "portfolio-property", "news"}:
            if len(core) == 1:
                return f"{section}_listing"

            if core[1] in {"city", "district", "ongoing", "completed", "upcoming"}:
                return f"{section}_listing"

            if section == "news":
                return "news_detail" if len(core) >= 2 and core[1].isdigit() else "news_listing"

            return f"{section}_detail"

        return "content_page"

    def _extract_property_metadata(
        self, soup: BeautifulSoup, url: str, page_type: str
    ) -> Dict[str, Any]:
        """Extract property metadata with multiple fallback heuristics."""
        meta: Dict[str, Any] = {field: "" for field in CRAWL_PROPERTY_FIELDS}
        if not page_type.endswith("_detail") or page_type == "news_detail":
            return meta

        full_text = self._clean_text(soup.get_text(" ", strip=True))

        try:
            h1 = soup.find("h1")
            if h1:
                meta["title"] = self._clean_text(h1.get_text(" ", strip=True))

            pid_tag = soup.find(attrs={"data-property-id": True}) or soup.find(
                "input", attrs={"name": re.compile(r"(property|project)_id", re.I)}
            )
            if pid_tag:
                meta["property_id"] = (
                    pid_tag.get("data-property-id")
                    or pid_tag.get("value")
                    or self._clean_text(pid_tag.get_text(" ", strip=True))
                )

            if not meta["property_id"]:
                match = re.search(
                    r"/(?:land|house|apartment|portfolio-property|news)/([^/]+)/en$", url
                )
                if match:
                    meta["property_id"] = match.group(1)

            location_candidate = soup.find(
                class_=re.compile(r"(location|address|property[-_]?location)", re.I)
            )
            if location_candidate:
                meta["address"] = self._clean_text(location_candidate.get_text(" ", strip=True))

            if not meta["price"]:
                price_match = re.search(
                    r"(\d[\d,]*(?:\.\d+)?\s*(?:LKR|USD)|SOLD OUT|Per Unit Upwards|PER PERCH UPWARDS)",
                    full_text,
                    re.I,
                )
                if price_match:
                    meta["price"] = self._clean_text(price_match.group(1))

            beds_match = re.search(r"(\d+)\s*bed(?:room)?s?", full_text, re.I)
            baths_match = re.search(r"(\d+)\s*bath(?:room)?s?", full_text, re.I)
            sqft_match = re.search(
                r"(\d[\d,]*(?:\.\d+)?)\s*(?:sq\s*\.?\s*ft|sqft|square\s*feet)", full_text, re.I
            )
            if beds_match:
                meta["bedrooms"] = beds_match.group(1)
            if baths_match:
                meta["bathrooms"] = baths_match.group(1)
            if sqft_match:
                meta["sqft"] = sqft_match.group(1)

            amenity_candidates = soup.find_all(
                class_=re.compile(r"(amenit|facilit|feature)", re.I)
            )
            amenities: List[str] = []
            for block in amenity_candidates:
                text = self._clean_text(block.get_text(" ", strip=True))
                if text and len(text) > 3:
                    amenities.append(text)
            if amenities:
                meta["amenities"] = ", ".join(self._dedupe_preserve(amenities)[:10])

            agent_tag = soup.find(class_=re.compile(r"(agent|broker|contact[-_]?person)", re.I))
            if agent_tag:
                meta["agent"] = self._clean_text(agent_tag.get_text(" ", strip=True))
        except Exception as exc:
            logger.warning("Property metadata extraction error: %s", exc)

        return meta

    def _extract_internal_links(self, soup: BeautifulSoup, url: str) -> List[str]:
        """Extract crawlable internal links."""
        links: List[str] = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag.get("href", "")
            normalized = self._normalize_url(href, current_url=url, keep_page_query=True)
            if not normalized:
                continue
            if self._is_internal(normalized) and normalized != url:
                links.append(normalized)
        return self._dedupe_preserve(links)

    def _extract_media_assets(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract media URLs and image-text hints useful for RAG."""
        map_urls: List[str] = []
        video_urls: List[str] = []
        brochure_urls: List[str] = []
        floor_plan_image_urls: List[str] = []
        image_text_hints: List[str] = []
        api_endpoints: List[str] = []

        for iframe in soup.find_all("iframe", src=True):
            src = self._absolutize_url(iframe.get("src", ""), current_url=url)
            if not src:
                continue
            src_lower = src.lower()
            if "google.com/maps" in src_lower or "maps.google" in src_lower:
                map_urls.append(src)
            if "youtube.com/embed/" in src_lower or "youtu.be/" in src_lower:
                video_urls.append(src)
            if src_lower.endswith(".pdf"):
                brochure_urls.append(src)

        for tag in soup.select("[data-video-id]"):
            video_id = (tag.get("data-video-id") or "").strip()
            if not video_id:
                continue
            if video_id.isdigit() and len(video_id) > 12:
                video_urls.append(f"https://www.tiktok.com/@primelands/video/{video_id}")
            else:
                video_urls.append(f"https://www.youtube.com/watch?v={video_id}")

        for a_tag in soup.find_all("a", href=True):
            href_raw = a_tag.get("href", "")
            href = self._absolutize_url(href_raw, current_url=url)
            if not href:
                continue
            lower = href.lower()
            if any(key in lower for key in ("youtube.com", "youtu.be", "tiktok.com")):
                video_urls.append(href)
            if lower.endswith(".pdf"):
                brochure_urls.append(href)
            if "google.com/maps" in lower or "maps.google" in lower:
                map_urls.append(href)

        floor_keywords = ("floor", "plan", "master", "parking", "unit")
        for img_tag in soup.find_all("img"):
            src = self._absolutize_url(img_tag.get("src", ""), current_url=url)
            if not src:
                continue
            alt_text = self._clean_text(img_tag.get("alt", ""))
            class_values = img_tag.get("class", [])
            class_text = " ".join(class_values) if isinstance(class_values, list) else ""
            descriptor = " ".join(
                [
                    (img_tag.get("id") or ""),
                    class_text,
                    src,
                    alt_text,
                ]
            ).lower()
            if any(keyword in descriptor for keyword in floor_keywords):
                floor_plan_image_urls.append(src)
            if alt_text and not _NOISE_LINE_PATTERN.match(alt_text) and self._is_useful_image_hint(alt_text):
                image_text_hints.append(alt_text)
            file_name = urlparse(src).path.rsplit("/", 1)[-1]
            if any(keyword in file_name.lower() for keyword in floor_keywords):
                normalized_name = re.sub(
                    r"[_\-]+", " ", re.sub(r"\.[a-z0-9]+$", "", file_name, flags=re.I)
                )
                if self._is_useful_image_hint(normalized_name):
                    image_text_hints.append(normalized_name)

        scripts_text = "\n".join(
            s.get_text(" ", strip=True) for s in soup.find_all("script") if s.get_text(strip=True)
        )
        for endpoint in re.findall(
            r"https://www\.primelands\.lk/[A-Za-z0-9_\-\/]+", scripts_text
        ):
            if any(key in endpoint for key in ("inquire_now", "brochure_form", "get-floor-plans")):
                api_endpoints.append(endpoint)

        return {
            "map_urls": self._dedupe_preserve(map_urls),
            "video_urls": self._dedupe_preserve(video_urls),
            "brochure_urls": self._dedupe_preserve(brochure_urls),
            "floor_plan_image_urls": self._dedupe_preserve(floor_plan_image_urls),
            "image_text_hints": self._dedupe_preserve(image_text_hints),
            "api_endpoints": self._dedupe_preserve(api_endpoints),
        }

    def _extract_content_lines(self, soup: BeautifulSoup) -> List[str]:
        """Extract meaningful textual lines while removing layout noise."""
        working = BeautifulSoup(str(soup), "html.parser")

        for tag in working(["script", "style", "noscript", "template", "svg"]):
            tag.decompose()

        for selector in (
            "nav",
            "header",
            "footer",
            "aside",
            "form",
            ".modal",
            ".overlay",
            ".main_navbar",
            ".breadcrumb_row",
            ".header_lang",
            ".toggle_menu",
            ".ai-assistant",
            ".grecaptcha-badge",
            ".scroll_top",
            "#overlay",
            "#toggle",
        ):
            for node in working.select(selector):
                node.decompose()

        lines: List[str] = []
        text_counter: Counter = Counter()

        for node in working.find_all(
            ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "span", "strong"]
        ):
            text = self._clean_text(node.get_text(" ", strip=True))
            if not text:
                continue
            if len(text) < 3 and not re.fullmatch(r"\d[\d,+]*", text):
                continue
            if _NOISE_LINE_PATTERN.match(text):
                continue
            if text in _NOISE_HEADINGS:
                continue

            text_counter[text] += 1
            if text_counter[text] > 3:
                continue

            if node.name in {"span", "strong"}:
                if node.find(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "span", "strong"]):
                    continue
                if not self._is_signal_text(text):
                    continue

            if node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                level = int(node.name[-1])
                line = f"{'#' * level} {text}"
            elif node.name == "li":
                line = f"- {text}"
            else:
                line = text

            if lines and lines[-1] == line:
                continue
            lines.append(line)

        return lines

    def _is_not_found_page(self, status_code: Optional[int], title: str, content: str) -> bool:
        if status_code and status_code >= 400:
            return True
        lowered_title = title.lower()
        lowered_content = content.lower()
        if lowered_title == "404":
            return True
        if "page not found" in lowered_content and "we are sorry" in lowered_content:
            return True
        return False

    # ------------------------------------------------------------------
    # Content extraction
    # ------------------------------------------------------------------

    def extract_content(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract clean text content + metadata from a rendered page."""
        title_raw = soup.title.string if soup.title else ""
        title = self._clean_text(title_raw) if title_raw else (url.rstrip("/").split("/")[-1] or "Untitled")

        headings = self._dedupe_preserve(
            [
                self._clean_text(h.get_text(" ", strip=True))
                for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
                if self._clean_text(h.get_text(" ", strip=True))
            ]
        )

        page_type = self._detect_page_type(url)
        links = self._extract_internal_links(soup, url)
        media = self._extract_media_assets(soup, url)
        property_meta = self._extract_property_metadata(soup, url, page_type)

        lines = self._extract_content_lines(soup)
        content = "\n\n".join(lines).strip()

        media_lines: List[str] = []
        if media["map_urls"]:
            media_lines.append("## Map URLs")
            media_lines.extend([f"- {u}" for u in media["map_urls"][:10]])
        if media["video_urls"]:
            media_lines.append("## Video URLs")
            media_lines.extend([f"- {u}" for u in media["video_urls"][:15]])
        if media["brochure_urls"]:
            media_lines.append("## Brochure URLs")
            media_lines.extend([f"- {u}" for u in media["brochure_urls"][:10]])
        if media["floor_plan_image_urls"]:
            media_lines.append("## Floor Plan Image URLs")
            media_lines.extend([f"- {u}" for u in media["floor_plan_image_urls"][:25]])
        if media["image_text_hints"]:
            media_lines.append("## Image Text Hints")
            media_lines.extend([f"- {hint}" for hint in media["image_text_hints"][:40]])

        if media_lines:
            content = f"{content}\n\n" + "\n".join(media_lines) if content else "\n".join(media_lines)

        return {
            "title": title,
            "headings": headings,
            "content": content,
            "links": links,
            "page_type": page_type,
            "language": self._detect_language(url),
            **property_meta,
            **media,
        }

    # ------------------------------------------------------------------
    # Async crawl core
    # ------------------------------------------------------------------

    async def _crawl_page(self, page: Page, url: str, depth: int) -> Optional[Dict[str, Any]]:
        """Fetch and extract a single page."""
        try:
            logger.info("[depth=%d] Crawling: %s", depth, url)
            response = await page.goto(url, wait_until="domcontentloaded", timeout=60_000)

            try:
                await page.wait_for_selector("body", timeout=10_000)
                await page.wait_for_timeout(2_000)
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(1_000)
            except Exception:
                await page.wait_for_timeout(3_000)

            html = await page.content()
            soup = BeautifulSoup(html, "html.parser")
            doc = self.extract_content(soup, url)
            doc["url"] = url
            doc["depth_level"] = depth
            status_code = response.status if response else None

            if self._is_not_found_page(status_code, doc["title"], doc["content"]):
                logger.debug("Skipping 404/invalid page: %s", url)
                return None

            if len(doc["content"]) < _MIN_CONTENT_LENGTH:
                logger.debug(
                    "Skipping %s: content too short (%d chars)", url, len(doc["content"])
                )
                return None

            logger.info(
                "Saved %s | %d chars | %d links | maps=%d videos=%d",
                url,
                len(doc["content"]),
                len(doc["links"]),
                len(doc.get("map_urls", [])),
                len(doc.get("video_urls", [])),
            )
            return doc
        except Exception as exc:
            err = str(exc)
            if "404" in err or "net::ERR_" in err:
                logger.warning("Page not found, skipping: %s", url)
            else:
                logger.error("Error crawling %s: %s", url, err[:250], exc_info=True)
            return None

    async def crawl_async(
        self,
        start_urls: List[str],
        request_delay: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """BFS crawl using Playwright for rendered content."""
        delay = request_delay if request_delay is not None else self.request_delay

        seed_urls = [self._normalize_url(url) for url in start_urls]
        seed_urls = [url for url in seed_urls if url]
        base_root = self._normalize_url(self.base_url)
        en_home = self._normalize_url(f"{self.base_url}/en")
        if not seed_urls:
            if en_home:
                seed_urls.append(en_home)
        else:
            should_add_en = any(seed == base_root for seed in seed_urls)
            if should_add_en and en_home and en_home not in seed_urls:
                seed_urls.append(en_home)

        queue: deque = deque((url, 0) for url in self._dedupe_preserve(seed_urls))

        async with async_playwright() as playwright:
            browser: Browser = await playwright.chromium.launch(headless=True)
            try:
                page: Page = await browser.new_page()
                page.set_default_timeout(30_000)

                while queue and len(self.documents) < self.max_pages:
                    url, depth = queue.popleft()
                    if depth > self.max_depth or not self.should_crawl(url):
                        continue

                    self.visited.add(url)
                    doc = await self._crawl_page(page, url, depth)
                    if doc:
                        self.documents.append(doc)
                        if depth < self.max_depth:
                            queued_urls = {item[0] for item in queue}
                            for link in doc["links"]:
                                normalized = self._normalize_url(link, current_url=url)
                                if (
                                    normalized
                                    and normalized not in self.visited
                                    and normalized not in queued_urls
                                    and self.should_crawl(normalized)
                                ):
                                    queue.append((normalized, depth + 1))
                                    queued_urls.add(normalized)

                    logger.info(
                        "Progress: %d saved | %d visited | %d queued",
                        len(self.documents),
                        len(self.visited),
                        len(queue),
                    )
                    await asyncio.sleep(delay)
            finally:
                await browser.close()

        if len(self.documents) >= self.max_pages and queue:
            logger.warning(
                "Crawl stopped at max_pages=%d with %d URLs still queued. "
                "Increase max_pages for full coverage.",
                self.max_pages,
                len(queue),
            )

        logger.info(
            "Crawl complete: %d documents collected from %d visited URLs",
            len(self.documents),
            len(self.visited),
        )
        return self.documents

    # ------------------------------------------------------------------
    # Synchronous entry point
    # ------------------------------------------------------------------

    def crawl(
        self,
        start_urls: List[str],
        request_delay: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Synchronous wrapper around ``crawl_async`` for notebooks."""
        delay = request_delay if request_delay is not None else self.request_delay

        if platform.system() == "Windows":

            def _run() -> List[Dict[str, Any]]:
                policy_cls = getattr(asyncio, "WindowsProactorEventLoopPolicy", None)
                loop = policy_cls().new_event_loop() if policy_cls else asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(self.crawl_async(start_urls, delay))
                finally:
                    loop.close()

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(_run).result()

        try:
            loop = asyncio.get_running_loop()
            try:
                import nest_asyncio  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "nest_asyncio is required when running inside Jupyter on non-Windows. "
                    "Install it with: pip install nest_asyncio"
                ) from exc
            nest_asyncio.apply(loop)
            return loop.run_until_complete(self.crawl_async(start_urls, delay))
        except RuntimeError:
            return asyncio.run(self.crawl_async(start_urls, delay))


__all__ = ["PrimeLandsWebCrawler"]
