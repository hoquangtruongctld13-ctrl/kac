import asyncio
import json
import os
import re
import random
import secrets
import codecs
import sys
import time
import uuid
import logging
import argparse
from typing import Any, AsyncGenerator, Optional
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("MiniGemini")
logger.setLevel(logging.DEBUG)


# =============================================================================
# Constants
# =============================================================================

ENDPOINT_INIT = "https://gemini.google.com/app"
ENDPOINT_GENERATE = "https://gemini.google.com/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
ENDPOINT_BATCH = "https://gemini.google.com/_/BardChatUi/data/batchexecute"
ENDPOINT_ROTATE = "https://accounts.google.com/RotateCookies"

BASE_HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
    "Host": "gemini.google.com",
    "Origin": "https://gemini.google.com",
    "Referer": "https://gemini.google.com/",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
    "X-Same-Domain": "1",
}

MODELS = {
    "gemini-3.1-pro": {
        "x-goog-ext-525001261-jspb": '[1,null,null,null,"e6fa609c3fa255c0",null,null,0,[4],null,null,2]',
        "x-goog-ext-73010989-jspb": "[0]",
        "x-goog-ext-73010990-jspb": "[0]",
    },
    "gemini-3.0-flash": {
        "x-goog-ext-525001261-jspb": '[1,null,null,null,"fbb127bbb056c959",null,null,0,[4],null,null,1]',
        "x-goog-ext-73010989-jspb": "[0]",
        "x-goog-ext-73010990-jspb": "[0]",
    },
    "gemini-3.0-flash-thinking": {
        "x-goog-ext-525001261-jspb": '[1,null,null,null,"5bf011840784117a",null,null,0,[4],null,null,1]',
        "x-goog-ext-73010989-jspb": "[0]",
        "x-goog-ext-73010990-jspb": "[0]",
    },
    "default": {},
}

MODEL_ALIASES = {
    "gemini-pro": "gemini-3.1-pro",
    "gemini-flash": "gemini-3.0-flash",
    "gemini-2.5-pro": "gemini-3.1-pro",
    "gemini-2.5-flash": "gemini-3.0-flash",
    "gemini-2.0-flash": "gemini-3.0-flash",
}

# Auto-fallback: if pro quota exhausted across all cookies, use flash
MODEL_FALLBACK = {
    "gemini-3.1-pro": "gemini-3.0-flash",
}

# RPC IDs for batch execute
RPC_LIST_GEMS = "CNgdBe"
RPC_CREATE_GEM = "oMH3Zd"
RPC_DELETE_GEM = "UXcSJb"

LENGTH_MARKER_RE = re.compile(r"(\d+)\n")


# =============================================================================
# Helpers
# =============================================================================

def safe_get(data: Any, path: list[int], default: Any = None) -> Any:
    """Safely navigate nested list/dict structure."""
    current = data
    for key in path:
        try:
            if isinstance(key, int) and isinstance(current, list) and -len(current) <= key < len(current):
                current = current[key]
            elif isinstance(key, str) and isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        except (IndexError, KeyError, TypeError):
            return default
    return current if current is not None else default


def parse_frames(content: str) -> tuple[list[Any], str]:
    """Parse Google's length-prefixed framing protocol."""
    pos = 0
    total = len(content)
    frames = []

    while pos < total:
        while pos < total and content[pos].isspace():
            pos += 1
        if pos >= total:
            break

        match = LENGTH_MARKER_RE.match(content, pos=pos)
        if not match:
            break

        length_str = match.group(1)
        length = int(length_str)
        start = match.start() + len(length_str)

        char_count = 0
        units = 0
        while units < length and (start + char_count) < total:
            ch = content[start + char_count]
            u = 2 if ord(ch) > 0xFFFF else 1
            if units + u > length:
                break
            units += u
            char_count += 1

        if units < length:
            break

        end = start + char_count
        chunk = content[start:end].strip()
        pos = end

        if not chunk:
            continue

        try:
            parsed = json.loads(chunk)
            if isinstance(parsed, list):
                frames.extend(parsed)
            else:
                frames.append(parsed)
        except json.JSONDecodeError:
            continue

    return frames, content[pos:]


def extract_full_response(frames: list) -> dict:
    """
    Extract FULL response payload from parsed frames.
    Returns: text, thoughts, metadata, images, error, raw_candidates
    """
    result = {
        "text": "",
        "thoughts": "",
        "metadata": [],
        "images": [],
        "candidates": [],
        "error": None,
        "done": False,
    }

    for part in frames:
        error_code = safe_get(part, [5, 2, 0, 1, 0])
        if error_code:
            error_msgs = {
                1037: "Usage limit exceeded. Wait a few minutes or switch model.",
                1050: "Model inconsistent with conversation history.",
                1052: "Model header invalid. Update model headers.",
                1060: "IP temporarily blocked. Use proxy or wait.",
                1013: "Temporary error. Retry.",
            }
            result["error"] = error_msgs.get(error_code, f"API error code: {error_code}")
            return result

        inner_str = safe_get(part, [2])
        if not isinstance(inner_str, str):
            continue

        try:
            inner = json.loads(inner_str)
        except json.JSONDecodeError:
            continue

        meta = safe_get(inner, [1])
        if meta:
            result["metadata"] = meta

        # Check completion
        context_str = safe_get(inner, [25])
        if isinstance(context_str, str):
            result["done"] = True

        candidates = safe_get(inner, [4], [])
        if not isinstance(candidates, list):
            continue

        for candidate in candidates:
            if not isinstance(candidate, list):
                continue

            rcid = safe_get(candidate, [0], "")
            text = safe_get(candidate, [1, 0], "")

            if isinstance(text, str):
                text = re.sub(r"http://googleusercontent\.com/\w+/\d+\n*", "", text)

            thoughts = safe_get(candidate, [37, 0, 0], "")

            # Images
            web_images = []
            img_list = safe_get(candidate, [12, 1], [])
            if isinstance(img_list, list):
                for img in img_list:
                    url = safe_get(img, [0, 0, 0])
                    if url:
                        web_images.append({
                            "url": url,
                            "title": safe_get(img, [7, 0], ""),
                            "alt": safe_get(img, [0, 4], ""),
                        })

            gen_images = []
            gen_list = safe_get(candidate, [12, 7, 0], [])
            if isinstance(gen_list, list):
                for gi in gen_list:
                    url = safe_get(gi, [0, 3, 3])
                    if url:
                        gen_images.append({"url": url, "alt": safe_get(gi, [3, 5, 0], "")})

            cand_data = {
                "rcid": rcid,
                "text": text,
                "thoughts": thoughts,
                "web_images": web_images,
                "generated_images": gen_images,
            }
            result["candidates"].append(cand_data)

            # Keep longest text/thoughts as main
            if isinstance(text, str) and len(text) > len(result["text"]):
                result["text"] = text
            if isinstance(thoughts, str) and len(thoughts) > len(result["thoughts"]):
                result["thoughts"] = thoughts
            if web_images:
                result["images"].extend(web_images)

    return result


# =============================================================================
# MiniGeminiClient
# =============================================================================

class MiniGeminiClient:
    """Lightweight Gemini client — no browser, pure HTTP/2."""

    def __init__(self, proxy: str | None = None):
        self.proxy = proxy
        self.cookies = httpx.Cookies()
        self.access_token: str | None = None
        self.build_label: str | None = None
        self.session_id: str | None = None
        self.client: httpx.AsyncClient | None = None
        self._reqid = random.randint(10000, 99999)
        self._refresh_task: asyncio.Task | None = None
        self._name = ""
        self._gems_cache: dict[str, str] = {}
        # Per-cookie tracking
        self.status: str = "init"  # init | alive | rate_limited | expired | error
        self.request_count: int = 0
        self.last_used: float = 0
        self.last_error: str | None = None
        self.added_at: float = time.time()
        self._cooldown_until: float = 0  # for rate limiting
        self._consecutive_empty: int = 0  # track consecutive empty responses

    # ---- Cookie Management ----

    def load_cookies_from_file(self, path: str) -> bool:
        """Load cookies from a Playwright/Camoufox auth JSON file."""
        try:
            with open(path) as f:
                data = json.load(f)

            count = 0
            for cookie in data.get("cookies", []):
                name = cookie.get("name", "")
                value = cookie.get("value", "")
                domain = cookie.get("domain", "")
                if value and ("google.com" in domain):
                    self.cookies.set(name, value, domain=".google.com")
                    count += 1

            self._name = Path(path).stem
            psid = self.cookies.get("__Secure-1PSID", domain=".google.com")
            if not psid:
                logger.error(f"[{self._name}] Missing __Secure-1PSID!")
                return False
            logger.info(f"[{self._name}] Loaded {count} cookies")
            return True
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")
            return False

    def load_cookies_direct(self, secure_1psid: str, secure_1psidts: str = "",
                            extra_cookies: dict | None = None, name: str = "direct"):
        """Load cookies by value."""
        self._name = name
        self.cookies.set("__Secure-1PSID", secure_1psid, domain=".google.com")
        if secure_1psidts:
            self.cookies.set("__Secure-1PSIDTS", secure_1psidts, domain=".google.com")
        if extra_cookies:
            for k, v in extra_cookies.items():
                if v:
                    self.cookies.set(k, v, domain=".google.com")

    async def init(self) -> bool:
        """Initialize: fetch SNlM0e access token."""
        try:
            async with httpx.AsyncClient(http2=True, proxy=self.proxy, follow_redirects=True) as tmp:
                resp = await tmp.get("https://www.google.com")
                if resp.status_code == 200:
                    self.cookies.update(resp.cookies)

            async with httpx.AsyncClient(
                http2=True, proxy=self.proxy, follow_redirects=True,
                headers=BASE_HEADERS, cookies=self.cookies,
            ) as tmp:
                resp = await tmp.get(ENDPOINT_INIT)
                resp.raise_for_status()
                self.cookies.update(tmp.cookies)

            snlm0e = re.search(r'"SNlM0e":\s*"(.*?)"', resp.text)
            cfb2h = re.search(r'"cfb2h":\s*"(.*?)"', resp.text)
            fdrfje = re.search(r'"FdrFJe":\s*"(.*?)"', resp.text)

            if not (snlm0e or cfb2h or fdrfje):
                logger.error(f"[{self._name}] Failed to get access token — cookies may be invalid")
                return False

            self.access_token = snlm0e.group(1) if snlm0e else ""
            self.build_label = cfb2h.group(1) if cfb2h else None
            self.session_id = fdrfje.group(1) if fdrfje else None

            self.client = httpx.AsyncClient(
                http2=True,
                timeout=httpx.Timeout(connect=30, read=600, write=30, pool=30),
                proxy=self.proxy,
                follow_redirects=True, headers=BASE_HEADERS, cookies=self.cookies,
            )

            logger.info(f"[{self._name}] ✅ Initialized (token={'yes' if self.access_token else 'no'}, bl={'yes' if self.build_label else 'no'})")
            return True
        except Exception as e:
            logger.error(f"[{self._name}] Init failed: {e}")
            return False

    async def _refresh_cookies(self):
        """Refresh __Secure-1PSIDTS via RotateCookies."""
        async with httpx.AsyncClient(http2=True, proxy=self.proxy) as tmp:
            resp = await tmp.post(
                ENDPOINT_ROTATE,
                headers={"Content-Type": "application/json"},
                cookies=self.cookies,
                content='[000,"-0000000000000000000"]',
            )
            if resp.status_code == 401:
                logger.error(f"[{self._name}] Auth expired! Re-init needed.")
                return False
            resp.raise_for_status()

            new_ts = resp.cookies.get("__Secure-1PSIDTS")
            if new_ts:
                self.cookies.set("__Secure-1PSIDTS", new_ts, domain=".google.com")
                if self.client:
                    self.client.cookies.set("__Secure-1PSIDTS", new_ts, domain=".google.com")
                logger.debug(f"[{self._name}] 🔄 Cookie refreshed")
                return True
            return False

    async def _auto_refresh_loop(self, interval: float = 540):
        """Background loop: refresh cookies every `interval` seconds."""
        while True:
            await asyncio.sleep(interval)
            try:
                ok = await self._refresh_cookies()
                if not ok:
                    # Try full re-init
                    logger.warning(f"[{self._name}] Refresh failed, re-initializing...")
                    await self.init()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"[{self._name}] Refresh error: {e}")

    def start_auto_refresh(self, interval: float = 540):
        """Start background cookie refresh."""
        if self._refresh_task:
            self._refresh_task.cancel()
        self._refresh_task = asyncio.create_task(self._auto_refresh_loop(interval))

    # ---- Batch Execute (for Gems) ----

    async def _batch_execute(self, rpc_id: str, payload: str, identifier: str = "") -> str:
        """Execute a batch RPC call. Returns response text."""
        if not self.client:
            raise RuntimeError("Client not initialized")

        _reqid = self._reqid
        self._reqid += 100000

        serialized = [rpc_id, payload, None, identifier or "generic"]

        params = {
            "rpcids": rpc_id,
            "_reqid": _reqid,
            "rt": "c",
            "source-path": "/app",
        }
        if self.build_label:
            params["bl"] = self.build_label
        if self.session_id:
            params["f.sid"] = self.session_id

        resp = await self.client.post(
            ENDPOINT_BATCH,
            params=params,
            data={
                "at": self.access_token,
                "f.req": json.dumps([[serialized]]),
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Batch execute failed: HTTP {resp.status_code}")

        self.cookies.update(self.client.cookies)
        return resp.text

    # ---- Gems (System Instructions) ----

    async def list_gems(self) -> list[dict]:
        """List available Gems (system instructions)."""
        results = []

        # Custom gems
        text = await self._batch_execute(RPC_LIST_GEMS, "[2,[\"en\"],0]", "custom")
        frames, _ = parse_frames(text.lstrip(")]}'\n"))
        for part in frames:
            inner_str = safe_get(part, [2])
            if not isinstance(inner_str, str):
                continue
            try:
                inner = json.loads(inner_str)
                gems_list = safe_get(inner, [2], [])
                for gem in gems_list:
                    if isinstance(gem, list) and len(gem) >= 3:
                        gid = gem[0]
                        name = safe_get(gem, [1, 0], "")
                        desc = safe_get(gem, [1, 1], "")
                        prompt = safe_get(gem, [2, 0], "")
                        results.append({"id": gid, "name": name, "description": desc, "prompt": prompt, "custom": True})
                        self._gems_cache[name.lower()] = gid
            except json.JSONDecodeError:
                continue

        # System gems
        text2 = await self._batch_execute(RPC_LIST_GEMS, "[3,[\"en\"],0]", "system")
        frames2, _ = parse_frames(text2.lstrip(")]}'\n"))
        for part in frames2:
            inner_str = safe_get(part, [2])
            if not isinstance(inner_str, str):
                continue
            try:
                inner = json.loads(inner_str)
                gems_list = safe_get(inner, [2], [])
                for gem in gems_list:
                    if isinstance(gem, list) and len(gem) >= 2:
                        gid = gem[0]
                        name = safe_get(gem, [1, 0], "")
                        results.append({"id": gid, "name": name, "custom": False})
                        self._gems_cache[name.lower()] = gid
            except json.JSONDecodeError:
                continue

        return results

    async def create_gem(self, name: str, prompt: str, description: str = "") -> str:
        """Create a custom Gem (system instruction). Returns gem_id."""
        payload = json.dumps([
            [name, description, prompt, None, None, None, None, None, 0, None, 1, None, None, None, []]
        ])

        text = await self._batch_execute(RPC_CREATE_GEM, payload)
        frames, _ = parse_frames(text.lstrip(")]}'\n"))

        for part in frames:
            inner_str = safe_get(part, [2])
            if not isinstance(inner_str, str):
                continue
            try:
                inner = json.loads(inner_str)
                gem_id = safe_get(inner, [0])
                if gem_id:
                    self._gems_cache[name.lower()] = gem_id
                    logger.info(f"[{self._name}] 📋 Gem created: {name} ({gem_id})")
                    return gem_id
            except json.JSONDecodeError:
                continue

        raise RuntimeError("Failed to create gem")

    async def get_or_create_gem(self, system_instruction: str) -> str:
        """Get existing gem for this instruction, or create one. Returns gem_id."""
        # Hash the instruction to create a unique but deterministic name
        import hashlib
        instr_hash = hashlib.md5(system_instruction.encode()).hexdigest()[:8]
        gem_name = f"sys_{instr_hash}"

        # Check cache first
        if gem_name.lower() in self._gems_cache:
            return self._gems_cache[gem_name.lower()]

        # List gems to check
        gems = await self.list_gems()
        for gem in gems:
            if gem.get("name", "").lower() == gem_name.lower():
                return gem["id"]

        # Create new
        return await self.create_gem(gem_name, system_instruction, "Auto-created system instruction")

    # ---- Generate Content ----

    async def generate(
        self,
        prompt: str,
        model: str = "default",
        system_instruction: str = "",
        chat_metadata: list | None = None,
    ) -> dict:
        """Generate content. Returns full response dict."""
        if not self.client:
            return {"text": "", "thoughts": "", "error": "Client not initialized", "metadata": []}

        model_key = MODEL_ALIASES.get(model, model)
        model_headers = MODELS.get(model_key, MODELS["default"])

        # System instruction: prepend to prompt (proven reliable)
        if system_instruction:
            prompt = f"[System Instruction]: {system_instruction}\n\n[User]: {prompt}"

        _reqid = self._reqid
        self._reqid += 100000

        message_content = [prompt, 0, None, None, None, None, 0]
        inner_req = [None] * 69
        inner_req[0] = message_content
        inner_req[2] = chat_metadata or ["", "", "", None, None, None, None, None, None, ""]
        inner_req[7] = 1
        inner_req[1] = ["en"]
        inner_req[6] = [0]
        inner_req[10] = 1
        inner_req[11] = 0
        inner_req[17] = [[0]]
        inner_req[18] = 0
        inner_req[27] = 1
        inner_req[30] = [4]
        inner_req[41] = [1]
        inner_req[53] = 0
        inner_req[61] = []
        inner_req[68] = 1

        uuid_val = str(uuid.uuid4())
        inner_req[59] = uuid_val

        request_headers = {
            **model_headers,
            "x-goog-ext-525005358-jspb": f'["{uuid_val}",1]',
        }

        params = {"_reqid": _reqid, "rt": "c"}
        if self.build_label:
            params["bl"] = self.build_label
        if self.session_id:
            params["f.sid"] = self.session_id

        request_data = {
            "at": self.access_token,
            "f.req": json.dumps([None, json.dumps(inner_req)]),
        }

        # Streaming POST with watchdog + completion detection
        result = {"text": "", "thoughts": "", "metadata": [], "images": [], "candidates": [], "error": None, "done": False}
        best_result = None  # Track longest text across attempts
        WATCHDOG_TIMEOUT = 30  # seconds before declaring zombie stream
        MAX_RETRIES = 5
        RETRY_DELAYS = [2, 5, 5, 10, 10]  # exponential backoff

        for attempt in range(MAX_RETRIES):
            all_frames = []
            is_completed = False
            is_final_chunk = False
            has_candidates = False
            frame_count = 0

            # Per-request client — avoids cross-request interference
            req_client = httpx.AsyncClient(
                http2=True,
                timeout=httpx.Timeout(connect=30, read=600, write=30, pool=30),
                follow_redirects=True,
                headers=BASE_HEADERS,
                cookies=self.cookies,
            )
            try:
                async with req_client.stream(
                    "POST", ENDPOINT_GENERATE,
                    params=params, headers=request_headers, data=request_data,
                ) as response:
                    if response.status_code != 200:
                        logger.error(f"[{self._name}] HTTP {response.status_code}")
                        return {"text": "", "thoughts": "", "error": f"HTTP {response.status_code}", "metadata": []}

                    self.cookies.update(req_client.cookies)
                    buffer = ""
                    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    last_progress = time.time()

                    async for chunk in response.aiter_bytes():
                        buffer += decoder.decode(chunk, final=False)
                        if buffer.startswith(")]}'"):
                            buffer = buffer[4:].lstrip()
                        frames, buffer = parse_frames(buffer)
                        if frames:
                            all_frames.extend(frames)
                            frame_count += len(frames)
                            last_progress = time.time()
                        else:
                            # Watchdog: detect zombie stream
                            if time.time() - last_progress > WATCHDOG_TIMEOUT:
                                logger.warning(f"[{self._name}] Stream stalled for {WATCHDOG_TIMEOUT}s, breaking")
                                break

                    # Final flush
                    buffer += decoder.decode(b"", final=True)
                    if buffer.strip():
                        frames, _ = parse_frames(buffer)
                        all_frames.extend(frames)
                        frame_count += len(frames)

            except httpx.ReadTimeout:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(f"[{self._name}] Timeout attempt {attempt+1}/{MAX_RETRIES}, retry in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
                break
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(f"[{self._name}] Stream error: {type(e).__name__}: {e}, retry in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
                break
            finally:
                await req_client.aclose()

            # Parse all frames — detect completion signals
            result = {"text": "", "thoughts": "", "metadata": [], "images": [], "candidates": [], "error": None, "done": False}
            
            for part in all_frames:
                error_code = safe_get(part, [5, 2, 0, 1, 0])
                if error_code:
                    error_msgs = {
                        1037: "Usage limit exceeded",
                        1050: "Model inconsistent",
                        1052: "Model header invalid",
                        1060: "IP temporarily blocked",
                        1013: "Temporary error",
                    }
                    result["error"] = error_msgs.get(error_code, f"API error code: {error_code}")
                    logger.error(f"[{self._name}] API error: {result['error']}")
                    return result

                inner_str = safe_get(part, [2])
                if not isinstance(inner_str, str):
                    continue

                try:
                    inner = json.loads(inner_str)
                except json.JSONDecodeError:
                    continue

                meta = safe_get(inner, [1])
                if meta:
                    result["metadata"] = meta

                # Check completion via context string (inner[25])
                context_str = safe_get(inner, [25])
                if isinstance(context_str, str):
                    is_completed = True

                candidates = safe_get(inner, [4], [])
                if not isinstance(candidates, list):
                    continue

                for candidate in candidates:
                    if not isinstance(candidate, list):
                        continue

                    rcid = safe_get(candidate, [0], "")
                    text = safe_get(candidate, [1, 0], "")

                    if isinstance(text, str):
                        text = re.sub(r"http://googleusercontent\.com/\w+/\d+\n*", "", text)

                    thoughts = safe_get(candidate, [37, 0, 0], "")

                    # Detect final chunk — TWO signals (from gemini_webapi):
                    # 1. candidate[2] is a list (contains continuation data)
                    # 2. candidate[8][0] == 2 (finished generating flag)
                    cand_2 = safe_get(candidate, [2])
                    cand_8_0 = safe_get(candidate, [8, 0], 1)
                    if isinstance(cand_2, list) or cand_8_0 == 2:
                        is_final_chunk = True

                    has_candidates = True

                    # Images
                    web_images = []
                    img_list = safe_get(candidate, [12, 1], [])
                    if isinstance(img_list, list):
                        for img in img_list:
                            url = safe_get(img, [0, 0, 0])
                            if url:
                                web_images.append({"url": url, "title": safe_get(img, [7, 0], ""), "alt": safe_get(img, [0, 4], "")})

                    gen_images = []
                    gen_list = safe_get(candidate, [12, 7, 0], [])
                    if isinstance(gen_list, list):
                        for gi in gen_list:
                            url = safe_get(gi, [0, 3, 3])
                            if url:
                                gen_images.append({"url": url, "alt": safe_get(gi, [3, 5, 0], "")})

                    cand_data = {"rcid": rcid, "text": text, "thoughts": thoughts, "web_images": web_images, "generated_images": gen_images}
                    result["candidates"].append(cand_data)

                    if isinstance(text, str) and len(text) > len(result["text"]):
                        result["text"] = text
                    if isinstance(thoughts, str) and len(thoughts) > len(result["thoughts"]):
                        result["thoughts"] = thoughts
                    if web_images:
                        result["images"].extend(web_images)

            result["done"] = is_completed or is_final_chunk
            text_len = len(result.get("text", ""))

            # Debug log
            logger.debug(
                f"[{self._name}] Attempt {attempt+1}/{MAX_RETRIES}: "
                f"frames={frame_count}, text={text_len}chars, "
                f"completed={is_completed}, final_chunk={is_final_chunk}, "
                f"has_candidates={has_candidates}"
            )

            # Track best result
            if best_result is None or text_len > len(best_result.get("text", "")):
                best_result = result

            # Return immediately on API error
            if result.get("error"):
                return result

            # ✅ Stream completed — either done flag or final chunk detected
            if is_completed or is_final_chunk:
                logger.info(
                    f"[{self._name}] ✅ Stream complete "
                    f"(completed={is_completed}, final_chunk={is_final_chunk}, "
                    f"{text_len} chars, {frame_count} frames)"
                )
                return result

            # ❌ Stream truncated — has text but not complete
            if text_len > 0 and not (is_completed or is_final_chunk):
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(
                        f"[{self._name}] ⚠️ TRUNCATED: {text_len} chars, "
                        f"completed={is_completed}, final_chunk={is_final_chunk}, "
                        f"attempt {attempt+1}/{MAX_RETRIES}, retry in {delay}s..."
                    )
                    _reqid = self._reqid
                    self._reqid += 100000
                    params["_reqid"] = _reqid
                    uuid_val = str(uuid.uuid4())
                    inner_req[59] = uuid_val
                    request_headers["x-goog-ext-525005358-jspb"] = f'["{uuid_val}",1]'
                    request_data["f.req"] = json.dumps([None, json.dumps(inner_req)])
                    await asyncio.sleep(delay)
                    continue

            # ❌ Empty response — no text at all
            if text_len == 0:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(
                        f"[{self._name}] ⚠️ EMPTY: 0 chars, "
                        f"frames={frame_count}, candidates={has_candidates}, "
                        f"attempt {attempt+1}/{MAX_RETRIES}, retry in {delay}s..."
                    )
                    _reqid = self._reqid
                    self._reqid += 100000
                    params["_reqid"] = _reqid
                    uuid_val = str(uuid.uuid4())
                    inner_req[59] = uuid_val
                    request_headers["x-goog-ext-525005358-jspb"] = f'["{uuid_val}",1]'
                    request_data["f.req"] = json.dumps([None, json.dumps(inner_req)])
                    await asyncio.sleep(delay)
                    continue

        # Return best result across all attempts
        if best_result and best_result.get("text"):
            logger.info(
                f"[{self._name}] Returning best result after {MAX_RETRIES} attempts: "
                f"{len(best_result['text'])} chars (done={best_result.get('done', False)})"
            )
            return best_result

        logger.warning(f"[{self._name}] All {MAX_RETRIES} attempts failed, returning empty")
        return result

    async def generate_stream(
        self,
        prompt: str,
        model: str = "default",
        system_instruction: str = "",
        chat_metadata: list | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Generate with streaming — yields partial results with text_delta."""
        if not self.client:
            yield {"text": "", "text_delta": "", "error": "Not initialized", "done": True}
            return

        model_key = MODEL_ALIASES.get(model, model)
        model_headers = MODELS.get(model_key, MODELS["default"])

        # System instruction: prepend to prompt
        if system_instruction:
            prompt = f"[System Instruction]: {system_instruction}\n\n[User]: {prompt}"

        _reqid = self._reqid
        self._reqid += 100000

        message_content = [prompt, 0, None, None, None, None, 0]
        inner_req = [None] * 69
        inner_req[0] = message_content
        inner_req[2] = chat_metadata or ["", "", "", None, None, None, None, None, None, ""]
        inner_req[7] = 1
        inner_req[1] = ["en"]
        inner_req[6] = [0]
        inner_req[10] = 1
        inner_req[11] = 0
        inner_req[17] = [[0]]
        inner_req[18] = 0
        inner_req[27] = 1
        inner_req[30] = [4]
        inner_req[41] = [1]
        inner_req[53] = 0
        inner_req[61] = []
        inner_req[68] = 1

        uuid_val = str(uuid.uuid4())
        inner_req[59] = uuid_val

        request_headers = {
            **model_headers,
            "x-goog-ext-525005358-jspb": f'["{uuid_val}",1]',
        }

        params = {"_reqid": _reqid, "rt": "c"}
        if self.build_label:
            params["bl"] = self.build_label
        if self.session_id:
            params["f.sid"] = self.session_id

        request_data = {
            "at": self.access_token,
            "f.req": json.dumps([None, json.dumps(inner_req)]),
        }

        last_text = ""
        last_thought = ""

        try:
            async with self.client.stream(
                "POST", ENDPOINT_GENERATE,
                params=params, headers=request_headers, data=request_data,
            ) as response:
                if response.status_code != 200:
                    yield {"text": "", "text_delta": "", "error": f"HTTP {response.status_code}", "done": True}
                    return

                self.cookies.update(self.client.cookies)
                buffer = ""

                async for chunk in response.aiter_text():
                    buffer += chunk
                    if buffer.startswith(")]}'"):
                        buffer = buffer[4:].lstrip()

                    frames, buffer = parse_frames(buffer)
                    result = extract_full_response(frames)

                    if result.get("error"):
                        yield {**result, "text_delta": "", "done": True}
                        return

                    if result["text"] and result["text"] != last_text:
                        delta = result["text"][len(last_text):] if result["text"].startswith(last_text) else result["text"]
                        thought_delta = ""
                        if result["thoughts"] and result["thoughts"] != last_thought:
                            thought_delta = result["thoughts"][len(last_thought):] if result["thoughts"].startswith(last_thought) else result["thoughts"]
                            last_thought = result["thoughts"]
                        last_text = result["text"]

                        yield {
                            "text": result["text"],
                            "text_delta": delta,
                            "thoughts": result["thoughts"],
                            "thoughts_delta": thought_delta,
                            "metadata": result["metadata"],
                            "images": result["images"],
                            "candidates": result["candidates"],
                            "done": False,
                            "error": None,
                        }

            yield {
                "text": last_text, "text_delta": "", "thoughts": last_thought,
                "done": True, "error": None, "metadata": [], "images": [], "candidates": [],
            }
        except Exception as e:
            yield {"text": last_text, "text_delta": "", "error": str(e), "done": True}

    async def _reset_connection(self):
        """Close and recreate HTTP transport without re-fetching tokens."""
        if self.client:
            try:
                await self.client.aclose()
            except Exception:
                pass
        self.client = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(connect=30, read=600, write=30, pool=30),
            follow_redirects=True,
            headers=BASE_HEADERS,
            cookies=self.cookies,
        )
        logger.info(f"[{self._name}] HTTP connection reset")

    async def close(self):
        if self._refresh_task:
            self._refresh_task.cancel()
        if self.client:
            await self.client.aclose()


# =============================================================================
# Multi-Account Pool (with smart rotation & status tracking)
# =============================================================================

RATE_LIMIT_CODES = {1037, 1060}
RATE_LIMIT_COOLDOWN = 60  # seconds
EMPTY_THRESHOLD = 3  # consecutive empty responses before marking unhealthy
EMPTY_COOLDOWN = 120  # seconds to wait before retrying unhealthy cookie


class GeminiPool:
    """Pool of clients with smart rotation, status tracking, and admin API."""

    def __init__(self, proxy: str | None = None, refresh_interval: float = 540, serverless: bool = False):
        self.proxy = proxy
        self.refresh_interval = refresh_interval
        self.serverless = serverless
        self.clients: dict[str, MiniGeminiClient] = {}  # name -> client
        self._lock = asyncio.Lock()
        self._rotation_idx = 0
        self._total_requests = 0
        self._start_time = time.time()
        self._paused = False
        self._last_request_time: float = time.time()
        self._idle_cleanup_task: asyncio.Task | None = None

    async def add_from_file(self, path: str, name: str = "") -> bool:
        if not name:
            name = Path(path).stem
        client = MiniGeminiClient(proxy=self.proxy)
        if not client.load_cookies_from_file(path):
            return False
        if not await client.init():
            client.status = "error"
            client.last_error = "Init failed"
            return False
        client.status = "alive"
        client.start_auto_refresh(self.refresh_interval)
        self.clients[name] = client
        return True

    async def add_from_cookies(self, name: str, secure_1psid: str,
                                secure_1psidts: str = "", extra: dict | None = None) -> bool:
        client = MiniGeminiClient(proxy=self.proxy)
        client.load_cookies_direct(secure_1psid, secure_1psidts, extra, name=name)
        if not await client.init():
            client.status = "error"
            client.last_error = "Init failed"
            return False
        client.status = "alive"
        client.start_auto_refresh(self.refresh_interval)
        self.clients[name] = client
        return True

    async def add_from_auth_json(self, name: str, auth_data: dict) -> bool:
        """Add from auth JSON — supports both formats:
        1. Playwright: {"cookies": [{"name":"...", "value":"...", "domain":"..."}]}
        2. Flat:       {"__Secure-1PSID": "value", "__Secure-1PSIDTS": "value", ...}
        """
        client = MiniGeminiClient(proxy=self.proxy)
        count = 0

        if "cookies" in auth_data and isinstance(auth_data["cookies"], list):
            # Playwright / Camoufox format
            for cookie in auth_data["cookies"]:
                cname = cookie.get("name", "")
                value = cookie.get("value", "")
                domain = cookie.get("domain", "")
                if value and ("google.com" in domain):
                    client.cookies.set(cname, value, domain=".google.com")
                    count += 1
        else:
            # Flat format: {"__Secure-1PSID": "val", ...}
            for cname, value in auth_data.items():
                if isinstance(value, str) and value:
                    client.cookies.set(cname, value, domain=".google.com")
                    count += 1

        if count == 0:
            return False
        client._name = name
        if not await client.init():
            client.status = "error"
            client.last_error = "Init failed"
            return False
        client.status = "alive"
        if not self.serverless:
            client.start_auto_refresh(self.refresh_interval)
        self.clients[name] = client
        return True

    async def remove(self, name: str) -> bool:
        if name not in self.clients:
            return False
        await self.clients[name].close()
        del self.clients[name]
        return True

    def _get_healthy_client(self) -> tuple[str, MiniGeminiClient] | None:
        """Get next healthy client using round-robin."""
        names = list(self.clients.keys())
        if not names:
            return None
        now = time.time()
        n = len(names)
        for i in range(n):
            idx = (self._rotation_idx + i) % n
            name = names[idx]
            client = self.clients[name]
            if client.status in ("expired", "error"):
                continue
            if client.status in ("rate_limited", "unhealthy") and now < client._cooldown_until:
                continue
            if client.status in ("rate_limited", "unhealthy") and now >= client._cooldown_until:
                client.status = "alive"
                if hasattr(client, '_consecutive_empty'):
                    client._consecutive_empty = 0
            self._rotation_idx = (idx + 1) % n
            return name, client
        return None

    def _mark_rate_limited(self, name: str, error_code: int | None = None):
        if name in self.clients:
            c = self.clients[name]
            c.status = "rate_limited"
            c._cooldown_until = time.time() + RATE_LIMIT_COOLDOWN
            c.last_error = f"Rate limited (code={error_code})"
            logger.warning(f"[{name}] ⚠️ Rate limited, cooldown {RATE_LIMIT_COOLDOWN}s")

    def _mark_expired(self, name: str):
        if name in self.clients:
            c = self.clients[name]
            c.status = "expired"
            c.last_error = "Cookie expired"
            logger.error(f"[{name}] 💀 Cookie expired")

    def _mark_empty(self, name: str):
        """Track consecutive empty responses. Mark unhealthy after threshold."""
        if name in self.clients:
            c = self.clients[name]
            if not hasattr(c, '_consecutive_empty'):
                c._consecutive_empty = 0
            c._consecutive_empty += 1
            if c._consecutive_empty >= EMPTY_THRESHOLD:
                c.status = "unhealthy"
                c._cooldown_until = time.time() + EMPTY_COOLDOWN
                c.last_error = f"Consecutive empty responses ({c._consecutive_empty}x)"
                logger.warning(
                    f"[{name}] 🩸 Marked unhealthy after {c._consecutive_empty} consecutive empties, "
                    f"cooldown {EMPTY_COOLDOWN}s"
                )

    def _mark_success(self, name: str):
        """Reset empty counter on successful response."""
        if name in self.clients:
            c = self.clients[name]
            if hasattr(c, '_consecutive_empty'):
                c._consecutive_empty = 0
            c.status = "alive"
            c.last_error = None

    async def _try_generate(self, prompt: str, model: str,
                            system_instruction: str = "", **kwargs) -> dict:
        """Try all cookies for a given model. Returns result or error dict."""
        tried: set[str] = set()
        for _ in range(len(self.clients)):
            async with self._lock:
                pair = self._get_healthy_client()
                if not pair:
                    break
                name, client = pair
                if name in tried:
                    break
                tried.add(name)

            result = await client.generate(prompt, model=model, system_instruction=system_instruction, **kwargs)
            client.request_count += 1
            client.last_used = time.time()
            self._total_requests += 1

            error = result.get("error", "")
            if error:
                is_rate_limit = False
                for code in RATE_LIMIT_CODES:
                    if str(code) in error:
                        self._mark_rate_limited(name, code)
                        is_rate_limit = True
                        break
                if is_rate_limit:
                    continue
                if "401" in error or "expired" in error.lower():
                    self._mark_expired(name)
                    continue

            # Check for empty response (0 chars, not done) — cookie may be bad
            text = result.get("text", "")
            done = result.get("done", False)
            if not text and not done and not error:
                self._mark_empty(name)
                logger.warning(f"[{name}] Empty response, trying next cookie...")
                continue  # Try next cookie!

            # Success — reset empty counter
            self._mark_success(name)
            return result

        return {"text": "", "error": "_all_exhausted", "thoughts": "", "metadata": []}

    async def generate(self, prompt: str, model: str = "default",
                       system_instruction: str = "", **kwargs) -> dict:
        if self._paused:
            return {"text": "", "error": "Server is paused", "thoughts": "", "metadata": []}

        result = await self._try_generate(prompt, model=model, system_instruction=system_instruction, **kwargs)

        # Auto-fallback: if all cookies exhausted on a Pro model, try Flash
        if result.get("error") == "_all_exhausted" and model in MODEL_FALLBACK:
            fallback = MODEL_FALLBACK[model]
            logger.warning(f"🔄 All cookies exhausted for {model}, falling back to {fallback}")
            result = await self._try_generate(prompt, model=fallback, system_instruction=system_instruction, **kwargs)
            if not result.get("error") or result["error"] != "_all_exhausted":
                result["_fallback"] = fallback
                return result

        if result.get("error") == "_all_exhausted":
            return {"text": "", "error": "No healthy cookies available", "thoughts": "", "metadata": []}

        return result

    def get_status(self) -> dict:
        now = time.time()
        uptime = int(now - self._start_time)
        h, m = divmod(uptime // 60, 60)
        cookies = []
        for name, c in self.clients.items():
            cookies.append({
                "name": name,
                "status": c.status,
                "requests": c.request_count,
                "last_used": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(c.last_used)) if c.last_used else None,
                "last_error": c.last_error,
                "added_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(c.added_at)),
                "cooldown_remaining": max(0, int(c._cooldown_until - now)) if c.status == "rate_limited" else 0,
            })
        alive = sum(1 for c in self.clients.values() if c.status == "alive")
        return {
            "server_status": "paused" if self._paused else "running",
            "uptime": f"{h}h {m}m",
            "total_requests": self._total_requests,
            "healthy_cookies": alive,
            "total_cookies": len(self.clients),
            "cookies": cookies,
        }

    async def cleanup_all(self):
        """Remove all cookies and close all clients (serverless cleanup)."""
        names = list(self.clients.keys())
        for name in names:
            await self.clients[name].close()
            del self.clients[name]
        self._rotation_idx = 0
        logger.info(f"🧹 Cleaned up {len(names)} cookie(s) (serverless mode)")

    async def close(self):
        for c in self.clients.values():
            await c.close()


# =============================================================================
# OpenAI-Compatible Server + Admin API
# =============================================================================

async def run_server(pool: GeminiPool, host: str = "0.0.0.0", port: int = 2048):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
    import uvicorn

    SERVERLESS_IDLE_TIMEOUT = 300  # 5 minutes idle → auto cleanup

    app = FastAPI(title="Mini Gemini API", version="4.0.0")
    _server_ref: list = [None]

    class Message(BaseModel):
        role: str
        content: Optional[object] = None

    class ChatRequest(BaseModel):
        model: str = "gemini-3.0-flash"
        messages: list[Message]
        stream: bool = False

    class AddCookieRequest(BaseModel):
        name: str
        secure_1psid: str = ""
        secure_1psidts: str = ""
        extra_cookies: dict | None = None
        auth_json: dict | None = None

    class ServerControlRequest(BaseModel):
        action: str  # pause, resume, shutdown

    @app.get("/health")
    async def health():
        return pool.get_status()

    @app.get("/v1/models")
    async def list_models():
        all_models = list(MODELS.keys()) + list(MODEL_ALIASES.keys())
        return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "google"} for m in all_models if m != "default"]}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        if pool._paused:
            raise HTTPException(503, "Server is paused")
        if pool.serverless and len(pool.clients) == 0:
            raise HTTPException(503, "No cookies loaded. Send cookies via POST /serverless/init first.")
        pool._last_request_time = time.time()
        req_id = secrets.token_hex(6)
        system_parts: list[str] = []
        prompt_parts: list[str] = []
        for msg in req.messages:
            content = msg.content if isinstance(msg.content, str) else ""
            if isinstance(msg.content, list):
                content = " ".join(str(p.get("text", "")) for p in msg.content if isinstance(p, dict))
            if msg.role == "system":
                system_parts.append(content)
            elif msg.role == "user":
                prompt_parts.append(content)
            elif msg.role == "assistant":
                prompt_parts.append(f"[Previous Assistant Response]: {content}")
        system_instruction = "\n".join(system_parts)
        prompt = "\n\n".join(prompt_parts) if prompt_parts else "Hello"
        model = req.model
        logger.info(f"[{req_id}] 🚀 {model} | system={'yes' if system_instruction else 'no'} | prompt={len(prompt)} chars")
        result = await pool.generate(prompt, model=model, system_instruction=system_instruction)
        if result.get("error"):
            logger.warning(f"[{req_id}] ❌ {result['error']}")
            raise HTTPException(502, f"Gemini error: {result['error']}")
        content = result.get("text", "")
        thoughts = result.get("thoughts", "")
        images = result.get("images", [])
        actual_model = result.get("_fallback", model)
        if actual_model != model:
            logger.warning(f"[{req_id}] 🔄 Fallback: {model} → {actual_model}")
        logger.info(f"[{req_id}] ✅ {len(content)} chars | thoughts={len(thoughts)} | images={len(images)}")
        return JSONResponse({
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": actual_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content,
                **({"reasoning_content": thoughts} if thoughts else {})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": max(1, len(content) // 4),
                      "total_tokens": max(1, (len(prompt) + len(content)) // 4)},
            "gemini_extra": {"images": images, "candidates": result.get("candidates", []), "metadata": result.get("metadata", []),
                             **(  {"fallback_from": model} if actual_model != model else {})},
        })

    # ---- Admin: Cookie Management ----
    @app.get("/admin/cookies")
    async def list_cookies():
        s = pool.get_status()
        return {"cookies": s["cookies"], "healthy": s["healthy_cookies"], "total": s["total_cookies"]}

    @app.post("/admin/cookies")
    async def add_cookie(req: AddCookieRequest):
        if req.name in pool.clients:
            raise HTTPException(409, f"Cookie '{req.name}' already exists")
        if req.auth_json:
            ok = await pool.add_from_auth_json(req.name, req.auth_json)
        elif req.secure_1psid:
            ok = await pool.add_from_cookies(req.name, req.secure_1psid, req.secure_1psidts, req.extra_cookies)
        else:
            raise HTTPException(400, "Provide 'auth_json' or 'secure_1psid'")
        if not ok:
            raise HTTPException(500, f"Failed to init cookie '{req.name}'")
        return {"ok": True, "name": req.name, "status": pool.clients[req.name].status}

    @app.delete("/admin/cookies/{name}")
    async def delete_cookie(name: str):
        if not await pool.remove(name):
            raise HTTPException(404, f"Cookie '{name}' not found")
        return {"ok": True, "removed": name}

    # ---- Admin: Server Control ----
    @app.get("/admin/server")
    async def server_status():
        return pool.get_status()

    @app.post("/admin/server")
    async def server_control(req: ServerControlRequest):
        if req.action == "pause":
            pool._paused = True
            return {"ok": True, "status": "paused"}
        elif req.action == "resume":
            pool._paused = False
            return {"ok": True, "status": "running"}
        elif req.action == "shutdown":
            pool._paused = True
            await pool.close()
            if _server_ref[0]:
                _server_ref[0].should_exit = True
            return {"ok": True, "status": "shutting_down"}
        else:
            raise HTTPException(400, f"Unknown action: {req.action}")

    # ---- Serverless Endpoints ----
    if pool.serverless:
        class ServerlessInitRequest(BaseModel):
            cookies: dict | list | None = None  # auth_json format
            name: str = ""  # optional session name

        async def _idle_cleanup_loop():
            """Background task: auto-cleanup cookies after idle timeout."""
            while True:
                await asyncio.sleep(30)  # check every 30s
                if len(pool.clients) == 0:
                    continue
                idle = time.time() - pool._last_request_time
                if idle > SERVERLESS_IDLE_TIMEOUT:
                    logger.info(f"⏰ Idle for {int(idle)}s, auto-cleanup...")
                    await pool.cleanup_all()

        # Start idle watcher as background task
        _idle_task: list = [None]

        @app.on_event("startup")
        async def _start_idle_watcher():
            _idle_task[0] = asyncio.create_task(_idle_cleanup_loop())

        @app.post("/serverless/init")
        async def serverless_init(req: ServerlessInitRequest):
            """Accept cookies from control server, init session. No persistence."""
            # Clean previous session
            if len(pool.clients) > 0:
                await pool.cleanup_all()

            name = req.name or f"session_{secrets.token_hex(4)}"
            auth_data = {}

            if isinstance(req.cookies, list):
                # Playwright format: [{"name": "..", "value": "..", "domain": ".."}]
                auth_data = {"cookies": req.cookies}
            elif isinstance(req.cookies, dict):
                # Could be {"cookies": [...]} or flat {"__Secure-1PSID": "val"}
                auth_data = req.cookies
            else:
                raise HTTPException(400, "Provide 'cookies' as dict or list")

            ok = await pool.add_from_auth_json(name, auth_data)
            if not ok:
                raise HTTPException(500, f"Failed to init session '{name}'")

            pool._last_request_time = time.time()
            logger.info(f"🚀 Serverless session '{name}' initialized with {len(pool.clients)} cookie(s)")
            return {
                "ok": True,
                "session": name,
                "status": pool.clients[name].status,
                "idle_timeout": SERVERLESS_IDLE_TIMEOUT,
            }

        @app.post("/serverless/cleanup")
        async def serverless_cleanup():
            """Explicitly cleanup all cookies. Called when batch is done."""
            count = len(pool.clients)
            await pool.cleanup_all()
            return {"ok": True, "cleaned": count}

        @app.get("/serverless/status")
        async def serverless_status():
            idle = time.time() - pool._last_request_time
            return {
                "mode": "serverless",
                "active_sessions": len(pool.clients),
                "idle_seconds": int(idle),
                "idle_timeout": SERVERLESS_IDLE_TIMEOUT,
                "total_requests": pool._total_requests,
            }

    # ---- Banner ----
    mode = "Serverless (fly.io)" if pool.serverless else "Production"
    logger.info("")
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info(f"║   Mini Gemini API v4.0 ({mode}){'║':>{46-25-len(mode)}}")
    logger.info("║                                              ║")
    logger.info(f"║   Port: {port:<37}║")
    if pool.serverless:
        logger.info("║   Mode: Serverless (no auto-refresh)        ║")
        logger.info(f"║   Idle timeout: {SERVERLESS_IDLE_TIMEOUT}s{'':<27}║")
    else:
        logger.info(f"║   Accounts: {len(pool.clients):<33}║")
        logger.info("║   Auto-refresh: every 9 min                 ║")
    logger.info("║                                              ║")
    logger.info("║   POST /v1/chat/completions                  ║")
    logger.info("║   GET  /v1/models    | GET /health           ║")
    logger.info("║                                              ║")
    if pool.serverless:
        logger.info("║   POST /serverless/init     (send cookies)   ║")
        logger.info("║   POST /serverless/cleanup  (clear cookies)  ║")
        logger.info("║   GET  /serverless/status   (session info)   ║")
    else:
        logger.info("║   GET  /admin/cookies     (list)             ║")
        logger.info("║   POST /admin/cookies     (add)              ║")
        logger.info("║   DEL  /admin/cookies/:n  (remove)           ║")
    logger.info("║   GET  /admin/server      (status)           ║")
    logger.info("║   POST /admin/server      (pause/resume/off) ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info("")

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    _server_ref[0] = server
    await server.serve()


# =============================================================================
# CLI
# =============================================================================

async def main():
    parser = argparse.ArgumentParser(description="Mini Gemini Client v4 (Production)")
    parser.add_argument("--auth-dir", default=None)
    parser.add_argument("--auth", action="append", default=[])
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--serverless", action="store_true", help="Serverless mode for fly.io (no auto-refresh, ephemeral cookies)")
    parser.add_argument("--port", type=int, default=2048)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--model", default="gemini-3.0-flash")
    parser.add_argument("--system", default="", help="System instruction")
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--refresh-interval", type=float, default=540)
    args = parser.parse_args()

    # Serverless mode: --serverless implies --server
    if args.serverless:
        args.server = True

    pool = GeminiPool(proxy=args.proxy, refresh_interval=args.refresh_interval, serverless=args.serverless)

    # In serverless mode, don't load any cookies — wait for /serverless/init
    if not args.serverless:
        if args.auth:
            for af in args.auth:
                await pool.add_from_file(af)
        if args.auth_dir:
            for fn in sorted(os.listdir(args.auth_dir)):
                if fn.endswith(".json"):
                    await pool.add_from_file(os.path.join(args.auth_dir, fn))

        if not args.auth and not args.auth_dir:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(script_dir)
            for subdir in ["data/auth_profiles/active", "data/auth_profiles/saved"]:
                d = os.path.join(project_root, subdir)
                if os.path.exists(d):
                    for fn in sorted(os.listdir(d)):
                        if fn.endswith(".json"):
                            await pool.add_from_file(os.path.join(d, fn))
                    if len(pool.clients) > 0:
                        break

    if args.server:
        if not args.serverless and len(pool.clients) == 0:
            logger.warning("⚠️ No accounts loaded. Add via POST /admin/cookies")
        await run_server(pool, host=args.host, port=args.port)
    else:
        if len(pool.clients) == 0:
            logger.error("❌ No accounts loaded!")
            sys.exit(1)
        print(f"\n🤖 Mini Gemini Chat | Model: {args.model} | Accounts: {len(pool.clients)}")
        while True:
            try:
                prompt = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt or prompt.lower() == "exit":
                break
            result = await pool.generate(prompt, model=args.model, system_instruction=args.system)
            if result.get("error"):
                print(f"❌ {result['error']}")
            else:
                print(f"Gemini: {result.get('text', '')}\n")

    await pool.close()


if __name__ == "__main__":
    asyncio.run(main())

