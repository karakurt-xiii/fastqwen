"""Chrome CDP bridge for FastQwen PC Use (DOM refs + bodyPreview + Playwright actions)."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

CDP_PORT = 9222
CDP_URL = f"http://127.0.0.1:{CDP_PORT}"
ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT_DIR / "fq_chrome_profile"

JS_SNAPSHOT = r"""(maxRefs) => {
  const prev = document.querySelectorAll('[data-fq-ref]');
  for (const el of prev) el.removeAttribute('data-fq-ref');

  const vw = window.innerWidth || 1;
  const vh = window.innerHeight || 1;
  const dpr = window.devicePixelRatio || 1;
  const borderX = Math.max(0, (window.outerWidth - vw) / 2);
  const topBar = Math.max(0, window.outerHeight - vh - borderX);
  const vpLeftCss = (window.screenX || 0) + borderX;
  const vpTopCss = (window.screenY || 0) + topBar;

  const sel = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    '[role="button"]',
    '[role="link"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[role="option"]',
    '[role="textbox"]',
    '[contenteditable="true"]',
    '[onclick]',
    '[tabindex]:not([tabindex="-1"])'
  ].join(',');

  const nodes = Array.from(document.querySelectorAll(sel));
  const refs = [];
  const seenPos = [];

  for (const el of nodes) {
    if (refs.length >= maxRefs) break;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) {
      continue;
    }
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6) continue;
    if (r.bottom <= 2 || r.top >= vh - 2 || r.right <= 2 || r.left >= vw - 2) continue;

    const cxCss = r.left + r.width / 2;
    const cyCss = r.top + r.height / 2;
    if (seenPos.some(p => Math.abs(p[0] - cxCss) < 12 && Math.abs(p[1] - cyCss) < 10)) {
      continue;
    }

    let label = (
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.getAttribute('title') ||
      el.innerText ||
      el.textContent ||
      el.getAttribute('value') ||
      ''
    ).replace(/\s+/g, ' ').trim();

    if (!label && el.tagName === 'INPUT') {
      label = el.getAttribute('name') || el.getAttribute('type') || 'input';
    }
    if (!label && !el.getAttribute('href')) continue;
    if (label.length > 72) label = label.slice(0, 72) + '...';

    let href = '';
    if (el.tagName === 'A') {
      href = el.getAttribute('href') || '';
      if (href && !href.startsWith('javascript:') && !href.startsWith('#')) {
        try { href = new URL(href, location.href).href; } catch {}
      } else {
        href = '';
      }
      if (href.length > 58) href = href.slice(0, 58) + '...';
    }

    const ref = 'e' + (refs.length + 1);
    el.setAttribute('data-fq-ref', ref);
    seenPos.push([cxCss, cyCss]);

    const role = (el.getAttribute('role') || el.tagName.toLowerCase());
    refs.push({
      ref,
      role,
      name: label || href || role,
      href,
      left_css: r.left,
      top_css: r.top,
      right_css: r.right,
      bottom_css: r.bottom,
    });
  }

  // Collect visible H1/H2 headings first (so opened cards/articles/modals always appear at the top of bodyPreview!)
  const seenLines = new Set();
  const bodyLines = [];
  let totalChars = 0;
  for (const h of document.querySelectorAll('h1, h2')) {
    const txt = (h.innerText || '').replace(/\s+/g, ' ').trim();
    if (!txt || txt.length < 2 || seenLines.has(txt)) continue;
    const r = h.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
    seenLines.add(txt);
    bodyLines.push('## ' + txt);
    totalChars += txt.length + 4;
  }
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const txt = (node.nodeValue || '').replace(/\s+/g, ' ').trim();
    if (!txt || txt.length < 2 || seenLines.has(txt)) continue;
    if (!/[A-Za-zА-Яа-яЁё0-9]/.test(txt)) continue;
    const parent = node.parentElement;
    if (!parent) continue;
    const tag = parent.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || parent.closest('svg')) continue;
    const r = parent.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
    const st = window.getComputedStyle(parent);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') === 0) continue;
    seenLines.add(txt);
    bodyLines.push(txt);
    totalChars += txt.length + 1;
    if (totalChars >= 1000) break;
  }
  // Append visible external / phone / messenger links (universal for maps, search engines, directories, profiles)
  const extLinks = [];
  const seenHref = new Set();
  const hostNow = (location.hostname || '').replace(/^www\./, '');
  for (const a of document.querySelectorAll('a[href]')) {
    const href = a.href || '';
    if (!href || seenHref.has(href)) continue;
    const isTel = href.startsWith('tel:') || href.startsWith('mailto:');
    let isExt = false;
    if (!isTel && href.startsWith('http')) {
      try {
        const h = new URL(href).hostname.replace(/^www\./, '');
        if (h && h !== hostNow && !h.endsWith('.' + hostNow)) isExt = true;
      } catch {}
    }
    if (!isTel && !isExt) continue;
    const r = a.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
    seenHref.add(href);
    const lbl = (a.innerText || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 32);
    extLinks.push((lbl ? lbl + ': ' : '') + href.slice(0, 72));
    if (extLinks.length >= 12) break;
  }
  const linksBlock = extLinks.length ? ('\n[Ссылки на экране]:\n' + extLinks.join('\n')) : '';
  const bodyPreview = (bodyLines.join('\n').slice(0, 720) + linksBlock).slice(0, 1200);

  return {
    url: location.href,
    title: document.title || '',
    has_focus: document.hasFocus(),
    dpr,
    vp_left_css: vpLeftCss,
    vp_top_css: vpTopCss,
    body_preview: bodyPreview,
    refs,
  };
}"""


def is_cdp_open(port: int = CDP_PORT, timeout: float = 0.08) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def find_chrome_exe() -> Optional[str]:
    candidates = [
        os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), r"Google\Chrome\Application\chrome.exe"),
        os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), r"Google\Chrome\Application\chrome.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def get_monitor_bounds(monitor_idx: int) -> Optional[Tuple[int, int, int, int]]:
    if not monitor_idx or monitor_idx <= 0:
        return None
    try:
        import mss
        with mss.mss() as sct:
            if 1 <= monitor_idx < len(sct.monitors):
                m = sct.monitors[monitor_idx]
                return (int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"]))
    except Exception:
        pass
    return None


def _find_chrome_hwnd_by_title(title: str) -> int:
    try:
        import ctypes
        user32 = ctypes.windll.user32
        target = (title or "").strip().lower()
        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _cb(hwnd, _lp):
            if not user32.IsWindowVisible(hwnd):
                return True
            cls_buf = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls_buf, 64)
            if cls_buf.value != "Chrome_WidgetWin_1":
                return True
            t_len = user32.GetWindowTextLengthW(hwnd)
            if t_len <= 0:
                return True
            t_buf = ctypes.create_unicode_buffer(t_len + 1)
            user32.GetWindowTextW(hwnd, t_buf, t_len + 1)
            txt = t_buf.value.lower()
            if "fq-chat" in txt:
                return True
            if target and target in txt:
                found.insert(0, hwnd)
            else:
                found.append(hwnd)
            return True

        user32.EnumWindows(_cb, 0)
        return int(found[0]) if found else 0
    except Exception:
        return 0


def _move_page_to_bounds(page: Any, bounds: Optional[Tuple[int, int, int, int]]) -> None:
    if not bounds or page is None:
        return
    l, t, w, h = bounds
    moved_win32 = False
    try:
        title = ""
        try:
            title = page.title() or ""
        except Exception:
            pass
        hwnd = _find_chrome_hwnd_by_title(title)
        if hwnd:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            try:
                user32.SetProcessDpiAwarenessContext(-4)  # PER_MONITOR_AWARE_V2
            except Exception:
                pass
            rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                cx = (rect.left + rect.right) // 2
                cy = (rect.top + rect.bottom) // 2
                if l <= cx < l + w and t <= cy < t + h:
                    return
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetWindowPos(hwnd, 0, l + 16, t + 16, max(640, w - 32), max(480, h - 32), 0x0044)
            user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
            moved_win32 = True
    except Exception:
        pass
    if moved_win32:
        return
    try:
        cdp = page.context.new_cdp_session(page)
        win = cdp.send("Browser.getWindowForTarget")
        wid = win.get("windowId")
        if wid is not None:
            cdp.send("Browser.setWindowBounds", {
                "windowId": wid,
                "bounds": {"windowState": "normal"},
            })
            cdp.send("Browser.setWindowBounds", {
                "windowId": wid,
                "bounds": {"left": l, "top": t, "width": w, "height": h, "windowState": "normal"},
            })
            cdp.send("Browser.setWindowBounds", {
                "windowId": wid,
                "bounds": {"windowState": "maximized"},
            })
        cdp.detach()
    except Exception:
        pass


def launch_chrome_cdp(url: Optional[str] = None, port: int = CDP_PORT, bounds: Optional[Tuple[int, int, int, int]] = None) -> bool:
    if is_cdp_open(port):
        if bounds:
            try:
                from playwright.sync_api import sync_playwright
                with sync_playwright() as pw:
                    browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=2000)
                    page = _pick_active_page(browser)
                    if page is not None:
                        _move_page_to_bounds(page, bounds)
                        page.bring_to_front()
            except Exception:
                pass
        return True
    exe = find_chrome_exe()
    if not exe:
        return False
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={PROFILE_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if bounds:
        cmd.append(f"--window-position={bounds[0]},{bounds[1]}")
        cmd.append(f"--window-size={bounds[2]},{bounds[3]}")
    if url:
        cmd.append(url)
    else:
        cmd.append("about:blank")
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
    )
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        if is_cdp_open(port, timeout=0.12):
            time.sleep(0.25)
            if bounds:
                try:
                    from playwright.sync_api import sync_playwright
                    with sync_playwright() as pw:
                        browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=2000)
                        page = _pick_active_page(browser)
                        if page is not None:
                            _move_page_to_bounds(page, bounds)
                except Exception:
                    pass
            return True
        time.sleep(0.15)
    return False


def _is_ignored_url(url: str) -> bool:
    u = (url or "").lower()
    if not u:
        return True
    if u.startswith(("chrome://", "devtools://", "chrome-extension://", "edge://")):
        return True
    if "127.0.0.1:8080" in u or "localhost:8080" in u or ":8080" in u and "fq-chat" in u:
        return True
    return False


def _pick_active_page(browser: Any, fg_title: str = "") -> Any:
    pages = []
    for ctx in browser.contexts:
        for pg in ctx.pages:
            pages.append(pg)
    if not pages:
        return None

    clean_fg = fg_title.replace(" - Google Chrome", "").replace(" — Google Chrome", "").strip().lower()
    candidates = [p for p in pages if not _is_ignored_url(p.url)]
    if not candidates:
        candidates = pages

    if clean_fg and "fq-chat" not in clean_fg:
        for p in reversed(candidates):
            try:
                if clean_fg in (p.title() or "").lower():
                    return p
            except Exception:
                pass

    for p in reversed(candidates):
        try:
            if p.evaluate("() => document.hasFocus()"):
                return p
        except Exception:
            pass

    return candidates[-1]


def snapshot_active_tab(fg_title: str = "", max_refs: int = 48) -> Optional[Dict[str, Any]]:
    if not is_cdp_open():
        return None
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=1500)
            page = _pick_active_page(browser, fg_title)
            if page is None:
                return None
            data = page.evaluate(JS_SNAPSHOT, max_refs)
            return data
    except Exception:
        return None


def cdp_open_url(url: str, bounds: Optional[Tuple[int, int, int, int]] = None) -> Tuple[bool, str]:
    already = is_cdp_open()
    if not already:
        if not launch_chrome_cdp(url, bounds=bounds):
            return False, "chrome_cdp launch failed"
        # Wait briefly for initial navigation to settle
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=2500)
                page = _pick_active_page(browser)
                if page is not None:
                    try:
                        page.wait_for_load_state("domcontentloaded", timeout=7000)
                    except Exception:
                        pass
                    _move_page_to_bounds(page, bounds)
                    try:
                        page.bring_to_front()
                    except Exception:
                        pass
        except Exception:
            pass
        return True, f"opened {url} (Chrome CDP)"

    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=2000)
            ctx = browser.contexts[0] if browser.contexts else browser.new_context()
            target_page = None
            # Reuse blank tab or current non-FQ-Chat tab on same domain
            for p in reversed(ctx.pages):
                if (
                    p.url == "about:blank"
                    or p.url.startswith("chrome://new-tab")
                    or (not _is_ignored_url(p.url) and url.split("/")[2:3] == p.url.split("/")[2:3])
                ):
                    target_page = p
                    break
            if target_page is None:
                target_page = ctx.new_page()
            _move_page_to_bounds(target_page, bounds)
            try:
                target_page.bring_to_front()
            except Exception:
                pass
            target_page.goto(url, wait_until="domcontentloaded", timeout=12000)
            try:
                target_page.wait_for_timeout(450)
            except Exception:
                pass
            return True, f"opened {url} (CDP)"
    except Exception as e:
        return False, f"cdp open_url err: {e}"


def cdp_execute_action(action: Dict[str, Any], t: str, ref: Optional[str], fg_title: str = "") -> Tuple[bool, str]:
    if not is_cdp_open():
        return False, "cdp closed"
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(CDP_URL, timeout=2000)
            page = _pick_active_page(browser, fg_title)
            if page is None:
                return False, "no CDP page"
            try:
                page.bring_to_front()
            except Exception:
                pass

            if ref:
                loc = page.locator(f'[data-fq-ref="{ref}"]').first
                if loc.count() == 0:
                    return False, f"CDP ref {ref} not found on page"
                if t in ("click", "double_click", "right_click"):
                    try:
                        loc.scroll_into_view_if_needed(timeout=1200)
                    except Exception:
                        pass
                    if t == "click":
                        loc.click(timeout=2500)
                    elif t == "double_click":
                        loc.dblclick(timeout=2500)
                    else:
                        loc.click(button="right", timeout=2500)
                    try:
                        page.wait_for_timeout(350)
                    except Exception:
                        pass
                    return True, f"{t} [{ref}] (DOM)"
                if t == "type":
                    txt = str(action.get("text", ""))
                    loc.click(timeout=2000)
                    try:
                        loc.fill(txt, timeout=2000)
                    except Exception:
                        page.keyboard.press("Control+a")
                        page.keyboard.type(txt, delay=10)
                    if action.get("enter"):
                        page.keyboard.press("Enter")
                        try:
                            page.wait_for_timeout(500)
                        except Exception:
                            pass
                    return True, f"typed '{txt[:24]}' into [{ref}] (DOM)"
                if t == "scroll_to":
                    loc.scroll_into_view_if_needed(timeout=2000)
                    return True, f"scrolled_to [{ref}]"

            if t == "scroll":
                dy = action.get("dy")
                if dy is not None:
                    delta_y = -int(dy) * 140
                else:
                    amt = int(action.get("amount", 600))
                    delta_y = amt if str(action.get("dir", "down")) == "down" else -amt
                res = page.evaluate(
                    """({ref, deltaY}) => {
                      const isScrollable = (el) => {
                        if (!el || el.nodeType !== 1) return false;
                        const st = window.getComputedStyle(el);
                        if (!st) return false;
                        if (st.overflowY === 'visible') return false;
                        return el.scrollHeight > el.clientHeight + 20;
                      };
                      let target = null;
                      let wheelX = Math.round(window.innerWidth * 0.22);
                      let wheelY = Math.round(window.innerHeight * 0.5);
                      if (ref) {
                        const node = document.querySelector('[data-fq-ref="' + ref + '"]');
                        if (node) {
                          const nr = node.getBoundingClientRect();
                          wheelX = Math.round(nr.left + nr.width / 2);
                          wheelY = Math.round(nr.top + nr.height / 2);
                          let cur = node;
                          while (cur && cur !== document.body) {
                            if (isScrollable(cur)) { target = cur; break; }
                            cur = cur.parentElement;
                          }
                        }
                      }
                      if (!target) {
                        const se = document.scrollingElement || document.documentElement;
                        if (se && se.scrollHeight > se.clientHeight + 24) {
                          target = se;
                        }
                      }
                      if (!target) {
                        let best = null, bestScore = 0;
                        for (const el of document.querySelectorAll('div, section, main, aside, ul')) {
                          if (!isScrollable(el)) continue;
                          const r = el.getBoundingClientRect();
                          if (r.width < 150 || r.height < 150) continue;
                          if (r.right <= 0 || r.bottom <= 0 || r.left >= window.innerWidth || r.top >= window.innerHeight) continue;
                          const score = r.height * Math.min(el.scrollHeight, 6000);
                          if (score > bestScore) { bestScore = score; best = el; }
                        }
                        target = best;
                      }
                      if (target) {
                        const before = Math.round(target.scrollTop);
                        target.scrollBy({top: deltaY, behavior: 'instant'});
                        const after = Math.round(target.scrollTop);
                        if (after !== before) {
                          const maxScroll = Math.round(target.scrollHeight - target.clientHeight);
                          return {ok: true, before, after, maxScroll};
                        }
                        const tr = target.getBoundingClientRect();
                        if (tr.width > 50 && tr.height > 50) {
                          wheelX = Math.round(tr.left + tr.width / 2);
                          wheelY = Math.round(tr.top + tr.height / 2);
                        }
                      }
                      return {ok: false, wheelX, wheelY};
                    }""",
                    {"ref": ref, "deltaY": delta_y},
                )
                page.wait_for_timeout(250)
                if res and res.get("ok"):
                    return True, f"CDP scrolled {res['before']}->{res['after']}/{res['maxScroll']}px"
                wx = int((res or {}).get("wheelX") or 300)
                wy = int((res or {}).get("wheelY") or 500)
                page.mouse.move(wx, wy)
                page.mouse.wheel(0, delta_y)
                page.wait_for_timeout(250)
                return True, f"CDP wheel ({wx},{wy}) {delta_y}px"

            return False, "unhandled"
    except Exception as e:
        return False, f"cdp act err: {e}"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "open":
        mon_idx = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
        url = sys.argv[3] if len(sys.argv) > 3 else None
        bounds = get_monitor_bounds(mon_idx)
        ok = launch_chrome_cdp(url, bounds=bounds)
        print(json.dumps({"ok": ok, "port": CDP_PORT, "monitor": mon_idx, "profile": str(PROFILE_DIR)}))
    elif cmd == "snap":
        mon_idx = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
        bounds = get_monitor_bounds(mon_idx)
        if bounds and is_cdp_open():
            launch_chrome_cdp(None, bounds=bounds)
        print(json.dumps({"ok": True, "monitor": mon_idx, "open": is_cdp_open()}))
    elif cmd == "snapshot":
        snap = snapshot_active_tab()
        print(json.dumps({"ok": snap is not None, "url": snap.get("url") if snap else "", "refs": len(snap.get("refs", [])) if snap else 0}, ensure_ascii=False))
    else:
        print(json.dumps({"open": is_cdp_open(), "chrome_exe": find_chrome_exe()}))
