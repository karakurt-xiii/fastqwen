import sys
import os
import json
import time
import subprocess
import webbrowser
import pyautogui
import pyperclip
import uiautomation as auto
import mss
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.08

TARGET_CONTROL_TYPES = {
    auto.ButtonControl.ControlTypeName,
    auto.EditControl.ControlTypeName,
    auto.HyperlinkControl.ControlTypeName,
    auto.TabItemControl.ControlTypeName,
    auto.MenuItemControl.ControlTypeName,
    auto.ListItemControl.ControlTypeName,
    auto.CheckBoxControl.ControlTypeName,
    auto.ComboBoxControl.ControlTypeName,
    auto.RadioButtonControl.ControlTypeName,
    auto.DocumentControl.ControlTypeName,
}

def get_elements(budget=1.5):
    start = time.time()
    elements = []
    seen_centers = []
    
    def walk(ctrl):
        if time.time() - start > budget:
            return
        try:
            if ctrl.ControlTypeName in TARGET_CONTROL_TYPES:
                rect = ctrl.BoundingRectangle
                w, h = rect.right - rect.left, rect.bottom - rect.top
                if w >= 8 and h >= 8:
                    cx, cy = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
                    if 0 <= cx < 10000 and 0 <= cy < 10000:
                        is_dup = any(abs(cx - sx) < 14 and abs(cy - sy) < 14 for sx, sy in seen_centers)
                        if not is_dup:
                            seen_centers.append((cx, cy))
                            elements.append({
                                "id": len(elements) + 1,
                                "name": ctrl.Name or "",
                                "role": ctrl.ControlTypeName.replace("Control", ""),
                                "cx": cx,
                                "cy": cy,
                                "rect": (rect.left, rect.top, rect.right, rect.bottom)
                            })
            for child in ctrl.GetChildren():
                if time.time() - start > budget:
                    break
                walk(child)
        except:
            pass

    try:
        fg = auto.GetForegroundControl()
        if fg:
            walk(fg)
    except:
        pass
    return elements[:60]

def pick_active_monitor(sct, fg_ctrl, monitor_idx=0):
    """Pick pinned monitor_idx (1..N) OR the monitor containing the active foreground window."""
    mons = sct.monitors[1:] if len(sct.monitors) > 1 else sct.monitors
    if monitor_idx and 1 <= monitor_idx < len(sct.monitors):
        return sct.monitors[monitor_idx]
    if fg_ctrl is not None:
        try:
            r = fg_ctrl.BoundingRectangle
            if r and (r.right - r.left) > 20 and (r.bottom - r.top) > 20:
                cx = (r.left + r.right) // 2
                cy = (r.top + r.bottom) // 2
                for m in mons:
                    if m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]:
                        return m
        except Exception:
            pass
    return mons[0]


def _top_window_on_monitor(monitor, fg_ctrl, monitor_idx=0):
    """Find top visible window inside pinned monitor so Monitor 1 FQ-Chat focus never hijacks Monitor 2."""
    if not monitor_idx or monitor_idx <= 0:
        return fg_ctrl
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        ml, mt, mw, mh = monitor["left"], monitor["top"], monitor["width"], monitor["height"]
        probes = [
            (ml + mw // 2, mt + mh // 2),
            (ml + mw // 3, mt + mh // 3),
            (ml + 140, mt + 140),
        ]
        skip_cls = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
        buf = ctypes.create_unicode_buffer(128)
        for px, py in probes:
            hwnd = user32.WindowFromPoint(wintypes.POINT(px, py))
            if not hwnd:
                continue
            root = user32.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT = 2
            user32.GetClassNameW(root, buf, 128)
            if buf.value in skip_cls:
                continue
            ctrl = auto.ControlFromHandle(root)
            if ctrl:
                return ctrl
    except Exception:
        pass
    return None


def _move_fg_window_to_monitor(bounds):
    if not bounds:
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return
        l, t, w, h = bounds
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetWindowPos(hwnd, 0, l + 60, t + 60, min(1280, w - 80), min(820, h - 80), 0x0004 | 0x0040)
    except Exception:
        pass


def cmd_monitors():
    out = [{"id": 0, "label": "Авто (активное окно)", "is_primary": False, "left": 0, "top": 0, "w": 0, "h": 0}]
    with mss.mss() as sct:
        for idx, m in enumerate(sct.monitors[1:], 1):
            prim = bool(m.get("is_primary"))
            tag = "Основной" if prim else "Доп. экран"
            out.append({
                "id": idx,
                "label": f"{tag} ({m['width']}x{m['height']})",
                "is_primary": prim,
                "left": int(m["left"]),
                "top": int(m["top"]),
                "w": int(m["width"]),
                "h": int(m["height"]),
            })
    print(json.dumps({"monitors": out}, ensure_ascii=False))


def cmd_capture(out_png, out_json):
    fg = auto.GetForegroundControl()
    with mss.mss() as sct:
        monitor = pick_active_monitor(sct, fg)
        mon_left, mon_top = monitor["left"], monitor["top"]
        sct_img = sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        screen_w, screen_h = img.size

    elements = get_elements()
    
    # Downscale to 768x432 (~288 vision tokens -> 2x faster Vision & Prefill!)
    target_w, target_h = 768, 432
    scale_x = target_w / screen_w
    scale_y = target_h / screen_h
    scale = min(scale_x, scale_y)
    new_w, new_h = int(screen_w * scale), int(screen_h * scale)
    img_resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    
    draw = ImageDraw.Draw(img_resized)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except:
        font = ImageFont.load_default()

    for el in elements:
        l, t, r, b = el["rect"]
        dl = int((l - mon_left) * scale)
        dt = int((t - mon_top) * scale)
        dr = int((r - mon_left) * scale)
        db = int((b - mon_top) * scale)
        if dr < 0 or db < 0 or dl > new_w or dt > new_h:
            continue
        
        # Outline
        draw.rectangle([dl, dt, dr, db], outline="#E04F26", width=1)
        
        # Badge
        label = f"[{el['id']}]"
        text_w = draw.textlength(label, font=font)
        pill_w = text_w + 8
        pill_h = 16
        px, py = max(0, dl), max(0, dt)
        
        draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=4, fill="#E04F26")
        draw.text((px + 4, py + 1), label, fill="white", font=font)

    img_resized.save(out_png)
    import base64, io
    buf = io.BytesIO()
    img_resized.save(buf, format="JPEG", quality=72)
    screen_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    result = {
        "mon_left": mon_left,
        "mon_top": mon_top,
        "screen_w": screen_w,
        "screen_h": screen_h,
        "active_window": fg.Name if fg else "",
        "screen_b64": screen_b64,
        "elements": [{k: v for k, v in el.items() if k != "rect"} for el in elements]
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
        
    print(json.dumps({"ok": True, "png": out_png, "json": out_json, "count": len(elements)}))


def cmd_capture_fast(out_jpg, out_json):
    """Fast 1280x720 JPEG capture of active monitor (~80ms, no slow UIA walk)."""
    fg = auto.GetForegroundControl()
    with mss.mss() as sct:
        monitor = pick_active_monitor(sct, fg)
        mon_left, mon_top = monitor["left"], monitor["top"]
        sct_img = sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        screen_w, screen_h = img.size

    target_w, target_h = 1280, 720
    scale = min(target_w / screen_w, target_h / screen_h, 1.0)
    new_w, new_h = int(screen_w * scale), int(screen_h * scale)
    img_resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    img_resized.save(out_jpg, format="JPEG", quality=80)

    import base64, io
    buf = io.BytesIO()
    img_resized.save(buf, format="JPEG", quality=72)
    screen_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    result = {
        "mon_left": mon_left,
        "mon_top": mon_top,
        "screen_w": screen_w,
        "screen_h": screen_h,
        "active_window": fg.Name if fg else "",
        "screen_b64": screen_b64,
        "img_path": os.path.abspath(out_jpg),
        "elements": [],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(json.dumps({"ok": True, "jpg": out_jpg, "json": out_json}))


def _run_winrt_ocr_sync(pil_img, mon_left: int, mon_top: int):
    """Run native Windows 11 WinRT OCR (ru) on PIL RGB image (~50-120ms, 0 MB VRAM)."""
    import asyncio
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    rgba = pil_img.convert("RGBA")
    w, h = rgba.size
    raw_bytes = rgba.tobytes()

    async def _ocr():
        engine = OcrEngine.try_create_from_language(Language("ru"))
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            return []
        writer = DataWriter()
        writer.write_bytes(raw_bytes)
        ibuf = writer.detach_buffer()
        sbmp = SoftwareBitmap.create_copy_from_buffer(ibuf, BitmapPixelFormat.RGBA8, w, h)
        res = await engine.recognize_async(sbmp)
        items = []
        idx = 1
        for line in res.lines:
            txt = (line.text or "").strip()
            if not txt:
                continue
            words = list(line.words)
            if not words:
                continue
            x1 = min(int(wd.bounding_rect.x) for wd in words)
            y1 = min(int(wd.bounding_rect.y) for wd in words)
            x2 = max(int(wd.bounding_rect.x + wd.bounding_rect.width) for wd in words)
            y2 = max(int(wd.bounding_rect.y + wd.bounding_rect.height) for wd in words)
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            items.append({
                "id": idx,
                "name": txt[:120],
                "role": "OCR",
                "cx": mon_left + (x1 + x2) // 2,
                "cy": mon_top + (y1 + y2) // 2,
                "rect": (mon_left + x1, mon_top + y1, mon_left + x2, mon_top + y2),
            })
            idx += 1
            if idx > 110:
                break
        return items

    return asyncio.run(_ocr())


def cmd_capture_ocr(out_jpg, out_json, monitor_idx=0):
    """Hybrid 0-VRAM eyes: Chrome CDP DOM (bodyPreview + refs + hrefs) OR WinRT OCR + UIA."""
    t0 = time.perf_counter()
    fg = auto.GetForegroundControl()
    with mss.mss() as sct:
        monitor = pick_active_monitor(sct, fg, monitor_idx)
        mon_left, mon_top = monitor["left"], monitor["top"]
        sct_img = sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        screen_w, screen_h = img.size

    win_ctrl = _top_window_on_monitor(monitor, fg, monitor_idx)
    fg_name = win_ctrl.Name if win_ctrl else "Рабочий стол"
    win_cls = (win_ctrl.ClassName or "") if win_ctrl else ""

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import chrome_cdp

    mode = "ocr_uia"
    page_url = ""
    body_preview = ""
    elements = []

    is_target_chrome = ("chrome" in fg_name.lower() or "chrome_widgetwin" in win_cls.lower()) and ("fq-chat" not in fg_name.lower())
    snap = chrome_cdp.snapshot_active_tab(fg_name, max_refs=85) if (is_target_chrome and chrome_cdp.is_cdp_open()) else None

    if snap and (len(snap.get("refs") or []) > 0 or len(snap.get("body_preview") or "") > 40):
        mode = "chrome_cdp"
        page_url = snap.get("url", "")
        body_preview = snap.get("body_preview", "")
        dpr = float(snap.get("dpr") or 1.0)
        vp_l = float(snap.get("vp_left_css") or 0.0)
        vp_t = float(snap.get("vp_top_css") or 0.0)
        for idx, r in enumerate(snap.get("refs") or [], 1):
            rl = max(mon_left, min(mon_left + screen_w, int((vp_l + r["left_css"]) * dpr)))
            rt = max(mon_top, min(mon_top + screen_h, int((vp_t + r["top_css"]) * dpr)))
            rr = max(rl + 2, min(mon_left + screen_w, int((vp_l + r["right_css"]) * dpr)))
            rb = max(rt + 2, min(mon_top + screen_h, int((vp_t + r["bottom_css"]) * dpr)))
            el = {
                "id": idx,
                "ref": r["ref"],
                "name": r["name"],
                "role": r.get("role") or "dom",
                "cx": (rl + rr) // 2,
                "cy": (rt + rb) // 2,
                "rect": (rl, rt, rr, rb),
            }
            if r.get("href"):
                el["href"] = r["href"]
            elements.append(el)

    # Fallback / supplement with WinRT OCR whenever not in CDP mode OR page has scarce DOM text (canvas/PDF)
    if mode != "chrome_cdp" or len(body_preview) < 60:
        ocr_scale = min(1920 / screen_w, 1.0)
        ocr_img = img if ocr_scale >= 0.99 else img.resize((int(screen_w * ocr_scale), int(screen_h * ocr_scale)), Image.Resampling.BILINEAR)
        raw_els = _run_winrt_ocr_sync(ocr_img, 0, 0)
        next_id = len(elements) + 1
        for el in raw_els:
            l, t, r, b = el["rect"]
            rl, rt, rr, rb = int(l / ocr_scale) + mon_left, int(t / ocr_scale) + mon_top, int(r / ocr_scale) + mon_left, int(b / ocr_scale) + mon_top
            elements.append({
                "id": next_id,
                "name": el["name"],
                "role": "OCR",
                "cx": (rl + rr) // 2,
                "cy": (rt + rb) // 2,
                "rect": (rl, rt, rr, rb),
            })
            next_id += 1
            if len(elements) >= 115:
                break

    # Merge UIA interactive icons (Close X, Back, Refresh, New Tab, desktop/app buttons)
    try:
        uia_els = collect_elements(win_ctrl, mon_left, mon_top, screen_w, screen_h, max_items=30) if win_ctrl else []
        next_id = len(elements) + 1
        for u in uia_els:
            if len(elements) >= 125:
                break
            ux, uy = u["cx"], u["cy"]
            if mode == "chrome_cdp" and (uy - mon_top) > 120:
                continue  # Inside Chrome page content use exact DOM refs instead of duplicate UIA
            if any(abs(e["cx"] - ux) < 28 and abs(e["cy"] - uy) < 20 for e in elements):
                continue
            elements.append({
                "id": next_id,
                "name": u["name"],
                "role": u["role"],
                "cx": ux,
                "cy": uy,
                "rect": u["rect"],
            })
            next_id += 1
    except Exception:
        pass

    # Render live preview 960x540 with Set-of-Mark badges (green eN = DOM ref, orange N = OCR, blue N = UIA icon)
    prev_scale = min(960 / screen_w, 540 / screen_h, 1.0)
    prev_w, prev_h = int(screen_w * prev_scale), int(screen_h * prev_scale)
    img_prev = img.resize((prev_w, prev_h), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img_prev)
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
    for el in elements[:85]:
        l, t, r, b = el["rect"]
        dl = int((l - mon_left) * prev_scale)
        dt = int((t - mon_top) * prev_scale)
        dr = int((r - mon_left) * prev_scale)
        db = int((b - mon_top) * prev_scale)
        if el.get("ref"):
            col = "#059669"
            lbl = el["ref"]
        elif el["role"] == "OCR":
            col = "#E04F26"
            lbl = str(el["id"])
        else:
            col = "#2563EB"
            lbl = str(el["id"])
        draw.rectangle([dl, dt, dr, db], outline=col, width=1)
        pw = draw.textlength(lbl, font=font) + 6
        px, py = max(0, dl), max(0, dt - 13)
        draw.rectangle([px, py, px + pw, py + 13], fill=col)
        draw.text((px + 3, py), lbl, fill="white", font=font)

    img_prev.save(out_jpg, format="JPEG", quality=75)
    import base64, io
    buf = io.BytesIO()
    img_prev.save(buf, format="JPEG", quality=72)
    screen_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    ms = int((time.perf_counter() - t0) * 1000)
    result = {
        "monitor_idx": int(monitor_idx),
        "mon_left": mon_left,
        "mon_top": mon_top,
        "screen_w": screen_w,
        "screen_h": screen_h,
        "active_window": fg_name,
        "mode": mode,
        "page_url": page_url,
        "body_preview": body_preview,
        "screen_b64": screen_b64,
        "img_path": os.path.abspath(out_jpg),
        "elements": [{k: v for k, v in el.items() if k != "rect"} for el in elements],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(json.dumps({"ok": True, "mode": mode, "jpg": out_jpg, "count": len(elements), "ms": ms}))

def cmd_act(elements_json, actions_json):
    with open(elements_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    monitor_idx = int(data.get("monitor_idx") or 0)
    mon_left = data.get("mon_left", 0)
    mon_top = data.get("mon_top", 0)
    screen_w, screen_h = data["screen_w"], data["screen_h"]
    mon_bounds = (mon_left, mon_top, screen_w, screen_h) if monitor_idx > 0 else None
    fg_name = data.get("active_window", "")
    mode = data.get("mode", "ocr_uia")
    el_map = {el["id"]: (el["cx"], el["cy"]) for el in data["elements"]}
    ref_map = {}
    for el in data["elements"]:
        if el.get("ref"):
            ref_map[str(el["ref"])] = str(el["ref"])
            ref_map[el["id"]] = str(el["ref"])
            ref_map[str(el["id"])] = str(el["ref"])
            el_map[str(el["ref"])] = (el["cx"], el["cy"])
            el_map[str(el["id"])] = (el["cx"], el["cy"])

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import chrome_cdp

    def _resolve_ref(act_dict):
        cand = act_dict.get("ref")
        if cand is None:
            cand = act_dict.get("id")
        if cand is None:
            return None
        s = str(cand).strip()
        if s in ref_map:
            return ref_map[s]
        if cand in ref_map:
            return ref_map[cand]
        if s.startswith("e") and s[1:].isdigit():
            return s
        return None
    
    if os.path.exists(actions_json):
        with open(actions_json, "r", encoding="utf-8") as f:
            actions = json.load(f)
    else:
        actions = json.loads(actions_json)
        
    KNOWN_ACTIONS = {
        "click", "double_click", "right_click", "click_xy", "click_target",
        "scroll_to", "type", "key", "hotkey", "scroll",
        "open_url", "open_app", "wait", "write_note",
    }
    img_path = data.get("img_path") or data.get("screen_b64") or ""
    log = []
    try:
        for raw_act in actions:
            if not isinstance(raw_act, dict):
                continue
            action = dict(raw_act)
            raw_t = action.get("type") or action.get("action")
            t = raw_t if (isinstance(raw_t, str) and raw_t in KNOWN_ACTIONS) else None
            # Support shorthand forms like {"open_url": "https://..."}, {"click": "e12"}, {"type": "текст"}
            if not t:
                for k in KNOWN_ACTIONS:
                    if k in action:
                        t = k
                        val = action[k]
                        if k in ("click", "double_click", "right_click", "scroll_to"):
                            if isinstance(val, str):
                                action["ref"] = val
                            elif isinstance(val, int):
                                action["id"] = val
                        elif k == "click_xy" and isinstance(val, (list, tuple)) and len(val) >= 2:
                            action["x"], action["y"] = val[0], val[1]
                        elif k == "click_target" and isinstance(val, str):
                            action["target"] = val
                        elif k == "type" and isinstance(val, str):
                            action["text"] = val
                        elif k == "key" and isinstance(val, str):
                            action["key"] = val
                        elif k == "hotkey" and isinstance(val, list):
                            action["keys"] = val
                        elif k == "scroll" and isinstance(val, str):
                            action["dir"] = val
                        elif k == "open_url" and isinstance(val, str):
                            action["url"] = val
                        elif k == "open_app" and isinstance(val, str):
                            action["app"] = val
                        elif k == "wait" and isinstance(val, (int, float)):
                            action["sec"] = val / 1000.0 if val > 30 else float(val)
                        break
            if t == "click_target":
                tgt = str(action.get("target") or "").strip()
                if tgt and img_path:
                    import holo_eyes
                    loc = holo_eyes.cmd_locate(img_path, tgt)
                    if loc.get("found"):
                        x = mon_left + int(loc["x"] * screen_w / 1000)
                        y = mon_top + int(loc["y"] * screen_h / 1000)
                        pyautogui.click(x, y)
                        log.append(f"click_target '{tgt[:28]}' -> ({x},{y}) [{loc.get('ms', 0)}ms]")
                    else:
                        log.append(f"click_target '{tgt[:28]}' NOT FOUND")
                else:
                    log.append("skip click_target: missing target/img")
            elif t == "scroll_to":
                ref = _resolve_ref(action)
                if ref and mode == "chrome_cdp":
                    ok_cdp, msg = chrome_cdp.cdp_execute_action(action, "scroll_to", ref, fg_name)
                    log.append(msg if ok_cdp else f"scroll_to fallback: {msg}")
                else:
                    log.append("scroll_to skipped (no CDP ref)")
            elif t in ("click", "double_click", "right_click"):
                ref = _resolve_ref(action)
                if ref and mode == "chrome_cdp":
                    ok_cdp, msg = chrome_cdp.cdp_execute_action(action, t, ref, fg_name)
                    if ok_cdp:
                        log.append(msg)
                        continue
                eid = action.get("id")
                if eid is None and action.get("ref") is not None:
                    eid = action.get("ref")
                if eid in el_map:
                    cx, cy = el_map[eid]
                    if t == "click":
                        pyautogui.click(cx, cy)
                    elif t == "double_click":
                        pyautogui.doubleClick(cx, cy)
                    else:
                        pyautogui.rightClick(cx, cy)
                    log.append(f"{t} [{eid}]")
                else:
                    log.append(f"skip {t}: unknown id {eid}")
            elif t == "click_xy":
                x = mon_left + int(action["x"] * screen_w / 1000)
                y = mon_top + int(action["y"] * screen_h / 1000)
                pyautogui.click(x, y)
                log.append(f"clicked_xy ({x},{y})")
            elif t == "type":
                ref = _resolve_ref(action)
                if ref and mode == "chrome_cdp":
                    ok_cdp, msg = chrome_cdp.cdp_execute_action(action, "type", ref, fg_name)
                    if ok_cdp:
                        log.append(msg)
                        continue
                txt = str(action.get("text", ""))
                pyperclip.copy(txt)
                pyautogui.hotkey('ctrl', 'v')
                if action.get("enter"):
                    pyautogui.press('enter')
                log.append(f"typed '{txt[:24]}'")
            elif t == "key":
                kname = str(action.get("key", "enter"))
                pyautogui.press(kname)
                log.append(f"pressed {kname}")
            elif t == "hotkey":
                keys = action.get("keys") or []
                if keys:
                    pyautogui.hotkey(*keys)
                    log.append(f"hotkey {keys}")
            elif t == "scroll":
                eid = action.get("id")
                ref = _resolve_ref(action)
                if eid is None and ref in el_map:
                    eid = ref
                if mode == "chrome_cdp" and (eid is None or ref):
                    ok_cdp, msg = chrome_cdp.cdp_execute_action(action, "scroll", ref, fg_name)
                    if ok_cdp:
                        log.append(msg)
                        continue
                if eid in el_map:
                    pyautogui.moveTo(*el_map[eid])
                elif "x" in action and "y" in action:
                    sx = mon_left + int(action["x"] * screen_w / 1000)
                    sy = mon_top + int(action["y"] * screen_h / 1000)
                    pyautogui.moveTo(sx, sy)
                if "dy" in action:
                    dy = int(action["dy"])
                    pyautogui.scroll(dy * 120)
                    log.append(f"scrolled dy={dy}")
                else:
                    amt = int(action.get("amount", 500))
                    d = str(action.get("dir", "down"))
                    pyautogui.scroll(-amt if d == "down" else amt)
                    log.append(f"scrolled {d} {amt}")
            elif t == "open_url":
                u = str(action.get("url", ""))
                if u:
                    ok_cdp, msg = chrome_cdp.cdp_open_url(u, bounds=mon_bounds)
                    if ok_cdp:
                        log.append(msg)
                    else:
                        webbrowser.open(u)
                        time.sleep(1.5)
                        log.append(f"opened {u}")
            elif t == "open_app":
                app = str(action.get("app", ""))
                if app:
                    subprocess.Popen(app, shell=True)
                    time.sleep(1.2)
                    if mon_bounds:
                        _move_fg_window_to_monitor(mon_bounds)
                    log.append(f"opened app {app}")
            elif t == "wait":
                sec = float(action.get("sec", 1.0))
                if sec > 30:
                    sec = sec / 1000.0
                time.sleep(min(max(sec, 0.1), 8.0))
                log.append(f"waited {sec:.1f}s")
            elif t == "write_note":
                raw_p = str(action.get("path", "Desktop/notes.md"))
                if "fq_chats" in raw_p.lower():
                    log.append("blocked fq_chats path")
                    continue
                p = Path(raw_p).expanduser()
                if not p.is_absolute():
                    p = Path.home() / p
                p.parent.mkdir(parents=True, exist_ok=True)
                f_mode = "a" if action.get("append") else "w"
                with open(p, f_mode, encoding="utf-8") as f:
                    f.write(str(action.get("content", "")))
                log.append(f"wrote note to {p}")
    except pyautogui.FailSafeException:
        print(json.dumps({"ok": False, "failsafe": True, "log": log}))
        return

    print(json.dumps({"ok": True, "failsafe": False, "log": log}))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: pc_use.py <monitors|capture-ocr|act> ...")
        sys.exit(1)
    
    cmd = sys.argv[1]
    if cmd == "monitors":
        cmd_monitors()
    elif cmd == "capture":
        cmd_capture(sys.argv[2], sys.argv[3])
    elif cmd == "capture-fast":
        cmd_capture_fast(sys.argv[2], sys.argv[3])
    elif cmd == "capture-ocr":
        m_idx = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 0
        cmd_capture_ocr(sys.argv[2], sys.argv[3], monitor_idx=m_idx)
    elif cmd == "act":
        cmd_act(sys.argv[2], sys.argv[3])
    else:
        print(f"Unknown command: {cmd}")
