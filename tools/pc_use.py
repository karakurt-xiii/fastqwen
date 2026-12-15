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

def cmd_capture(out_png, out_json):
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        sct_img = sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        screen_w, screen_h = img.size

    elements = get_elements()
    
    # Downscale logic
    target_w, target_h = 1024, 576
    scale_x = target_w / screen_w
    scale_y = target_h / screen_h
    scale = min(scale_x, scale_y)
    new_w, new_h = int(screen_w * scale), int(screen_h * scale)
    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    draw = ImageDraw.Draw(img_resized)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except:
        font = ImageFont.load_default()

    for el in elements:
        l, t, r, b = el["rect"]
        dl, dt, dr, db = int(l * scale), int(t * scale), int(r * scale), int(b * scale)
        
        # Outline
        draw.rectangle([dl, dt, dr, db], outline="#E04F26", width=1)
        
        # Badge
        label = f"[{el['id']}]"
        text_w = draw.textlength(label, font=font)
        pill_w = text_w + 8
        pill_h = 16
        px, py = dl, dt
        
        draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=4, fill="#E04F26")
        draw.text((px + 4, py + 1), label, fill="white", font=font)

    img_resized.save(out_png)
    
    result = {
        "screen_w": screen_w,
        "screen_h": screen_h,
        "active_window": auto.GetForegroundControl().Name if auto.GetForegroundControl() else "",
        "elements": [{k: v for k, v in el.items() if k != "rect"} for el in elements]
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
        
    print(json.dumps({"ok": True, "png": out_png, "json": out_json, "count": len(elements)}))

def cmd_act(elements_json, actions_json):
    with open(elements_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    screen_w, screen_h = data["screen_w"], data["screen_h"]
    el_map = {el["id"]: (el["cx"], el["cy"]) for el in data["elements"]}
    
    if os.path.exists(actions_json):
        with open(actions_json, "r", encoding="utf-8") as f:
            actions = json.load(f)
    else:
        actions = json.loads(actions_json)
        
    log = []
    try:
        for action in actions:
            t = action.get("type")
            if t == "click":
                cx, cy = el_map[action["id"]]
                pyautogui.click(cx, cy)
                log.append(f"clicked [{action['id']}]")
            elif t == "double_click":
                cx, cy = el_map[action["id"]]
                pyautogui.doubleClick(cx, cy)
                log.append(f"double_clicked [{action['id']}]")
            elif t == "right_click":
                cx, cy = el_map[action["id"]]
                pyautogui.rightClick(cx, cy)
                log.append(f"right_clicked [{action['id']}]")
            elif t == "click_xy":
                x = int(action["x"] * screen_w / 1000)
                y = int(action["y"] * screen_h / 1000)
                pyautogui.click(x, y)
                log.append(f"clicked_xy ({x},{y})")
            elif t == "type":
                pyperclip.copy(action["text"])
                pyautogui.hotkey('ctrl', 'v')
                if action.get("enter"):
                    pyautogui.press('enter')
                log.append(f"typed '{action['text'][:20]}...'")
            elif t == "key":
                pyautogui.press(action["key"])
                log.append(f"pressed {action['key']}")
            elif t == "hotkey":
                pyautogui.hotkey(*action["keys"])
                log.append(f"hotkey {action['keys']}")
            elif t == "scroll":
                amt = action.get("amount", 500)
                pyautogui.scroll(-amt if action["dir"] == "down" else amt)
                log.append(f"scrolled {action['dir']}")
            elif t == "open_url":
                webbrowser.open(action["url"])
                time.sleep(1.5)
                log.append(f"opened {action['url']}")
            elif t == "open_app":
                subprocess.Popen(action["app"], shell=True)
                time.sleep(1.2)
                log.append(f"opened app {action['app']}")
            elif t == "wait":
                time.sleep(min(max(action["sec"], 0.1), 10.0))
                log.append(f"waited {action['sec']}s")
            elif t == "write_note":
                p = Path(action["path"]).expanduser()
                if p.name.lower() == "desktop":
                    p = Path.home() / "Desktop"
                mode = "a" if action.get("append") else "w"
                with open(p, mode, encoding="utf-8") as f:
                    f.write(action["content"])
                log.append(f"wrote note to {p}")
    except pyautogui.FailSafeException:
        print(json.dumps({"ok": False, "failsafe": True, "log": log}))
        return

    print(json.dumps({"ok": True, "failsafe": False, "log": log}))

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: pc_use.py <capture|act> ...")
        sys.exit(1)
    
    cmd = sys.argv[1]
    if cmd == "capture":
        cmd_capture(sys.argv[2], sys.argv[3])
    elif cmd == "act":
        cmd_act(sys.argv[2], sys.argv[3])
    else:
        print(f"Unknown command: {cmd}")
