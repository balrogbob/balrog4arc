"""Pictures of the screen or of one window, for the workspace's screenshot tool. Windows only.

python serve/capture.py list                 the titles of the open windows, as JSON
python serve/capture.py screen               all screens
python serve/capture.py window TITLE         the uppermost window with TITLE in its title, also if others cover it
python serve/capture.py pids 12,34           the uppermost window of these processes
A picture comes as one line of JSON (title, or error) and then the PNG. A process of its own, since a window that hangs can block whoever asks it for its picture."""
import ctypes, ctypes.wintypes as w, io, json, sys

u, d = ctypes.WinDLL("user32"), ctypes.WinDLL("dwmapi")
u.GetWindowTextW.argtypes, u.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int], [w.HWND, w.LPWSTR, ctypes.c_int]
for f in (u.IsWindowVisible, u.IsIconic, u.IsHungAppWindow): f.argtypes = [w.HWND]
u.GetWindowThreadProcessId.argtypes, u.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)], [w.HWND, ctypes.POINTER(w.RECT)]
d.DwmGetWindowAttribute.argtypes = [w.HWND, w.DWORD, ctypes.c_void_p, w.DWORD]
EACH = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)


def windows():
    """(handle, title, process, minimized) of what the user sees as windows, uppermost first."""
    out = []

    def one(h, _):
        title, kind, pid, hidden, r = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(100), w.DWORD(), w.DWORD(), w.RECT()
        u.GetWindowTextW(h, title, 300)
        u.GetClassNameW(h, kind, 100)
        u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        d.DwmGetWindowAttribute(h, 14, ctypes.byref(hidden), 4)  # DWMWA_CLOAKED: on another desktop, or a sleeping store app
        u.GetWindowRect(h, ctypes.byref(r))
        small = bool(u.IsIconic(h))
        if u.IsWindowVisible(h) and not hidden.value and kind.value not in ("Progman", "WorkerW", "Shell_TrayWnd", "PseudoConsoleWindow") and (small or (r.right - r.left > 40 and r.bottom - r.top > 40)): out.append((h, title.value, pid.value, small))
        return True

    u.EnumWindows(EACH(one), 0)
    return out


def shot(h):
    from PIL import ImageGrab
    im, r, frame = ImageGrab.grab(window=h), w.RECT(), w.RECT()
    if u.GetWindowRect(h, ctypes.byref(r)) and d.DwmGetWindowAttribute(h, 9, ctypes.byref(frame), ctypes.sizeof(frame)) == 0 and im.size == (r.right - r.left, r.bottom - r.top):  # without the invisible border for the mouse
        im = im.crop((frame.left - r.left, frame.top - r.top, frame.right - r.left, frame.bottom - r.top))
    return im


def main(what, which=""):
    try: ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)  # real pixels
    except OSError: pass
    if what == "list": return print(json.dumps([{"title": t, "minimized": m} for _, t, _, m in windows() if t]))
    title, im = "", None
    try:
        if what == "screen":
            from PIL import ImageGrab
            title, im = "the whole screen", ImageGrab.grab(all_screens=True)
        else:
            found = [x for x in windows() if (which.lower() in x[1].lower() if what == "window" else str(x[2]) in which.split(","))]
            open_ = [x for x in found if not x[3]]
            if not open_: raise LookupError(f"the window {found[0][1]!r} is minimized: it has to be open to be seen" if found else "there is no such window")
            if u.IsHungAppWindow(open_[0][0]): raise LookupError("the window does not answer")
            title, im = open_[0][1], shot(open_[0][0])
        im = im.convert("RGB")
    except (LookupError, OSError) as x: return print(json.dumps({"error": str(x) or "the screen cannot be read: is it locked?"}))
    out = io.BytesIO()
    im.save(out, "PNG", compress_level=3)
    sys.stdout.buffer.write(json.dumps({"title": title, "blank": all(a == b for a, b in im.getextrema())}).encode() + b"\n" + out.getvalue())


if __name__ == "__main__": main(*sys.argv[1:])
