"""python serve/choose.py folder|file TITLE START   Opens the system's own window to choose a folder or a model file, above the others, and prints the path as JSON; null if it was closed.
A process of its own, because such windows want the main thread. server.py starts it for the Browse buttons of the page."""
import ctypes, json, pathlib, sys


def start(value):
    """(folder, file name) to open the window with: the nearest folder of a path that exists."""
    p = pathlib.Path(value) if value else None
    if not p or not p.is_absolute(): return None, None
    if p.is_file(): return str(p.parent), p.name
    return next((str(q) for q in (p, *p.parents) if q.is_dir()), None), None


def main(kind, title, value):
    import tkinter
    from tkinter import filedialog
    if sys.platform == "win32":
        try: ctypes.windll.shcore.SetProcessDpiAwareness(1)  # else its text is blurred
        except (OSError, AttributeError): pass
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.focus_force()
    folder, name = start(value)
    at = {"parent": root, "title": title} | ({"initialdir": folder} if folder else {})
    if kind == "folder": got = filedialog.askdirectory(mustexist=True, **at)
    else: got = filedialog.askopenfilename(filetypes=[("Model files", "*.safetensors *.gguf *.strata"), ("All files", "*.*")], **at, **({"initialfile": name} if name else {}))
    print(json.dumps(str(pathlib.Path(got)) if got else None))


if __name__ == "__main__": main(*sys.argv[1:4])
