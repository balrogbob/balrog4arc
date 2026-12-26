"""Runs a command that can read, but can write only to one folder.

Windows gives every process an integrity level. The command gets the low one: it cannot change anything at the normal level, which is
everything the user owns, except in the workspace, which is marked as low. A job object ends the command and all it started when its time is up,
and limits its memory and the number of processes. It can still read the user's files and use the network.
"""
import ctypes, ctypes.wintypes as w, msvcrt, os, re, shutil, subprocess, tempfile, time

k, a = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
H, P = w.HANDLE, ctypes.c_void_p
for f, r, t in ((k.GetCurrentProcess, H, []), (k.CreateJobObjectW, H, [P, w.LPCWSTR]), (k.SetInformationJobObject, w.BOOL, [H, ctypes.c_int, P, w.DWORD]), (k.AssignProcessToJobObject, w.BOOL, [H, H]),
                (k.ResumeThread, w.DWORD, [H]), (k.CloseHandle, w.BOOL, [H]), (k.WaitForSingleObject, w.DWORD, [H, w.DWORD]), (k.GetExitCodeProcess, w.BOOL, [H, ctypes.POINTER(w.DWORD)]), (k.TerminateJobObject, w.BOOL, [H, w.UINT]), (k.QueryInformationJobObject, w.BOOL, [H, ctypes.c_int, P, w.DWORD, P]),
                (k.TerminateProcess, w.BOOL, [H, w.UINT]), (k.LocalFree, P, [P]), (a.OpenProcessToken, w.BOOL, [H, w.DWORD, ctypes.POINTER(H)]), (a.DuplicateTokenEx, w.BOOL, [H, w.DWORD, P, ctypes.c_int, ctypes.c_int, ctypes.POINTER(H)]),
                (a.ConvertStringSidToSidW, w.BOOL, [w.LPCWSTR, ctypes.POINTER(P)]), (a.GetLengthSid, w.DWORD, [P]), (a.SetTokenInformation, w.BOOL, [H, ctypes.c_int, P, w.DWORD]),
                (a.CreateProcessAsUserW, w.BOOL, [H, w.LPCWSTR, w.LPWSTR, P, P, w.BOOL, w.DWORD, P, w.LPCWSTR, P, P])):
    f.restype, f.argtypes = r, t

KEEP = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATH", "PATHEXT", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "USERNAME", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
        "COMMONPROGRAMFILES", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS", "JAVA_HOME", "LANG")


class SandboxError(Exception): pass


class Label(ctypes.Structure): _fields_ = [("sid", P), ("attributes", w.DWORD)]


class Startup(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("r", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD), ("xs", w.DWORD), ("ys", w.DWORD), ("xc", w.DWORD), ("yc", w.DWORD), ("fill", w.DWORD),
                ("flags", w.DWORD), ("show", w.WORD), ("n2", w.WORD), ("p2", P), ("stdin", H), ("stdout", H), ("stderr", H)]


class Started(ctypes.Structure): _fields_ = [("process", H), ("thread", H), ("pid", w.DWORD), ("tid", w.DWORD)]


def check(ok, what):
    if not ok: raise SandboxError(f"the sandbox could not {what} (Windows error {ctypes.get_last_error()})")


def low_token():
    mine, low, sid = H(), H(), P()
    check(a.OpenProcessToken(k.GetCurrentProcess(), 0x0002 | 0x0008 | 0x0001 | 0x0080, ctypes.byref(mine)), "read its own rights")
    try: check(a.DuplicateTokenEx(mine, 0x02000000, None, 2, 1, ctypes.byref(low)), "copy its rights")
    finally: k.CloseHandle(mine)
    check(a.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)), "name the low level")
    label = Label(sid, 0x20)
    ok = a.SetTokenInformation(low, 25, ctypes.byref(label), ctypes.sizeof(label) + a.GetLengthSid(sid))
    err = ctypes.get_last_error()
    k.LocalFree(sid)
    if not ok:
        k.CloseHandle(low)
        ctypes.set_last_error(err)
        check(False, "lower the rights")
    return low


def prepare(folder):
    """Marks a folder and all in it as writable for sandboxed commands."""
    r = subprocess.run(["icacls", str(folder), "/setintegritylevel", "(OI)(CI)L", "/T", "/C", "/Q"], capture_output=True, creationflags=0x08000000)
    if r.returncode: raise SandboxError("the folder could not be opened to the sandbox: " + r.stdout.decode("oem", "replace").strip()[-300:] + r.stderr.decode("oem", "replace").strip()[-300:])


def members(job):
    """The numbers of the processes in a job."""
    ids = (ctypes.c_uint64 * 130)()  # JOBOBJECT_BASIC_PROCESS_ID_LIST
    return list(ids[1:1 + (ids[0] >> 32)]) if k.QueryInformationJobObject(job, 3, ids, ctypes.sizeof(ids), None) else []


def run(command, cwd, scratch, seconds=120, gone=lambda: False, most=200_000, during=None):
    """command: list of arguments. Returns (exit code or None if it was ended, why, output). during: called ten times a second with the numbers of the running processes; when it returns True, they are ended."""
    env = {n: v for n, v in os.environ.items() if n.upper() in KEEP}
    env |= {"TEMP": str(scratch), "TMP": str(scratch), "TMPDIR": str(scratch), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "PAGER": "cat", "NO_COLOR": "1"}
    env["PATH"] = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep) if not re.search(r"\\(usr|mingw64)\\bin\\?$", d, re.I))  # those need bash's shared objects
    env = {n: v for n, v in env.items() if n == "PATH" or n.upper() != "PATH"}
    block = ctypes.create_unicode_buffer("".join(f"{n}={v}\0" for n, v in sorted(env.items(), key=lambda x: x[0].upper())) + "\0")
    line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
    token = low_token()
    job, s, p = k.CreateJobObjectW(None, None), Startup(), Started()
    try:
        check(job, "make a job")
        info = (ctypes.c_uint64 * 18)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        ctypes.cast(info, ctypes.POINTER(w.DWORD))[4] = 0x2000 | 0x0008 | 0x0200  # end with the job, count processes, count memory
        ctypes.cast(info, ctypes.POINTER(w.DWORD))[10] = 100  # ActiveProcessLimit
        info[15] = 8 << 30  # JobMemoryLimit
        check(k.SetInformationJobObject(job, 9, info, ctypes.sizeof(info)), "set its limits")
        with tempfile.TemporaryFile() as out, open(os.devnull, "rb") as nothing:
            for f in (out, nothing): os.set_handle_inheritable(msvcrt.get_osfhandle(f.fileno()), True)
            s.cb, s.flags, s.stdin = ctypes.sizeof(s), 0x100 | 1, msvcrt.get_osfhandle(nothing.fileno())
            s.stdout = s.stderr = msvcrt.get_osfhandle(out.fileno())
            check(a.CreateProcessAsUserW(token, None, line, None, None, True, 0x4 | 0x400 | 0x08000000, block, str(cwd), ctypes.byref(s), ctypes.byref(p)), "start the command")
            try:
                if not k.AssignProcessToJobObject(job, p.process):
                    k.TerminateProcess(p.process, 1)
                    check(False, "limit the command")
                k.ResumeThread(p.thread)
                end, why = time.time() + seconds, ""
                while k.WaitForSingleObject(p.process, 100) == 258:
                    if time.time() > end: why = f"ended after {seconds} seconds"
                    elif gone(): why = "stopped"
                    elif during and during(members(job)): why = "done"
                    elif os.fstat(out.fileno()).st_size > 50 << 20: why = "ended: it wrote more than 50 MB"
                    if why: break
                code = w.DWORD()
                k.GetExitCodeProcess(p.process, ctypes.byref(code))
                k.TerminateJobObject(job, 1)  # whatever it left running
                k.WaitForSingleObject(p.process, 5000)
                size = os.fstat(out.fileno()).st_size
                out.seek(0)
                data = out.read() if size <= most else out.read(most // 2) + b"\n[... %d bytes left out ...]\n" % (size - most) + (out.seek(-(most // 2), 2), out.read())[1]
                return None if why else code.value, why, data.decode("utf8", "replace").replace("\r\n", "\n")
            finally:
                k.CloseHandle(p.thread)
                k.CloseHandle(p.process)
    finally:
        if job: k.CloseHandle(job)
        k.CloseHandle(token)


def shell():
    """PowerShell 7 if it is installed, otherwise the one in Windows. Git's bash cannot start at the low level: it needs to create shared objects."""
    # Not the one from the Microsoft Store: what a store app starts is not in the job, so it could go on after its time and without limits.
    found = (shutil.which("pwsh", path=d) for d in [*os.environ.get("PATH", "").split(os.pathsep), os.path.expandvars(r"%PROGRAMFILES%\PowerShell\7")] if d)
    new = next((p for p in found if p and "windowsapps" not in p.lower()), None)
    return [new or "powershell", "-NoProfile", "-NonInteractive", "-Command"], bool(new)
