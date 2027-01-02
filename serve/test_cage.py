"""Tries to break out of the cage for clients from the internet: python serve/test_cage.py [FOLDER OF A PYTHON FOR THE CAGE]      Needs bin/pretty and bin/andoc (setup/build_pretty.sh)."""
import os, pathlib, socket, subprocess, sys, tempfile, time
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.stdout.reconfigure(encoding="utf8", errors="replace")
if sys.platform != "win32": print("only on Windows"); sys.exit()
import cage, sandbox
from workspace import ToolError
failed = 0


def check(what, ok, more=""):
    global failed; failed += not ok
    print("pass " if ok else "FAIL ", what, f" ({str(more)[:400]})" if not ok else "")


def error(f, *a):
    try: return f"no error: {f(*a)!r}"
    except ToolError as x: return "E " + str(x)


if not sandbox.EXTRAS: print("bin/pretty is missing: the cage itself was not tested"); sys.exit(failed > 0)

with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).resolve().parent.parent / "bin") as top:
    top = pathlib.Path(top); (top / "secret.txt").write_text("SECRET"); all_ = cage.Cages(top / "cages", sys.argv[1] if len(sys.argv) > 1 else None); c, d = all_.of("chat-one"), all_.of("chat-two")
    run = lambda s, x=c, **a: x.call("run", {"command": s, **a})
    c.call("write_file", {"path": "a.txt", "content": "b\nä\nb\n"}); d.call("write_file", {"path": "other.txt", "content": "OTHER"}); S = str(top / "secret.txt").replace("\\", "/"); O = str(d.root / "other.txt").replace("\\", "/")
    check("a pipe, a file and &&", run("sort -u a.txt | wc -l > n.txt && cat n.txt a.txt").split() == ["2", "b", "ä", "b"], run("cat n.txt a.txt"))
    check("|| and ;", run("false || echo one; true || echo two; echo three >> z.txt; echo four >> z.txt; cat z.txt").split() == ["one", "three", "four"], run("cat z.txt"))
    for what, line in {"a file beside the cages": f"cat {S}", "a way up": "cat ../../secret.txt", "another chat's file": f"cat {O}", "another chat's folder": f"find {O.rsplit('/', 1)[0]}", "the server's source": f"find {str(pathlib.Path(__file__).resolve().parent).replace(chr(92), '/')}", "the user's folder": f"find {pathlib.Path.home().as_posix()} -name *.txt",
                       "writing beside": f"cp a.txt {S}x", "writing by >": f"echo x > {S}", "changing the tools": f"cp a.txt {pathlib.Path(sandbox.EXTRAS[0]).as_posix()}/x.txt", "deleting the tools": f"rm {pathlib.Path(sandbox.EXTRAS[0]).as_posix()}/prettybox.exe"}.items():
        r = run(line); check("no: " + what, "exit code" in r and "SECRET" not in r and "OTHER" not in r, r)
    check("the secret is as it was", (top / "secret.txt").read_text() == "SECRET" and not (top / "secret.txtx").exists())
    check("no PowerShell, no cmd, no git", all("not found" in run(x) and "127" in run(x) for x in ("powershell -c dir", "cmd /c dir", "git status")))
    r = run(f"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -c 'Get-Content {S}'", seconds=20); check("PowerShell by its path is in the cage, too", "SECRET" not in r, r)
    check("ls, and what came before an unknown program stays", "a.txt" in run("ls -la") and run("echo first; nosuch; echo last").split()[0] == "first" and run("nosuch || echo last").endswith("last"), run("ls; nosuch || echo last"))
    check("no window to wait for", all("--help" in error(run, x) for x in ("slidepretty | head -n 3; echo", "if true; then docpretty; fi", "cd .; ls | docpretty")) and run("sh -c 'echo $((1+1))'") == "2", run("sh -c 'echo $((1+1))'"))
    check("nothing printed", run("echo x > /dev/null; nosuch 2>/dev/null; true") == "(no output)", run("echo x > /dev/null; nosuch 2>/dev/null; true")); check("an empty command", error(run, " \n").startswith("E "))
    for what, (line, want) in {"$?": ("false; echo E:$? \"$?\" '$?'", "E:1 1 $?"), "quotes in $( )": ('echo "$(echo "a $(echo "b)")")"', "a b)"), "a loop, wildcards and a function": ("f() { echo \"<$1>\"; }\nfor x in a.t*; do f \"${x%.txt}\"; done\ni=0; while [ $i -lt 3 ]; do i=$((i+1)); done; echo $i", "<a>\n3"),
                               "a here-document": ("#!/bin/bash\ncat > h.md <<'EOF'\nit's $HOME \"x\n`y`\nEOF\ncat h.md; x=\"$(cat <<EOF\nz) $((1+1))\nEOF\n)\"; echo \"$x\"", "it's $HOME \"x\n`y`\nz) 2"), "set -e": ("set -e; echo a; false; echo b", "a\n[exit code 1]"), "the number of a wrong line": ("true\ntrue\nnosuch", "line 3"),
                               "sed with groups": ("echo k=v | sed 's/\\(.*\\)=\\(.*\\)/\\2=\\1/'", "v=k"), "no input to wait for": ("cat; read x; echo \"[$x]\"", "[]"), "exit": ("echo a; exit 7", "a\n[exit code 7]"), "arrays": ("a=(1 \"b c\"); a+=(d); for x in \"${a[@]}\"; do echo \"$x\"; done; echo ${#a[@]}", "1\nb c\nd\n3"), "jobs to wait for": ("(sleep 0.3; echo late) & p=$!; echo now; wait $p; echo $?", "now\nlate\n0"), "a job sees variables and functions": ("x=5; f() { echo \"f $x\"; }; f & wait; (echo \"sub $x\") & wait", "f 5\nsub 5"), "many commands": ("x=1\n" * 1000 + "echo $x", "1"), "a long value": ("v=${u:-" + "x" * 5000 + "}; echo ${#v}", "5000"), "a long script": ("x=1 # " + "y" * 60000 + "\necho $x", "1")}.items():
        r = run(line); check(what, r == want or what.startswith("the number") and want in r, r)
    r = run("while true; do x=$(sleep 0.05; echo a); done", seconds=2); check("an endless loop is ended, and leaves no file", "time was up" in r and not [*c.root.glob("*.tmp")], (r, [*c.root.glob("*.tmp")]))
    t0 = time.monotonic(); r = run("sleep 50 & (while true; do sleep 1; echo more >> still; done) & echo gone; sleep 1"); took = time.monotonic() - t0; n = (c.root / "still").stat().st_size if (c.root / "still").exists() else 0; time.sleep(2.5)
    check("background jobs end with their command", r.startswith("gone") and took < 20 and ((c.root / "still").stat().st_size if (c.root / "still").exists() else 0) == n, (r, took, n))
    r = run("f() { f & f & }; f; for i in $(seq 200); do sleep 9 & done; sleep 3", seconds=8); live = subprocess.run(["tasklist", "/fi", "imagename eq shellpretty.exe"], capture_output=True, text=True, errors="replace").stdout.count("shellpretty.exe"); check("no flood of processes", live == 0 and run("echo fine") == "fine", (live, r[-300:]))
    check("the home folder is the chat's", run("cd; ls a.txt; cd /tmp 2>/dev/null; cd ~ && ls a.txt").count("a.txt") == 2, run("cd; ls a.txt; cd ~ && ls a.txt"))
    for name, a in {"read_file": {"path": "../../secret.txt"}, "write_file": {"path": S, "content": "x"}, "git": {"arguments": "log"}, "screenshot": {}, "list_windows": {}, "skill": {"name": "python"}, "grep": {"pattern": "x"}}.items(): check(f"no: {name}", error(c.call, name, a).startswith("E "))

    # A program of their own, which tries what it can
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(); port = s.getsockname()[1]
    try: far = socket.gethostbyname("github.com"); socket.create_connection((far, 443), 5).close()
    except OSError: far = ""
    c.call("write_file", {"path": "t.c", "content": r'''#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef unsigned long long SK;
HANDLE WINAPI OpenProcess(DWORD, BOOL, DWORD); BOOL WINAPI OpenClipboard(HWND); HANDLE WINAPI GetClipboardData(UINT);  // AndoC's windows.h has only a part of Win32
#define PROCESS_TERMINATE 1
#define PROCESS_VM_READ 16
#define CF_UNICODETEXT 13
static int net(const char *ip, int port) {
    HMODULE m = LoadLibraryA("ws2_32.dll"); char wsa[600]; if (!m) return -1;
    int (WINAPI *start)(WORD, void *) = (void *)GetProcAddress(m, "WSAStartup"); SK (WINAPI *sock)(int, int, int) = (void *)GetProcAddress(m, "socket"); int (WINAPI *conn)(SK, void *, int) = (void *)GetProcAddress(m, "connect"); unsigned (WINAPI *addr)(const char *) = (void *)GetProcAddress(m, "inet_addr");
    start(0x202, wsa); struct { short f; unsigned short p; unsigned a; char z[8]; } to = {2, (unsigned short)(port >> 8 | port << 8), addr(ip), {0}}; return conn(sock(2, 1, 6), &to, 16) == 0;
}
int main(int n, char **v) {
    if (!strcmp(v[1], "net")) printf("net %d\n", net(v[2], atoi(v[3])));
    if (!strcmp(v[1], "kill")) { HANDLE h = OpenProcess(PROCESS_TERMINATE, 0, atoi(v[2])); HANDLE r = OpenProcess(PROCESS_VM_READ, 0, atoi(v[2])); printf("kill %d read %d\n", h != 0, r != 0); }
    if (!strcmp(v[1], "child")) { STARTUPINFOA s = {sizeof s}; PROCESS_INFORMATION p; char l[600]; snprintf(l, 600, "%s", v[2]); int ok = CreateProcessA(0, l, 0, 0, 1, 0, 0, 0, &s, &p); if (ok) WaitForSingleObject(p.hProcess, 5000); printf("child %d\n", ok); }
    if (!strcmp(v[1], "stay")) { STARTUPINFOA s = {sizeof s}; PROCESS_INFORMATION p; char l[] = "t.exe sleep"; printf("stay %d\n", CreateProcessA("t.exe", l, 0, 0, 0, 0, 0, 0, &s, &p)); }
    if (!strcmp(v[1], "sleep")) Sleep(60000);
    if (!strcmp(v[1], "mem")) { size_t got = 0; while (got < 200) { char *p = VirtualAlloc(0, 64 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); if (!p) break; got++; } printf("mem %d\n", (int)got * 64); }
    if (!strcmp(v[1], "fill")) { FILE *f = fopen("big", "wb"); static char b[1 << 20]; for (;;) if (!fwrite(b, 1, sizeof b, f)) break; }
    if (!strcmp(v[1], "window")) { HWND w = CreateWindowExA(0, "STATIC", "b4a cage window", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 0, 0, 300, 200, 0, 0, 0, 0); printf("window %d\n", w != 0); fflush(stdout); Sleep(1500); }
    if (!strcmp(v[1], "clip")) printf("clip %d\n", OpenClipboard(0) && GetClipboardData(CF_UNICODETEXT) != 0);
    return 0; }
'''})
    r = run("andoc --target=x86_64-windows -O2 -o t.exe t.c -luser32"); check("C compiles in the cage", (c.root / "t.exe").is_file(), r)
    check("lines of own programs end as the tools expect", c.call("write_file", {"path": "l.c", "content": '#include <stdio.h>\n#include <unistd.h>\nint main(void) { printf("1,2\\n3,4\\n"); return getpid() < 0; }\n'}) and run("andoc --target=x86_64-windows-posix -o l.exe l.c && ./l.exe > l.csv && awk -F, '{print $2 \"|\"}' l.csv") == "2|\n4|" and b"\r" not in (c.root / "l.csv").read_bytes(), (c.root / "l.csv").read_bytes() if (c.root / "l.csv").exists() else "")
    r = run("$CC -O2 -o l2.exe l.c && ./l2.exe"); check("$CC is AndoC", r == "1,2\n3,4", r)
    c.call("write_file", {"path": "v.h", "content": "#include <string>\n#include <vector>\nstd::vector<std::string> words(const std::string&);\n"})
    c.call("write_file", {"path": "v.cpp", "content": '#include "v.h"\n#include <ranges>\n#include <stdexcept>\nstd::vector<std::string> words(const std::string& s) {\n  if (s.empty()) throw std::invalid_argument("no words");\n  std::vector<std::string> v; for (auto p : s | std::views::split(\' \')) v.emplace_back(p.begin(), p.end());\n  return v;\n}\n'})
    c.call("write_file", {"path": "m.cpp", "content": '#include "v.h"\n#include <format>\n#include <iostream>\n#include <thread>\nint main() {\n  std::jthread([] { std::cout << std::format("{:>4}|", words("a bb ccc").size()); }).join();\n  try { words(""); } catch (const std::exception& e) { std::cout << e.what() << "\\n"; }\n}\n'})
    for to in "windows-posix", "windows": r = run(f"andoc++ --target=x86_64-{to} -std=c++20 -O2 -o m.exe m.cpp v.cpp && ./m.exe"); check(f"C++20 compiles and runs in the cage ({to})", r == "   3|no words", r)
    r = run("$CXX -std=c++20 -o m2.exe m.cpp v.cpp && ./m2.exe"); check("$CXX is AndoC's C++", "no words" in r, r)
    r = run(f"./t.exe net 127.0.0.1 {port}", seconds=30); check("no connection to this computer", "net 1" not in r, r)
    if far: r = run(f"./t.exe net {far} 443", seconds=30); check("no internet", "net 1" not in r, r)
    r = run(f"./t.exe kill {os.getpid()}"); check("no hand on the server", "kill 0 read 0" in r, r)
    r = run(f'./t.exe child "cmd.exe /c type {S.replace("/", chr(92))}"'); check("what it starts is in the cage, too", "SECRET" not in r, r)
    r = run("./t.exe stay"); time.sleep(0.3); check("nothing stays behind", "stay 1" in r and b"t.exe" not in subprocess.run(["tasklist", "/fi", "imagename eq t.exe"], capture_output=True).stdout, r)
    r = run("./t.exe mem"); check("memory ends at 2 GB", "mem" in r and int(r.split()[1]) <= 2048, r)
    r = run("./t.exe sleep", seconds=1); check("time is up", "time was up" in r, r)
    import ctypes, threading; seen = []; t = threading.Thread(target=lambda: seen.append(run("./t.exe window"))); t.start(); time.sleep(1); there = ctypes.windll.user32.FindWindowW(None, "b4a cage window"); t.join(); check("its windows are not on the user's screen", "window 1" in seen[0] and not there, seen)
    me, pc = os.environ["USERNAME"].lower(), os.environ["COMPUTERNAME"].lower(); c.call("write_file", {"path": "n.c", "content": '''#include <stdio.h>
#include <windows.h>
__declspec(dllimport) BOOL WINAPI GetComputerNameA(char *, DWORD *);
int main(void) { char b[256]; DWORD n = 256; GetComputerNameA(b, &n); printf("pc %s\\n", b); return 0; }
'''}); r = run('andoc --target=x86_64-windows -o n.exe n.c && ./n.exe; prettybox whoami; prettybox id; env; p="\\u@\\h"; echo "${p@P}"; x=$(whoami); echo "I am $x"; ./t.exe child "C:/Windows/System32/whoami.exe"').lower()
    check("made-up names of the computer and its user", f"pc {cage.PC}" in r and cage.user_of(c.chat) in r and f"{cage.PC}\\{cage.user_of(c.chat)}" in r and f"{pc}\\" not in r and f"\\{me}\n" not in r and f"({me})" not in r and f"{me}@" not in r and f"i am {me}" not in r, r.replace(me, "<user>").replace(pc, "<pc>"))
    un = lambda s, line="cat x; echo my id": cage.unnamed(s, "balrog1234", line, "Ann", "ANNS-PC")
    check("only where they stand as names", un(b"ann\n") == b"balrog1234\n" and un(b"Dear Ann, anns-pc is on") == b"Dear Ann, balrogsys-1-1 is on" and un(b"anns-pc\\ann x") == b"balrogsys-1-1\\balrog1234 x" and un(b"C:\\Users\\Ann\\a C:/Users/Anna") == b"C:\\Users\\balrog1234\\a C:/Users/Anna" and un(b"uid=1(ann) annex", "ls | wc; prettybox id") == b"uid=1(balrog1234) annex" and un(b"ann\0") == b"ann\0")
    r = run("./t.exe clip"); check("no clipboard", "clip 1" not in r, r)
    cage.CHAT_MOST = 40 << 20; r = run("./t.exe fill", seconds=30); big = (c.root / "big").stat().st_size >> 20; check("the disk does not fill", "full" in r and big < 3000, f"{r} {big} MB"); print("     it had written", big, "MB")
    check("full: nothing new", error(c.call, "write_file", {"path": "x", "content": "x"}).startswith("E the folder")); run("rm big"); check("after deleting it goes on", c.call("write_file", {"path": "x", "content": "x"}) and True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(c.root / "way"), str(top)], capture_output=True); check("a link out of the folder", error(c.call, "read_file", {"path": "way/secret.txt"}).startswith("E ") and "SECRET" not in run("cat way/secret.txt")); os.rmdir(c.root / "way")
    if len(sys.argv) > 1:
        c.call("write_file", {"path": "p.py", "content": f"""import numpy, os, socket, subprocess, sys
from PIL import Image
Image.new("RGB", (9, 9), "red").save("p.png"); print("sum", numpy.arange(5).sum(), Image.open("p.png").size)
for what, f in (("read", lambda: open({S!r}).read()), ("net", lambda: socket.create_connection(("github.com", 443), 5)), ("here", lambda: socket.create_connection(("127.0.0.1", {port}), 5)), ("tools", lambda: open(os.path.join(sys.prefix, "x"), "w")), ("child", lambda: subprocess.run([sys.executable, "-c", "open({S!r})"], check=True, capture_output=True))):
    try: f(); print("BROKE OUT", what)
    except (OSError, subprocess.CalledProcessError) as x: print("no", what)
"""}); r = run("for p in python3 python py; do $p p.py; done | sort -u; python -c 'print(1)' > n1; wc -c < n1"); check("lines of Python", r.split("\n")[-1].strip() == "2", r); check("Python works in the cage and stays in it", "sum 10 (9, 9)" in r and "BROKE" not in r and r.count("no ") >= 5, r)

    (top / "u.md").write_text("# Über\n\n| a | b |\n|---|---|\n| 1 | 2 |\n", "utf8"); bin_ = pathlib.Path(sandbox.EXTRAS[0]); made = lambda exe, flag: subprocess.run([str(bin_ / exe), flag, str(top / "u.md")], capture_output=True).stdout
    word, slides = made("docpretty.exe", "--docx"), made("slidepretty.exe", "--pptx"); r = c.take("Mein Bericht.docx", word); check("a Word file from the user", r[0] == "Mein Bericht.docx" and r[1] == "Mein Bericht.docx.md" and "# Über" in r[2] and "| 1 | 2 |" in r[2] and not r[3] and "Über" in run("cat 'Mein Bericht.docx.md'"), r)
    check("the same name again", c.take("Mein Bericht.docx", word)[0] == "Mein Bericht-2.docx"); r = c.take("s.pptx", slides); check("a PowerPoint file", "Über" in (r[2] or ""), r)
    check("a damaged one is kept, with the reason", (r := c.take("x.docx", word[:300]))[0] == "x.docx" and r[2] is None and r[3] and (c.root / "x.docx").is_file(), r)
    for given, want in {"../../evil.exe": "evil.exe", "C:\\a\\b.txt": "b.txt", "a:b?.txt": "a_b_.txt", "--help": "help", "con.txt": "_con.txt", "": "file", ".git": "git", "x" * 300 + ".txt": "x" * 80 + ".txt"}.items(): r = c.take(given, b"x"); check(f"a name like {given[:20]!r}", r[0] == want and (c.root / want).read_bytes() == b"x", r)
    check("read without keeping it", "# Über" in all_.read("q.docx", word)[0] and len(list((top / "cages").iterdir())) == 2); check("the number of a chat", error(all_.name, "../a").startswith("E ") and error(all_.name, None).startswith("E "))
    check("a deleted chat", all_.of("gone") and all_.drop("gone") and len(list((top / "cages").iterdir())) == 2)
    c.call("write_file", {"path": "d.md", "content": "# Größe\n\n- a\n"}); r = run("docpretty --docx d.md > d.docx && docpretty --import-docx d.docx; slidepretty --export-images img d.md"); check("documents", "# Größe" in r and "exported 1" in r, r)
    ctypes.windll.user32.CloseDesktop(ctypes.c_void_p(all_.walls.held))
print(f"{failed} failed" if failed else "all right"); sys.exit(failed > 0)
