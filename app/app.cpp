// balrog4arc.exe: the server and its page as a program with a window, on the WebView2 that Windows brings (the engine of Edge).
//   balrog4arc.exe [options for serve/server.py]      starts the server without a console, or joins one that runs already, and shows its page
//   balrog4arc.exe --pack FOLDER OUT VERSION          for setup/package.ps1: makes the single file that carries everything and unpacks itself once
// It lies beside serve/ and start-all-models.bat, or in bin/ below them. The single file has no such folder: it writes one, then starts the program in there.
#include "pack.hpp"
#include <WebView2.h>
#include <commctrl.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <winhttp.h>
#include <wrl.h>
#include <atomic>
#include <mutex>
#include <thread>
using Microsoft::WRL::Callback; using Microsoft::WRL::ComPtr; namespace fs = std::filesystem;

constexpr UINT TRAY = WM_APP + 1, SHOW = WM_APP + 2, NEWS = WM_APP + 3, GONE = WM_APP + 4;
constexpr wchar_t NAME[] = L"balrog4arc", KIT[] = L"https://go.microsoft.com/fwlink/p/?LinkId=2124703";
enum class At { starting, up, stopping, down };  // the server
enum Menu { OPEN = 1, BROWSER, STAY, QUIT };

struct Program {
    fs::path root; std::wstring args; int port = 8484; HWND win = nullptr; HICON icon = nullptr; HANDLE server = nullptr;  // server: only if we started it
    std::atomic<At> at{At::starting}; std::atomic<bool> leaving{false}; bool tray = false, shown = false; std::wstring failure;
    ComPtr<ICoreWebView2Controller> frame; ComPtr<ICoreWebView2> view; UINT born = 0;
    std::wstring home() const { return L"http://127.0.0.1:" + std::to_wstring(port) + L"/"; }
    fs::path notes() const { return root / "cache" / "app.ini"; }
} me;

// ---------------------------------------------------------------- small things
static std::wstring noted(const wchar_t* key, const wchar_t* usual = L"") { wchar_t b[200]; GetPrivateProfileStringW(L"app", key, usual, b, 200, me.notes().c_str()); return b; }
static void note(const wchar_t* key, const std::wstring& v) { std::error_code e; fs::create_directories(me.notes().parent_path(), e); WritePrivateProfileStringW(L"app", key, v.c_str(), me.notes().c_str()); }
static void complain(const std::wstring& what) { TaskDialog(me.win, nullptr, NAME, L"balrog4arc cannot start", what.c_str(), TDCBF_OK_BUTTON, TD_ERROR_ICON, nullptr); }
static bool dark() { DWORD v = 1, n = sizeof v; RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize", L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &v, &n); return !v; }
static std::wstring fenced(const std::wstring& s) {  // as CommandLineToArgvW reads it back
    if (!s.empty() && s.find_first_of(L" \t\"&|<>^%()") == std::wstring::npos) return s; std::wstring o = L"\""; size_t slashes = 0;
    for (wchar_t c : s) { if (c == L'\\') { slashes++; continue; } if (c == L'"') o.append(slashes * 2 + 1, L'\\'); else o.append(slashes, L'\\'); slashes = 0; o += c; } o.append(slashes * 2, L'\\'); return o + L"\""; }

// One request to the server on this computer. Returns the status, 0 if nobody answers.
static int ask(const wchar_t* verb, const wchar_t* path, std::string* body = nullptr, int wait_ms = 2000) {
    struct Shut { HINTERNET h; ~Shut() { if (h) WinHttpCloseHandle(h); } }; Shut s{WinHttpOpen(NAME, WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0)}; if (!s.h) return 0; WinHttpSetTimeouts(s.h, wait_ms, wait_ms, wait_ms, wait_ms);
    Shut c{WinHttpConnect(s.h, L"127.0.0.1", INTERNET_PORT(me.port), 0)}; Shut r{c.h ? WinHttpOpenRequest(c.h, verb, path, nullptr, nullptr, nullptr, 0) : nullptr}; if (!r.h) return 0;
    std::wstring head = L"Content-Type: application/json\r\n"; wchar_t key[300]; if (const DWORD n = GetEnvironmentVariableW(L"BALROG_API_KEY", key, 300); n && n < 300) head += L"Authorization: Bearer " + std::wstring(key) + L"\r\n";
    const bool post = !wcscmp(verb, L"POST"); char empty[] = "{}"; if (!WinHttpSendRequest(r.h, head.c_str(), DWORD(-1), post ? empty : nullptr, post ? 2 : 0, post ? 2 : 0, 0) || !WinHttpReceiveResponse(r.h, nullptr)) return 0;
    DWORD code = 0, n = sizeof code; WinHttpQueryHeaders(r.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr, &code, &n, nullptr); if (body) { char b[4096]; while (body->size() < 65536 && WinHttpReadData(r.h, b, sizeof b, &n) && n) body->append(b, n); } return int(code); }
static bool ours() { std::string page; return ask(L"GET", L"/", &page) == 200 && page.find("<title>balrog4arc") != std::string::npos; }

// ---------------------------------------------------------------- the server
static HANDLE launch(std::wstring line, const fs::path& folder, const fs::path& log) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE}; std::error_code e; fs::create_directories(log.parent_path(), e);
    HANDLE out = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, 0, nullptr), in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{sizeof si}; si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = in; si.hStdOutput = si.hStdError = out; PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, nullptr, folder.c_str(), &si, &pi); CloseHandle(in); CloseHandle(out); if (!ok) return nullptr; CloseHandle(pi.hThread); return pi.hProcess; }

static std::wstring tail(const fs::path& log) { std::ifstream in(log, std::ios::binary); std::string s((std::istreambuf_iterator<char>(in)), {}); if (s.size() > 1500) s = s.substr(s.size() - 1500); return pack::wide(s); }

// Watches the server from its start to its end, and tells the window. Runs on a thread of its own.
static void watch() {
    const auto log = me.root / "cache" / "app.log"; std::wstring wrong;
    if (!ours()) {
        if (ask(L"GET", L"/")) wrong = L"Another program uses port " + std::to_wstring(me.port) + L". Start balrog4arc.exe with --port and another number.";
        else { me.server = launch(L"cmd.exe /d /s /c \"\"" + (me.root / "start-all-models.bat").wstring() + L"\" --no-open" + me.args + L"\"", me.root, log); if (!me.server) wrong = L"The server could not be started."; }
        while (wrong.empty() && !ours()) if (WaitForSingleObject(me.server, 300) == WAIT_OBJECT_0) wrong = tail(log);
    }
    if (wrong.empty()) { me.at = At::up; PostMessageW(me.win, NEWS, 0, 0); for (int missed = 0; missed < 3;) { if (me.server) { if (WaitForSingleObject(me.server, INFINITE) == WAIT_OBJECT_0) break; } else { Sleep(2000); missed = ours() ? 0 : missed + 1; } } }
    if (me.server) { CloseHandle(me.server); me.server = nullptr; }
    me.failure = wrong; me.at = At::down; PostMessageW(me.win, me.leaving ? GONE : NEWS, 0, 0); }
static void begin() { me.at = At::starting; std::thread(watch).detach(); }

// ---------------------------------------------------------------- the window
static std::wstring escaped(const std::wstring& s) { std::wstring o; for (wchar_t c : s) { if (c == L'<') o += L"&lt;"; else if (c == L'&') o += L"&amp;"; else o += c; } return o; }
static void say(const std::wstring& title, const std::wstring& text, bool turning, const std::wstring& button = L"") {
    if (!me.view) return; const bool d = dark(); std::wstring s = L"<!doctype html><meta charset=utf-8><title>balrog4arc</title><style>body{margin:0;height:100vh;display:grid;place-content:center;justify-items:center;gap:14px;font:16px 'Segoe UI',sans-serif;background:";
    s += d ? L"#14171a;color:#e8eaed" : L"#f7f8f9;color:#1c1f23"; s += L"}h1{font-size:20px;font-weight:600;margin:0}pre{max-width:80vw;max-height:45vh;overflow:auto;white-space:pre-wrap;font:13px Consolas,monospace;opacity:.8;margin:0}button{font:inherit;padding:8px 18px;border:0;border-radius:8px;background:#0c8a60;color:#fff;cursor:pointer}i{width:28px;height:28px;border:3px solid #0c8a60;border-right-color:transparent;border-radius:50%;animation:t 1s linear infinite}@keyframes t{to{transform:rotate(1turn)}}@media(prefers-reduced-motion:reduce){i{animation:none}}</style>";
    s += (turning ? L"<i></i>" : L"") + (L"<h1>" + escaped(title) + L"</h1>") + (text.empty() ? L"" : L"<pre>" + escaped(text) + L"</pre>") + (button.empty() ? L"" : L"<button autofocus onclick=\"chrome.webview.postMessage('start')\">" + escaped(button) + L"</button>"); me.view->NavigateToString(s.c_str()); }

static void draw() { switch (me.at.load()) {
    case At::starting: say(L"Starting balrog4arc…", L"", true); break;
    case At::up: if (me.view) me.view->Navigate(me.home().c_str()); break;
    case At::stopping: say(L"Saving conversations and closing…", L"", true); break;
    case At::down: say(me.failure.empty() ? L"The server is off" : L"The server could not start", me.failure, false, me.failure.empty() ? L"Start it again" : L"Try again"); } }

static void show() { ShowWindow(me.win, IsIconic(me.win) ? SW_RESTORE : SW_SHOW); if (me.frame) me.frame->put_IsVisible(TRUE); SetForegroundWindow(me.win); }
static void outside(const std::wstring& url) { if (!url.rfind(L"https://", 0) || !url.rfind(L"http://", 0)) ShellExecuteW(me.win, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }
static bool mine(const std::wstring& url) { return !url.rfind(me.home(), 0); }

static void quit() {  // the server that we started ends in order and saves its conversations; one that was there before stays
    if (me.leaving.exchange(true)) return; if (!me.server || me.at == At::down) { DestroyWindow(me.win); return; } me.at = At::stopping; draw();
    std::thread([] { for (int i = 0; i < 100 && !ours() && me.server; i++) Sleep(200); const int got = ask(L"POST", L"/api/shutdown", nullptr, 5000);
        if (got != 200 && me.server) { const DWORD id = GetProcessId(me.server); FreeConsole(); if (AttachConsole(id)) { SetConsoleCtrlHandler(nullptr, TRUE); GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, id); } }  // with a key that we do not know: as Ctrl+Break in its window
    }).detach(); }

static void close() {
    std::wstring way = noted(L"close"); if (way.empty()) {
        TASKDIALOGCONFIG c{sizeof c}; const TASKDIALOG_BUTTON b[] = {{QUIT, L"Quit\nThe server ends and the video memory is free again."}, {STAY, L"Keep running in the background\nWhatever uses it goes on working. The icon beside the clock opens the window again."}};
        c.hwndParent = me.win; c.dwFlags = TDF_USE_COMMAND_LINKS | TDF_ALLOW_DIALOG_CANCELLATION; c.dwCommonButtons = TDCBF_CANCEL_BUTTON; c.pszWindowTitle = NAME; c.pszMainInstruction = L"What should closing the window do?"; c.pButtons = b; c.cButtons = 2; c.nDefaultButton = QUIT; c.pszVerificationText = L"Always do this"; int hit = 0; BOOL always = FALSE;
        if (TaskDialogIndirect(&c, &hit, nullptr, &always) != S_OK || (hit != QUIT && hit != STAY)) return; way = hit == STAY ? L"stay" : L"quit"; if (always) note(L"close", way); }
    if (way == L"stay") { ShowWindow(me.win, SW_HIDE); if (me.frame) me.frame->put_IsVisible(FALSE); } else quit(); }

static void icon(bool on) { NOTIFYICONDATAW n{sizeof n}; n.hWnd = me.win; n.uID = 1; n.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP; n.uCallbackMessage = TRAY; n.hIcon = me.icon; wcscpy_s(n.szTip, NAME); Shell_NotifyIconW(on ? NIM_ADD : NIM_DELETE, &n); me.tray = on; }
static void menu() { HMENU m = CreatePopupMenu(); AppendMenuW(m, MF_STRING, OPEN, L"Open"); AppendMenuW(m, MF_STRING, BROWSER, L"Open in the browser"); AppendMenuW(m, MF_SEPARATOR, 0, nullptr); AppendMenuW(m, MF_STRING | (noted(L"close") == L"stay" ? MF_CHECKED : 0), STAY, L"Keep running when the window closes"); AppendMenuW(m, MF_STRING, QUIT, me.server ? L"Quit" : L"Quit (the server stays on)"); SetMenuDefaultItem(m, OPEN, FALSE);
    POINT p; GetCursorPos(&p); SetForegroundWindow(me.win); const int k = TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, me.win, nullptr); DestroyMenu(m);
    if (k == OPEN) show(); if (k == BROWSER) outside(me.home()); if (k == STAY) note(L"close", noted(L"close") == L"stay" ? L"quit" : L"stay"); if (k == QUIT) quit(); }

static void place(bool save) { WINDOWPLACEMENT p{sizeof p}; if (save) { if (GetWindowPlacement(me.win, &p)) { const RECT& r = p.rcNormalPosition; note(L"place", std::to_wstring(r.left) + L" " + std::to_wstring(r.top) + L" " + std::to_wstring(r.right) + L" " + std::to_wstring(r.bottom) + L" " + std::to_wstring(p.showCmd == SW_SHOWMAXIMIZED)); } return; }
    RECT r{}; int big = 0; if (swscanf_s(noted(L"place").c_str(), L"%ld %ld %ld %ld %d", &r.left, &r.top, &r.right, &r.bottom, &big) == 5 && r.right - r.left > 300 && r.bottom - r.top > 200 && MonitorFromRect(&r, MONITOR_DEFAULTTONULL)) { GetWindowPlacement(me.win, &p); p.rcNormalPosition = r; p.showCmd = big ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL; SetWindowPlacement(me.win, &p); } else ShowWindow(me.win, SW_SHOWNORMAL); }

static LRESULT CALLBACK on(HWND w, UINT m, WPARAM a, LPARAM b) {
    if (m == me.born && m) { icon(true); return 0; }  // Explorer started again
    switch (m) {
    case WM_SIZE: if (me.frame) { RECT r; GetClientRect(w, &r); me.frame->put_Bounds(r); } return 0;
    case WM_MOVE: if (me.frame) me.frame->NotifyParentWindowPositionChanged(); return 0;
    case WM_SETFOCUS: if (me.frame) me.frame->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC); return 0;
    case WM_DPICHANGED: { const RECT* r = reinterpret_cast<RECT*>(b); SetWindowPos(w, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE); return 0; }
    case WM_GETMINMAXINFO: reinterpret_cast<MINMAXINFO*>(b)->ptMinTrackSize = {380, 300}; return 0;
    case WM_SETTINGCHANGE: { const BOOL d = dark(); DwmSetWindowAttribute(w, 20, &d, sizeof d); return 0; }
    case WM_CLOSE: if (!me.leaving) close(); return 0;
    case WM_QUERYENDSESSION: if (me.server) ShutdownBlockReasonCreate(w, L"Saving conversations"); return TRUE;
    case WM_ENDSESSION: if (a && me.server) { ask(L"POST", L"/api/shutdown", nullptr, 4000); if (HANDLE h = me.server) WaitForSingleObject(h, 20000); } return 0;
    case WM_DESTROY: place(true); icon(false); if (me.frame) me.frame->Close(); PostQuitMessage(0); return 0;
    case TRAY: if (LOWORD(b) == WM_LBUTTONUP) show(); if (LOWORD(b) == WM_RBUTTONUP) menu(); return 0;
    case SHOW: show(); return 0;
    case NEWS: draw(); return 0;
    case GONE: DestroyWindow(w); return 0; }
    return DefWindowProcW(w, m, a, b); }

static void wire(ICoreWebView2* v) {
    ComPtr<ICoreWebView2Settings> s; if (v->get_Settings(&s) == S_OK) s->put_IsStatusBarEnabled(FALSE); EventRegistrationToken t;
    // Only our own page is shown in this window. Everything else belongs in the browser.
    v->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>([](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* e) { LPWSTR u = nullptr; if (e->get_Uri(&u) != S_OK) return S_OK; const std::wstring url = u; CoTaskMemFree(u); if (!mine(url) && url.rfind(L"data:", 0) && url != L"about:blank") { e->put_Cancel(TRUE); outside(url); } return S_OK; }).Get(), &t);
    v->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>([](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* e) { LPWSTR u = nullptr; if (e->get_Uri(&u) != S_OK) return S_OK; const std::wstring url = u; CoTaskMemFree(u); if (!url.rfind(L"http", 0)) { e->put_Handled(TRUE); outside(url); } return S_OK; }).Get(), &t);
    v->add_WebMessageReceived(Callback<ICoreWebView2WebMessageReceivedEventHandler>([](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* e) { LPWSTR u = nullptr, x = nullptr; e->get_Source(&u); const bool page = u && mine(u); CoTaskMemFree(u); if (!page && me.at == At::down && !me.leaving && e->TryGetWebMessageAsString(&x) == S_OK) { if (x && !wcscmp(x, L"start")) { begin(); draw(); } CoTaskMemFree(x); } return S_OK; }).Get(), &t);
    v->add_ProcessFailed(Callback<ICoreWebView2ProcessFailedEventHandler>([](ICoreWebView2*, ICoreWebView2ProcessFailedEventArgs* e) { COREWEBVIEW2_PROCESS_FAILED_KIND k; if (e->get_ProcessFailedKind(&k) == S_OK && k == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED) PostMessageW(me.win, NEWS, 0, 0); return S_OK; }).Get(), &t); }

static HRESULT no_view(HRESULT h) {
    wchar_t b[300]; swprintf_s(b, L"The page could not be shown (error %08lX). It can be used in the browser meanwhile.", h); if (h == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)) { int k = 0; TaskDialog(me.win, nullptr, NAME, L"Microsoft Edge WebView2 is missing", L"The window needs this part of Windows, about 2 MB from Microsoft. Open its download page?\n\nThe page of balrog4arc opens in your browser meanwhile.", TDCBF_YES_BUTTON | TDCBF_NO_BUTTON, nullptr, &k); if (k == IDYES) outside(KIT); } else complain(b);
    std::thread([] { while (me.at == At::starting) Sleep(200); if (me.at == At::up) outside(me.home()); }).detach(); ShowWindow(me.win, SW_HIDE); return S_OK; }
static void web() {
    const auto keep = me.root / "cache" / "webview"; const HRESULT h = CreateCoreWebView2EnvironmentWithOptions(nullptr, keep.c_str(), nullptr, Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>([](HRESULT h, ICoreWebView2Environment* e) { if (FAILED(h) || !e) return no_view(h);
        return e->CreateCoreWebView2Controller(me.win, Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>([](HRESULT h, ICoreWebView2Controller* c) { if (FAILED(h) || !c) return no_view(h);
            me.frame = c; c->get_CoreWebView2(&me.view); RECT r; GetClientRect(me.win, &r); c->put_Bounds(r); wire(me.view.Get()); draw(); return S_OK; }).Get()); }).Get()); if (FAILED(h)) no_view(h); }

static int window(HINSTANCE inst) {
    const std::wstring once = std::wstring(L"balrog4arc-app-") + std::to_wstring(me.port); HANDLE one = CreateMutexW(nullptr, TRUE, once.c_str()); if (GetLastError() == ERROR_ALREADY_EXISTS) { if (HWND w = FindWindowW(once.c_str(), nullptr)) { DWORD id = 0; GetWindowThreadProcessId(w, &id); AllowSetForegroundWindow(id); PostMessageW(w, SHOW, 0, 0); } return 0; }
    SetCurrentProcessExplicitAppUserModelID(NAME); me.icon = LoadIconW(inst, MAKEINTRESOURCEW(1)); me.born = RegisterWindowMessageW(L"TaskbarCreated"); WNDCLASSW c{}; c.lpfnWndProc = on; c.hInstance = inst; c.hIcon = me.icon; c.hCursor = LoadCursorW(nullptr, IDC_ARROW); c.hbrBackground = CreateSolidBrush(dark() ? RGB(20, 23, 26) : RGB(247, 248, 249)); c.lpszClassName = once.c_str(); RegisterClassW(&c);
    const int k = int(GetDpiForSystem()); me.win = CreateWindowW(once.c_str(), NAME, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1440 * k / 96, 900 * k / 96, nullptr, nullptr, inst, nullptr); if (!me.win) return 1; const BOOL d = dark(); DwmSetWindowAttribute(me.win, 20, &d, sizeof d); place(false); icon(true); begin(); web();
    MSG m; while (GetMessageW(&m, nullptr, 0, 0) > 0) { TranslateMessage(&m); DispatchMessageW(&m); } CloseHandle(one); return 0; }

// ---------------------------------------------------------------- the single file
static fs::path chosen_before() { wchar_t b[MAX_PATH * 4]; DWORD n = sizeof b; return RegGetValueW(HKEY_CURRENT_USER, L"Software\\balrog4arc", L"Folder", RRF_RT_REG_SZ, nullptr, b, &n) ? fs::path() : fs::path(b); }
static fs::path choose() {
    ComPtr<IFileOpenDialog> d; if (CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&d)) != S_OK) return {}; DWORD o = 0; d->GetOptions(&o); d->SetOptions(o | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM); d->SetTitle(L"Folder for balrog4arc");
    ComPtr<IShellItem> i; LPWSTR p = nullptr; if (d->Show(nullptr) != S_OK || d->GetResult(&i) != S_OK || i->GetDisplayName(SIGDN_FILESYSPATH, &p) != S_OK) return {}; fs::path got = p; CoTaskMemFree(p); return got.filename() == NAME ? got : got / NAME; }

static int unpack(const fs::path& exe, const pack::Foot& f) {
    const std::string version = f.version; fs::path to = chosen_before(); const auto has = [&] { std::ifstream in(to / "VERSION"); std::string v; std::getline(in, v); while (!v.empty() && isspace(static_cast<unsigned char>(v.back()))) v.pop_back(); return v == version && fs::exists(to / "balrog4arc.exe"); };
    if (to.empty() || !has()) {
        const bool newer = !to.empty() && fs::exists(to / "serve" / "server.py"); if (to.empty()) { PWSTR p = nullptr; SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &p); to = fs::path(p) / "Programs" / NAME; CoTaskMemFree(p); }
        for (int hit = 0;;) { const std::wstring text = L"Its files, about " + std::to_wstring(f.whole >> 20) + L" MB, are written once to\n" + to.wstring() + (newer ? L"\n\nYour models, chats and settings stay as they are." : L"\n\nModels are not included. You choose and download them in the program, on the tab Downloads.");
            const TASKDIALOG_BUTTON b[] = {{1, newer ? L"Update" : L"Set up"}, {2, L"Another folder…"}}; TASKDIALOGCONFIG c{sizeof c}; c.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION; c.dwCommonButtons = TDCBF_CANCEL_BUTTON; c.pszWindowTitle = NAME; c.pszMainInstruction = newer ? L"Update balrog4arc?" : L"Set up balrog4arc?"; c.pszContent = text.c_str(); c.pButtons = b; c.cButtons = newer ? 1 : 2; c.nDefaultButton = 1; if (TaskDialogIndirect(&c, &hit, nullptr, nullptr) != S_OK) return 1; if (hit == 2) { if (auto p = choose(); !p.empty()) to = p; continue; } if (hit != 1) return 0; break; }
        struct Work { fs::path exe, to; std::atomic<int> part{0}; std::atomic<bool> stop{false}, done{false}; std::string wrong; } w{exe, to}; std::thread t([&w] { try { fs::create_directories(w.to); std::error_code e; if (const auto old = w.to / "balrog4arc.exe"; fs::exists(old) && !std::ofstream(old, std::ios::binary | std::ios::app)) throw std::runtime_error("balrog4arc is still running: quit it first"); fs::remove(w.to / "VERSION", e);
                for (auto* d : {"bin/modules", "bin/modules/cpu"}) if (fs::is_directory(w.to / d)) for (auto& f : fs::directory_iterator(w.to / d)) if (f.path().extension() == ".dll" && !fs::remove(f.path(), e)) throw std::runtime_error("balrog4arc is still running: quit it first");
                pack::open(w.exe, w.to, [&w](double x) { w.part = int(x * 1000); return !w.stop; }); fs::rename(w.to / "VERSION.new", w.to / "VERSION"); } catch (const std::exception& x) { w.wrong = x.what(); } w.done = true; });
        TASKDIALOGCONFIG c{sizeof c}; c.dwFlags = TDF_SHOW_PROGRESS_BAR | TDF_CALLBACK_TIMER; c.dwCommonButtons = TDCBF_CANCEL_BUTTON; c.pszWindowTitle = NAME; c.pszMainInstruction = L"Writing the files…"; c.lpCallbackData = LONG_PTR(&w); c.pfCallback = [](HWND h, UINT m, WPARAM, LPARAM, LONG_PTR p) -> HRESULT { auto& w = *reinterpret_cast<Work*>(p); if (m == TDN_CREATED) SendMessageW(h, TDM_SET_PROGRESS_BAR_RANGE, 0, MAKELPARAM(0, 1000)); if (m == TDN_TIMER) { SendMessageW(h, TDM_SET_PROGRESS_BAR_POS, WPARAM(w.part.load()), 0); if (w.done) EndDialog(h, IDOK); } if (m == TDN_BUTTON_CLICKED && !w.done) { w.stop = true; return S_FALSE; } return S_OK; };
        TaskDialogIndirect(&c, nullptr, nullptr, nullptr); t.join(); if (w.stop) return 0; if (!w.wrong.empty()) { complain(pack::wide(w.wrong)); return 1; }
        const std::wstring s = to.wstring(); RegSetKeyValueW(HKEY_CURRENT_USER, L"Software\\balrog4arc", L"Folder", REG_SZ, s.c_str(), DWORD((s.size() + 1) * 2));
    }
    STARTUPINFOW si{sizeof si}; PROCESS_INFORMATION pi{}; std::wstring line = fenced((to / "balrog4arc.exe").wstring()) + me.args; if (!CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, 0, nullptr, to.c_str(), &si, &pi)) { complain(L"The program in " + to.wstring() + L" could not be started."); return 1; } AllowSetForegroundWindow(pi.dwProcessId); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); return 0; }

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    int n = 0; LPWSTR* v = CommandLineToArgvW(GetCommandLineW(), &n); std::vector<std::wstring> a(v + 1, v + n); LocalFree(v); wchar_t self[32768]; GetModuleFileNameW(nullptr, self, 32768); const fs::path exe = self;
    try {
        if (!a.empty() && a[0] == L"--pack") { if (a.size() != 4) return 2; pack::make(exe, a[1], a[2], pack::utf8(a[3])); return 0; }
        if (!a.empty() && a[0] == L"--unpack") { if (a.size() != 2) return 2; pack::open(exe, a[1], [](double) { return true; }); return 0; }  // without a window, for tests
        if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) return 1; for (size_t i = 0; i < a.size(); i++) { if (a[i].find(L'"') != std::wstring::npos) { complain(L"The options may have no quotation marks."); return 2; } me.args += L" " + fenced(a[i]); if (a[i] == L"--port" && i + 1 < a.size()) me.port = _wtoi(a[i + 1].c_str()); }
        pack::Foot f; me.root = exe.parent_path(); if (me.root.filename() == "bin") me.root = me.root.parent_path(); if (fs::exists(me.root / "serve" / "server.py")) return window(inst); if (pack::foot(exe, f)) return unpack(exe, f);
        complain(L"This program belongs in the folder of balrog4arc, beside start-all-models.bat."); return 1;
    } catch (const std::exception& x) { if (!a.empty() && (a[0] == L"--pack" || a[0] == L"--unpack")) { AttachConsole(ATTACH_PARENT_PROCESS); fprintf(stderr, "%s\n", x.what()); std::ofstream(exe.parent_path() / "pack-error.txt") << x.what() << "\n"; return 1; } complain(pack::wide(x.what())); return 1; } }
