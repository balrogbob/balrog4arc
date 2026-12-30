// How much memory Windows can still promise. Video memory, pinned RAM and ordinary memory all count against it ("commit"); pages of a mapped file do not.
// Beyond the limit Windows enlarges the page file until its drive is full: it happened with Mistral and with DeepSeek (2026-12-29). So an engine that pins much
// must stay below promised() less what it takes itself, and hold the rest as pages of the model file.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <windows.h>
#endif

namespace b4a {
// How much more Windows may promise by enlarging a page file it manages itself: at most to an eighth of the drive or three times the RAM, and 6 GiB of the drive stay free (other programs ask for memory, too).
inline uint64_t page_file_room() {
#ifdef _WIN32
#pragma comment(lib, "advapi32")
    const char* const where = "SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management"; char set[512] = {}, now[512] = {}; DWORD n = sizeof set - 2, k = sizeof now - 2;
    if (RegGetValueA(HKEY_LOCAL_MACHINE, where, "PagingFiles", RRF_RT_REG_MULTI_SZ, nullptr, set, &n) || RegGetValueA(HKEY_LOCAL_MACHINE, where, "ExistingPageFiles", RRF_RT_REG_MULTI_SZ, nullptr, now, &k) || set[0] != '?') return 0;
    const char* colon = strchr(now, ':'); if (!colon || colon == now) return 0; const std::string drive = std::string(1, colon[-1]) + ":\\"; ULARGE_INTEGER mine{}, all{}, left{}; if (!GetDiskFreeSpaceExA(drive.c_str(), &mine, &all, &left)) return 0;
    WIN32_FILE_ATTRIBUTE_DATA f{}; const uint64_t size = GetFileAttributesExA((drive + "pagefile.sys").c_str(), GetFileExInfoStandard, &f) ? (uint64_t(f.nFileSizeHigh) << 32 | f.nFileSizeLow) : 0;
    MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); const uint64_t top = std::min<uint64_t>(all.QuadPart / 8, m.ullTotalPhys * 3), keep = (uint64_t(6) << 30); return std::min(left.QuadPart > keep ? left.QuadPart - keep : 0, top > size ? top - size : 0);
#else
    return 0;
#endif
}
inline uint64_t free_commit() {
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPageFile;
#else
    return ~uint64_t(0) / 2;
#endif
}
// spare: what must stay free of it for other programs that start later. Windows enlarges its file when less than a tenth is left.
struct Promise { uint64_t all, grow, spare; };
inline Promise promised() { const uint64_t grow = page_file_room(); return {free_commit() + grow, grow, (grow ? 13ull : 9ull) << 30}; }
}  // namespace b4a
