// Hang watchdog (Windows). A thread that notices when the game stops presenting frames for a while
// and writes what every thread of the process is doing to tf3_dlss_hang.log (call stacks, with
// function names where symbols are found), plus a small minidump (tf3_dlss_hang.dmp) next to it.
// It never takes the layer's locks: the state line comes from a callback that only reads atomics.
//
//   hangwatch::Start(dir, stateFn)  once; dir is the mod folder
//   hangwatch::Beat()               once per game frame
#pragma once
#ifdef _WIN32
#include <windows.h>
#include <dbghelp.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>

#ifdef _MSC_VER
#pragma comment(lib, "dbghelp.lib")
#endif

namespace hangwatch {

constexpr DWORD kStallMs = 6000;      // no game frame for this long: report
constexpr uint64_t kMinFrames = 300;  // not during start-up (shader compilation, loading)
constexpr int kMaxReports = 3;

inline std::atomic<uint64_t> g_beats{0};
inline std::atomic<bool> g_started{false};
inline std::wstring g_dir;
inline std::string (*g_state)() = nullptr;
typedef HRESULT(WINAPI* PFN_GetThreadDescription)(HANDLE, PWSTR*);
inline PFN_GetThreadDescription g_getDesc = nullptr;

inline void Beat() { g_beats.fetch_add(1, std::memory_order_relaxed); }

inline std::string Narrow(const wchar_t* w) {
    if (!w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s((size_t)n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    return s;
}

// One line per frame: module!function+0x.. [file:line], or module+0x.. without symbols.
inline void WalkThread(FILE* f, HANDLE proc, HANDLE th, const CONTEXT* start) {
    CONTEXT ctx = *start;  // StackWalk64 updates it
    STACKFRAME64 sf{};
    sf.AddrPC.Offset = ctx.Rip;
    sf.AddrPC.Mode = AddrModeFlat;
    sf.AddrFrame.Offset = ctx.Rbp;
    sf.AddrFrame.Mode = AddrModeFlat;
    sf.AddrStack.Offset = ctx.Rsp;
    sf.AddrStack.Mode = AddrModeFlat;
    alignas(SYMBOL_INFO) char symBuf[sizeof(SYMBOL_INFO) + 256];
    for (int i = 0; i < 48; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, th, &sf, &ctx, nullptr, SymFunctionTableAccess64,
                         SymGetModuleBase64, nullptr))
            break;
        DWORD64 pc = sf.AddrPC.Offset;
        if (!pc) break;
        IMAGEHLP_MODULE64 mi{};
        mi.SizeOfStruct = sizeof mi;
        const char* mod = SymGetModuleInfo64(proc, pc, &mi) ? mi.ModuleName : "?";
        SYMBOL_INFO* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
        std::memset(symBuf, 0, sizeof symBuf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = 255;
        DWORD64 disp = 0;
        if (SymFromAddr(proc, pc, &disp, sym)) {
            IMAGEHLP_LINE64 line{};
            line.SizeOfStruct = sizeof line;
            DWORD ldisp = 0;
            if (SymGetLineFromAddr64(proc, pc, &ldisp, &line)) {
                const char* file = line.FileName;
                for (const char* p = line.FileName; *p; ++p)
                    if (*p == '\\' || *p == '/') file = p + 1;
                std::fprintf(f, "    %2d %s!%s+0x%llx [%s:%lu]\n", i, mod, sym->Name, (unsigned long long)disp, file,
                             line.LineNumber);
            } else
                std::fprintf(f, "    %2d %s!%s+0x%llx\n", i, mod, sym->Name, (unsigned long long)disp);
        } else
            std::fprintf(f, "    %2d %s+0x%llx\n", i, mod, (unsigned long long)(pc - mi.BaseOfImage));
    }
}

inline void Report(uint64_t beats, DWORD stalledMs) {
    FILE* f = _wfopen((g_dir + L"\\tf3_dlss_hang.log").c_str(), L"a");
    if (!f) return;
    std::time_t now = std::time(nullptr);
    char when[64] = {};
    std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    std::fprintf(f, "==== %s: no game frame for %.1f s (after %llu frames)\n", when, stalledMs / 1000.0,
                 (unsigned long long)beats);
    if (g_state) std::fprintf(f, "state: %s\n", g_state().c_str());
    std::fflush(f);

    HANDLE proc = GetCurrentProcess();
    static bool symInit = false;
    if (!symInit) {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_NO_PROMPTS | SYMOPT_FAIL_CRITICAL_ERRORS |
                      SYMOPT_LOAD_LINES);
        // local symbols only (our PDBs are found through the path in the DLL); no symbol server
        symInit = SymInitialize(proc, nullptr, TRUE) != FALSE;
    } else
        SymRefreshModuleList(proc);

    DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap != INVALID_HANDLE_VALUE) {
        THREADENTRY32 te{};
        te.dwSize = sizeof te;
        for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == self) continue;
            HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION,
                                   FALSE, te.th32ThreadID);
            if (!th) continue;
            std::string name;
            if (g_getDesc) {
                PWSTR desc = nullptr;
                if (SUCCEEDED(g_getDesc(th, &desc)) && desc) {
                    name = Narrow(desc);
                    LocalFree(desc);
                }
            }
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_FULL;
            // Suspended only while its registers are read: a hung thread doesn't move afterwards, and
            // a running one mustn't stay suspended while we allocate (it may hold the heap lock).
            bool got = false;
            if (SuspendThread(th) != (DWORD)-1) {
                got = GetThreadContext(th, &ctx) != FALSE;
                ResumeThread(th);
            }
            std::fprintf(f, "thread %lu%s%s\n", te.th32ThreadID, name.empty() ? "" : " ", name.c_str());
            if (got && symInit) WalkThread(f, proc, th, &ctx);
            std::fflush(f);
            CloseHandle(th);
        }
        CloseHandle(snap);
    }

    // The same as a minidump (Visual Studio / WinDbg open it), overwritten by each report.
    HANDLE df = CreateFileW((g_dir + L"\\tf3_dlss_hang.dmp").c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    if (df != INVALID_HANDLE_VALUE) {
        BOOL ok = MiniDumpWriteDump(proc, pid, df,
                                    (MINIDUMP_TYPE)(MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules |
                                                    MiniDumpWithHandleData),
                                    nullptr, nullptr, nullptr);
        CloseHandle(df);
        std::fprintf(f, "minidump %s\n", ok ? "written: tf3_dlss_hang.dmp" : "failed");
    }
    std::fprintf(f, "\n");
    std::fclose(f);
}

inline void Run() {
    uint64_t last = g_beats.load();
    DWORD lastChange = GetTickCount();
    bool reported = false;
    int reports = 0;
    for (;;) {
        Sleep(500);
        uint64_t b = g_beats.load(std::memory_order_relaxed);
        DWORD now = GetTickCount();
        if (b != last) {
            last = b;
            lastChange = now;
            reported = false;
            continue;
        }
        if (reported || b < kMinFrames || reports >= kMaxReports) continue;
        DWORD stalled = now - lastChange;
        if (stalled < kStallMs) continue;
        // (a minimised game may stop presenting on purpose: then a report is harmless, and there are
        // at most kMaxReports. No focus check: a hung window is replaced by a system "ghost" window.)
        reported = true;
        ++reports;
        Report(b, stalled);
    }
}

inline void Start(const std::wstring& dir, std::string (*state)()) {
    bool expected = false;
    if (!g_started.compare_exchange_strong(expected, true)) return;
    g_dir = dir;
    g_state = state;
    if (HMODULE k = GetModuleHandleW(L"kernel32.dll"))
        g_getDesc = reinterpret_cast<PFN_GetThreadDescription>(GetProcAddress(k, "GetThreadDescription"));
    std::thread([] {
        if (auto setDesc = reinterpret_cast<HRESULT(WINAPI*)(HANDLE, PCWSTR)>(
                GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription")))
            setDesc(GetCurrentThread(), L"tf3-dlss hang watchdog");
        Run();
    }).detach();
}

}  // namespace hangwatch
#endif
