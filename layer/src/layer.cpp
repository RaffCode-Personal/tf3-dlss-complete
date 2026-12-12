// VK_LAYER_TF3_dlss - DLSS / FSR 3.1 for Transport Fever 3, as a Vulkan layer
//
//   Game frame (relevant part):    tonemap -> FSR EASU (1:1) -> FSR RCAS (1:1) -> blit to 4K -> UI
//   With the layer:                tonemap -> EASU -> RCAS -> [DLSS or FSR 3.1: EASU input + depth
//                                  + motion vectors -> 4K image] -> blit samples that image -> UI
//
//   * Installed as an implicit layer, but only active inside TransportFever3.exe (other programs
//     fail the loader negotiation, so the loader skips the layer for them).
//   * Shader identification by SPIR-V debug names (FSR EASU / RCAS / tonemap).
//   * Tracks images, views, framebuffers, render passes, layouts and descriptor sets.
//   * Adds DLSS's Vulkan extensions (and FSR's device features) at creation, initialises NGX and
//     loads amd_fidelityfx_vk.dll.
//   * After RCAS's render pass ends, records the upscaler into the game's command buffer, then
//     restores the game's graphics bindings.
//   * When the final blit draws, temporarily binds a descriptor set pointing at the upscaled image.
//   * Camera motion vectors from depth (compute), object motion by redrawing moving models with
//     last frame's model matrix, sub-pixel jitter through the scene viewport.
//   * Settings: tf3_dlss.cfg in the mod folder (or %TF3_DLSS_CFG%), reloaded live when cfg_live=1.
//     Log: tf3_dlss.log in the mod folder (or %TF3_DLSS_LOG%), falling back to %TEMP%.
// Detailed logging: first 3 frames after the game's FSR pass first runs, then every log_every frames.
//
// Copyright (c) 2026 Lucas. MIT license (see LICENSE).
// This software contains source code provided by NVIDIA Corporation.

// DLSS Complete, a fork of TF3-DLSS: its own version numbers (from 1.0.0), released under the tags dlss-complete-v<version>
// so they never meet upstream's v0.x tags. CI stamps the release version here.
#define TF3_DLSS_VERSION "1.0.0"
#define TF3_DLSS_NAME "DLSS Complete"

#include <vulkan/vulkan.h>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#include <vulkan/vk_layer.h>

#include "nvsdk_ngx_vk.h"
#include "obj_match.h"
#include "hang_watch.h"
#include "../proxy/fg_bridge.h"
#include "nvsdk_ngx_helpers_vk.h"

// AMD FidelityFX API (FSR 3.1). Headers only: amd_fidelityfx_vk.dll is loaded at run time.
#include "ffx_api/ffx_api.h"
#include "ffx_api/ffx_upscale.h"
#include "ffx_api/vk/ffx_api_vk.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>  // __rdtsc (perf=1 timings)
#else
#include <x86intrin.h>
#endif

#ifdef _WIN32
#include <windows.h>
#define TF3_EXPORT extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#define TF3_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define LAYER_NAME "VK_LAYER_TF3_dlss"

namespace {

// =============================================================================================
// Paths, process check, logging
// =============================================================================================
// Directory containing this DLL (nvngx_dlss.dll and amd_fidelityfx_vk.dll sit next to it).
std::wstring ModuleDir() {
#ifdef _WIN32
    HMODULE mod = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&ModuleDir), &mod);
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(mod, buf, MAX_PATH);
    std::wstring p(buf);
    size_t slash = p.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"." : p.substr(0, slash);
#else
    return L".";
#endif
}

// The mod folder: where tf3_dlss.cfg, the log and the README live. The DLL is in its "bin"
// subfolder in a release; in a development build there is no "bin" parent, so it's the DLL folder.
std::wstring RootDir() {
    std::wstring dir = ModuleDir();
    size_t slash = dir.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return dir;
    std::wstring leaf = dir.substr(slash + 1);
    for (auto& c : leaf) c = (wchar_t)std::towlower(c);
    return leaf == L"bin" ? dir.substr(0, slash) : dir;
}

std::wstring TempDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetTempPathW(MAX_PATH, buf);
    if (n == 0 || n >= MAX_PATH) return L".";  // n is the needed size when the buffer is too small
    std::wstring t(buf, n);
    while (!t.empty() && (t.back() == L'\\' || t.back() == L'/')) t.pop_back();
    return t.empty() ? L"." : t;
#else
    return L"/tmp";
#endif
}

std::string Narrow(const std::wstring& w) {
    std::string s;
#ifdef _WIN32
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    s.resize(n > 0 ? n : 0);
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
#else
    for (wchar_t c : w) s += (char)c;
#endif
    return s;
}

FILE* OpenFile(const std::wstring& path, const wchar_t* mode) {
#ifdef _WIN32
    return _wfopen(path.c_str(), mode);
#else
    return std::fopen(Narrow(path).c_str(), Narrow(mode).c_str());
#endif
}

// The layer is installed for every Vulkan program, but only does anything inside the game.
// TF3_DLSS_FORCE=1 makes it active in any process (testing); TF3_DLSS_DISABLE=1 turns it off.
bool IsGameProcess() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* dis = std::getenv("TF3_DLSS_DISABLE");
    const char* force = std::getenv("TF3_DLSS_FORCE");
    if (dis && *dis == '1') cached = 0;
    else if (force && *force == '1') cached = 1;
    else {
#ifdef _WIN32
        wchar_t buf[MAX_PATH] = {};
        GetModuleFileNameW(nullptr, buf, MAX_PATH);
        const wchar_t* name = std::wcsrchr(buf, L'\\');
        name = name ? name + 1 : buf;
        cached = _wcsicmp(name, L"TransportFever3.exe") == 0 ? 1 : 0;
#else
        cached = 1;
#endif
    }
    return cached != 0;
}

std::mutex g_logLock;
FILE* g_log = nullptr;
std::wstring g_logPath;
bool g_logTried = false;

void Log(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_logLock);
    if (!g_log) {
        if (g_logTried) return;
        g_logTried = true;
        const char* env = std::getenv("TF3_DLSS_LOG");
        std::vector<std::wstring> paths;
        if (env && *env) paths.push_back(std::filesystem::path(env).wstring());
        paths.push_back(RootDir() + L"\\tf3_dlss.log");
        paths.push_back(TempDir() + L"\\tf3_dlss.log");  // mod folder not writable (e.g. Program Files)
        for (const auto& p : paths)
            if ((g_log = OpenFile(p, L"w"))) {
                g_logPath = p;
                break;
            }
        if (!g_log) return;
    }
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(g_log, fmt, ap);
    va_end(ap);
    std::fputc('\n', g_log);
    std::fflush(g_log);
}

template <typename T>
std::string H(T handle) {
    char b[32];
    std::snprintf(b, sizeof b, "%p", (const void*)handle);
    return b;
}

// ---------------------------------------------------------------------------------------------
// TF3-DLSS-DID-NOT-START.txt: written into the mod folder when the game loads the layer, kept up
// to date with the reason the upscaler isn't running, and deleted once an upscaled frame has been
// shown. If the game is closed (or crashes) before that, the file tells the player what happened.
// ---------------------------------------------------------------------------------------------
std::string g_statusReason;
bool g_statusCleared = false;

std::vector<std::wstring> StatusPaths() {
    return {RootDir() + L"\\TF3-DLSS-DID-NOT-START.txt", TempDir() + L"\\TF3-DLSS-DID-NOT-START.txt"};
}

void WriteStatus(const std::string& reason) {
    if (g_statusCleared) return;
    g_statusReason = reason;
    for (const auto& p : StatusPaths()) {
        FILE* f = OpenFile(p, L"w");
        if (!f) continue;
        std::fprintf(f,
                     TF3_DLSS_NAME " " TF3_DLSS_VERSION " was loaded by Transport Fever 3, but did not upscale a frame.\n\n"
                     "Reason: %s\n\n"
                     "This file is deleted automatically as soon as DLSS or FSR runs.\n"
                     "Details are in the log: %s\n"
                     "See README.txt (\"If something is wrong\") for help.\n",
                     reason.c_str(), g_logPath.empty() ? "(no log could be written)" : Narrow(g_logPath).c_str());
        std::fclose(f);
        return;  // written to the first location that works
    }
}

void ClearStatus() {
    if (g_statusCleared) return;
    g_statusCleared = true;
    for (const auto& p : StatusPaths()) {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(p), ec);
    }
}

// =============================================================================================
// Config file (tf3_dlss.cfg)
// =============================================================================================
enum class UpscalerPref { Auto, Dlss, Fsr, Off };
const char* PrefName(UpscalerPref p) {
    switch (p) {
        case UpscalerPref::Dlss: return "dlss";
        case UpscalerPref::Fsr: return "fsr";
        case UpscalerPref::Off: return "off";
        default: return "auto";
    }
}

struct Config {
    int enabled = 1;            // start with the upscaler on
    UpscalerPref upscaler = UpscalerPref::Auto;  // auto = DLSS on NVIDIA RTX, else FSR 3.1
    int preset = 11;            // DLSS render preset (11 = K)
    int fsrColorSrgb = 1;       // FSR: the input colour is gamma-encoded (sRGB-like), not linear
    int fsrDebug = 0;           // FSR: 1 = input checks (messages in the log), 2 = also FSR's debug view
    float fsrJitterSignX = 1.f; // FSR's jitter sign, like jitter_sign_x/y for DLSS
    float fsrJitterSignY = 1.f;
    int debugKeys = 0;          // developer hotkeys (tests, draw log, motion/jitter toggles, debug view)
    int motionVectors = 1;      // 1 = camera motion vectors, 0 = zero motion (milestone 3 behaviour)
    float mvScaleX = 1.f;       // debug: multiply motion vectors (use -1 to flip an axis)
    float mvScaleY = 1.f;
    float resetDistance = 1000; // camera jump (world units per frame) that resets DLSS history
    int mvDouble = 1;           // camera motion: 1 = one reprojection matrix built in double, 0 = float (old)
    int jitter = 0;             // sub-pixel camera jitter (DLSS needs it to resolve detail); off by default for now (crash/corruption reports)
    int jitterPhases = 0;       // 0 = NVIDIA's recommendation for the current scale
    int jitterScreenPasses = 0; // debug: 1 = also jitter full-screen passes (reflections, AO, bloom), as before 0.2
    int jitterOtherTargets = 1; // jitter 3D draws into every render-size target, not just the main 3D pass
    int objectMotion = 0;       // motion vectors for moving objects (vehicles), not just the camera; off by default for now (crash/corruption reports)
    int skinMotion = 1;         // with object_motion=1: also animated models (people, animals), from their joint matrices
    int objectDepthTest = 1;    // debug: 0 = draw object motion even where the object is hidden
    int fixHighlightDepth = 1;  // keep the hover highlight's overlay from writing depth (needs a restart)
    bool mipBiasAuto = true;    // texture LOD bias: log2(render/display), -1 at 50% (needs a restart)
    float mipBias = 0.f;        // used when mipBiasAuto is false (0 = off)
    float sharpness = 0.f;      // sharpening after DLSS, 0..1 (0 = off)
    float fsrSharpness = 0.5f;  // FSR's own sharpening (RCAS), 0..1 (0 = off)
    int overlay = 0;            // 1 = on-screen info box (upscaler, sizes, sharpness, jitter)
    float overlayX = 25.f;      // its top-left corner, percent of the screen from the left ...
    float overlayY = 1.f;       // ... and from the top
    float jitterSignX = 1.f;    // flip if a still image looks fuzzy/shaky (NVIDIA guide 8.4)
    float jitterSignY = 1.f;
    int dlssDev = 0;            // 1 = NVIDIA's developer DLSS build (debug overlays, Ctrl+Alt+F12)
    int debugView = 0;          // 1 = draw motion vectors instead of the DLSS image
    float debugScale = 0.05f;   // debug view colour change per pixel of motion
    float debugObjectScale = 0.05f;  // same, for object motion (pixels written by the object pass)
    int cfgLive = 1;            // re-read this file while the game runs
    int logEvery = 600;         // detailed log every N frames (0 = only the first frames)
    int perf = 0;               // 1 = measure what the layer costs (CPU and GPU), in the log and the info box
    float perfSeconds = 5.f;    // perf=1: averaging window, seconds
    float paceSeconds = 0.f;    // >0: frame pacing report every N seconds (rendered frames and every present)
    int skipGameFsr = 0;        // don't draw the game's FSR 1 passes while DLSS/FSR 3.1 replaces their result
    int gpuCrashInfo = 0;       // GPU checkpoints + fault report in the log if the GPU crashes (off by default; needs a restart)
    int contourFix = 1;         // give the terrain contour lines an un-jittered depth (see ContourSync)
    int contourDebug = 0;       // 1 = save the game's contour depth next to ours (see ContourDebugCopies)
    int depthSnapshot = 1;      // copy the scene depth before the tonemap pass and use that copy (DepthSnapshot)
    int blitCopy = 1;           // copy the upscaled image into the game's FSR output instead of swapping the blit's input
    int blitSwap = 1;           // 0 = leave the game's blit alone (shows the game's FSR 1 image; DLSS still runs): testing
    int ownImagesViaTop = 1;    // create the layer's images through the top of the Vulkan chain (ReShade sees them)
    int nrExtensions = 1;       // enable device extensions DLSS 5 neural rendering add-ons need (push descriptors)
} g_cfg;

std::filesystem::path g_cfgPath;
std::filesystem::file_time_type g_cfgTime{};

std::string Trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// Returns true if the file was read.
bool LoadConfig() {
    if (g_cfgPath.empty()) {
        const char* env = std::getenv("TF3_DLSS_CFG");
        g_cfgPath = env && *env ? std::filesystem::path(env) : std::filesystem::path(RootDir()) / "tf3_dlss.cfg";
    }
    std::error_code ec;
    auto t = std::filesystem::last_write_time(g_cfgPath, ec);
    if (ec) {
        Log("[cfg] %s not found, using defaults", g_cfgPath.string().c_str());
        return false;
    }
    g_cfgTime = t;
    std::ifstream f(g_cfgPath);
    Config c;
    std::string line;
    while (std::getline(f, line)) {
        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = Trim(line.substr(0, eq)), v = Trim(line.substr(eq + 1));
        if (k.empty() || v.empty()) continue;
        float fv = (float)std::atof(v.c_str());
        int iv = (int)std::lround(fv);
        if (k == "enabled") c.enabled = iv;
        else if (k == "upscaler") {
            std::string lv = v;
            for (auto& ch : lv) ch = (char)std::tolower((unsigned char)ch);
            if (lv == "auto") c.upscaler = UpscalerPref::Auto;
            else if (lv == "dlss") c.upscaler = UpscalerPref::Dlss;
            else if (lv == "fsr" || lv == "fsr3") c.upscaler = UpscalerPref::Fsr;
            else if (lv == "off" || lv == "0") c.upscaler = UpscalerPref::Off;
            else Log("[cfg] upscaler=%s not understood (auto, dlss, fsr or off); using auto", v.c_str());
        }
        else if (k == "fsr_color") {
            std::string lv = v;
            for (auto& ch : lv) ch = (char)std::tolower((unsigned char)ch);
            c.fsrColorSrgb = lv != "linear";
        }
        else if (k == "fsr_debug") c.fsrDebug = iv;
        else if (k == "fsr_jitter_sign_x") c.fsrJitterSignX = fv;
        else if (k == "fsr_jitter_sign_y") c.fsrJitterSignY = fv;
        else if (k == "debug_keys") c.debugKeys = iv;
        else if (k == "overlay") c.overlay = iv;
        else if (k == "overlay_x") c.overlayX = std::min(std::max(fv, 0.f), 100.f);
        else if (k == "overlay_y") c.overlayY = std::min(std::max(fv, 0.f), 100.f);
        else if (k == "preset") c.preset = iv;
        else if (k == "motion_vectors") c.motionVectors = iv;
        else if (k == "mv_scale_x") c.mvScaleX = fv;
        else if (k == "mv_scale_y") c.mvScaleY = fv;
        else if (k == "reset_distance") c.resetDistance = fv;
        else if (k == "mv_double") c.mvDouble = iv;
        else if (k == "cfg_live") c.cfgLive = iv;
        else if (k == "debug_view") c.debugView = iv;
        else if (k == "jitter") c.jitter = iv;
        else if (k == "jitter_phases") c.jitterPhases = iv;
        else if (k == "jitter_screen_passes") c.jitterScreenPasses = iv;
        else if (k == "jitter_other_targets") c.jitterOtherTargets = iv;
        else if (k == "jitter_mode" || k == "debug_serialize") {}  // retired settings
        else if (k == "object_motion") c.objectMotion = iv;
        else if (k == "skin_motion") c.skinMotion = iv;
        else if (k == "object_depth_test") c.objectDepthTest = iv;
        else if (k == "fix_highlight_depth") c.fixHighlightDepth = iv;
        else if (k == "sharpness") c.sharpness = std::min(std::max(fv, 0.f), 1.f);
        else if (k == "fsr_sharpness") c.fsrSharpness = std::min(std::max(fv, 0.f), 1.f);
        else if (k == "mip_bias") {
            c.mipBiasAuto = v == "auto";
            c.mipBias = c.mipBiasAuto ? 0.f : fv;
        }
        else if (k == "jitter_sign_x") c.jitterSignX = fv;
        else if (k == "jitter_sign_y") c.jitterSignY = fv;
        else if (k == "dlss_dev") c.dlssDev = iv;
        else if (k == "debug_scale") c.debugScale = fv;
        else if (k == "debug_object_scale") c.debugObjectScale = fv;
        else if (k == "log_every") c.logEvery = iv;
        else if (k == "perf") c.perf = iv;
        else if (k == "perf_seconds") c.perfSeconds = std::min(std::max(fv, 1.f), 60.f);
        else if (k == "pace_seconds") c.paceSeconds = fv <= 0.f ? 0.f : std::min(std::max(fv, 1.f), 120.f);
        else if (k == "skip_game_fsr") c.skipGameFsr = iv;
        else if (k == "gpu_crash_info") c.gpuCrashInfo = iv;
        else if (k == "contour_fix") c.contourFix = iv;
        else if (k == "contour_debug") c.contourDebug = iv;
        else if (k == "depth_snapshot") c.depthSnapshot = iv;
        else if (k == "blit_copy") c.blitCopy = iv;
        else if (k == "blit_swap") c.blitSwap = iv;
        else if (k == "own_images_via_top") c.ownImagesViaTop = iv;
        else if (k == "nr_extensions") c.nrExtensions = iv;
        else if (k == "frame_generation" || k == "fg_frames") {}  // read by version.dll (proxy/fg_host.cpp)
        else Log("[cfg] unknown setting '%s' ignored", k.c_str());
    }
    g_cfg = c;
    Log("[cfg] loaded %s: enabled=%d upscaler=%s preset=%d motion_vectors=%d object_motion=%d jitter=%d (phases %d, "
        "sign %g,%g, fsr sign %g,%g) sharpness=%g fsr_sharpness=%g mip_bias=%s%g fsr_color=%s fsr_debug=%d overlay=%d debug_keys=%d "
        "dlss_dev=%d mv_scale=(%g,%g) reset_distance=%g mv_double=%d debug_view=%d cfg_live=%d log_every=%d perf=%d "
        "perf_seconds=%g skip_game_fsr=%d gpu_crash_info=%d contour_fix=%d contour_debug=%d depth_snapshot=%d blit_copy=%d",
        g_cfgPath.string().c_str(), c.enabled, PrefName(c.upscaler), c.preset, c.motionVectors, c.objectMotion,
        c.jitter, c.jitterPhases, c.jitterSignX, c.jitterSignY, c.fsrJitterSignX, c.fsrJitterSignY, c.sharpness, c.fsrSharpness,
        c.mipBiasAuto ? "auto " : "", c.mipBias, c.fsrColorSrgb ? "srgb" : "linear", c.fsrDebug, c.overlay,
        c.debugKeys, c.dlssDev, c.mvScaleX, c.mvScaleY, c.resetDistance, c.mvDouble, c.debugView, c.cfgLive, c.logEvery,
        c.perf, c.perfSeconds, c.skipGameFsr, c.gpuCrashInfo, c.contourFix, c.contourDebug, c.depthSnapshot,
        c.blitCopy);
    return true;
}

// True if the file changed on disk since it was last read.
bool ConfigChanged() {
    std::error_code ec;
    auto t = std::filesystem::last_write_time(g_cfgPath, ec);
    return !ec && t != g_cfgTime;
}

// =============================================================================================
// Dispatch bookkeeping. Dispatchable children (physical devices, queues, command buffers) share
// their parent's loader dispatch pointer, so that pointer is the map key.
// =============================================================================================
template <typename T>
void* Key(T handle) { return *reinterpret_cast<void**>(handle); }

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    uint32_t apiVersion = VK_API_VERSION_1_0;  // what the game asked for
};

// Functions we intercept (hooked) ...
#define DEVICE_HOOKS(X)                       \
    X(DestroyDevice)                          \
    X(CreateShaderModule)                     \
    X(DestroyShaderModule)                    \
    X(CreateGraphicsPipelines)                \
    X(DestroyPipeline)                        \
    X(CreateImage)                            \
    X(DestroyImage)                           \
    X(CreateImageView)                        \
    X(CreateFramebuffer)                      \
    X(CreateRenderPass)                       \
    X(CreateRenderPass2)                      \
    X(CreateRenderPass2KHR)                   \
    X(CreateSwapchainKHR)                     \
    X(DestroyBuffer)                          \
    X(AllocateMemory)                         \
    X(FreeMemory)                             \
    X(BindBufferMemory)                       \
    X(BindBufferMemory2)                      \
    X(BindBufferMemory2KHR)                   \
    X(MapMemory)                              \
    X(UnmapMemory)                            \
    X(CreateDescriptorSetLayout)              \
    X(DestroyDescriptorSetLayout)             \
    X(CreatePipelineLayout)                   \
    X(DestroyPipelineLayout)                  \
    X(AllocateDescriptorSets)                 \
    X(UpdateDescriptorSets)                   \
    X(CreateDescriptorUpdateTemplate)         \
    X(CreateDescriptorUpdateTemplateKHR)      \
    X(UpdateDescriptorSetWithTemplate)        \
    X(UpdateDescriptorSetWithTemplateKHR)     \
    X(BeginCommandBuffer)                     \
    X(CmdBindPipeline)                        \
    X(CmdBindDescriptorSets)                  \
    X(CmdPipelineBarrier)                     \
    X(CmdBeginRenderPass)                     \
    X(CmdBeginRenderPass2)                    \
    X(CmdBeginRenderPass2KHR)                 \
    X(CmdEndRenderPass)                       \
    X(CmdEndRenderPass2)                      \
    X(CmdEndRenderPass2KHR)                   \
    X(CmdDraw)                                \
    X(CmdDrawIndexed)                         \
    X(CmdBindVertexBuffers)                   \
    X(CmdBindIndexBuffer)                     \
    X(CmdSetViewport)                         \
    X(CmdSetScissor)                          \
    X(CreateSampler)                          \
    X(QueueSubmit)                            \
    X(QueuePresentKHR)                        \
    X(WaitForFences)                          \
    X(GetFenceStatus)

// ... and functions we only call ourselves.
#define DEVICE_CALLS(X)            \
    X(GetImageMemoryRequirements)  \
    X(BindImageMemory)             \
    X(CreateDescriptorPool)        \
    X(CmdClearColorImage)          \
    X(DeviceWaitIdle)              \
    X(CreateBuffer)                \
    X(GetBufferMemoryRequirements) \
    X(CreateComputePipelines)      \
    X(CmdDispatch)                 \
    X(CmdCopyBufferToImage)        \
    X(CmdPushConstants)            \
    X(CmdCopyBuffer)               \
    X(CmdCopyImageToBuffer)        \
    X(QueueWaitIdle)               \
    X(DestroyFramebuffer)          \
    X(CmdCopyImage)                \
    X(ResetDescriptorPool)         \
    X(DestroyDescriptorPool)       \
    X(DestroyImageView)            \
    X(CreateQueryPool)             \
    X(DestroyQueryPool)            \
    X(CmdResetQueryPool)           \
    X(CmdWriteTimestamp)           \
    X(GetQueryPoolResults)         \
    X(CmdDrawIndirect)             \
    X(CmdDrawIndexedIndirect)      \
    X(CmdSetCheckpointNV)          \
    X(GetQueueCheckpointDataNV)    \
    X(GetDeviceFaultInfoEXT)

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    InstanceData* instance = nullptr;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
    bool checkpoints = false;  // VK_NV_device_diagnostic_checkpoints enabled (gpu_crash_info)
    bool deviceFault = false;  // VK_EXT_device_fault enabled (gpu_crash_info)
#define X(name) PFN_vk##name name = nullptr;
    DEVICE_HOOKS(X)
    DEVICE_CALLS(X)
#undef X
};

std::mutex g_lock;
std::unordered_map<void*, InstanceData> g_instances;
std::unordered_map<void*, DeviceData> g_devices;

InstanceData* GetInstance(void* key) {
    std::lock_guard<std::mutex> lk(g_lock);
    auto it = g_instances.find(key);
    return it == g_instances.end() ? nullptr : &it->second;
}
// Every hooked call looks its device up, so each thread remembers the last answer; g_deviceGen
// (bumped when a device is created or destroyed) tells it when that answer may be stale.
std::atomic<uint32_t> g_deviceGen{0};
DeviceData* GetDevice(void* key) {
    thread_local void* lastKey = nullptr;
    thread_local DeviceData* last = nullptr;
    thread_local uint32_t lastGen = UINT32_MAX;
    uint32_t gen = g_deviceGen.load(std::memory_order_acquire);
    if (key == lastKey && gen == lastGen) return last;
    std::lock_guard<std::mutex> lk(g_lock);
    auto it = g_devices.find(key);
    if (it == g_devices.end()) return nullptr;
    lastKey = key;
    last = &it->second;
    lastGen = gen;
    return last;
}

// =============================================================================================
// Shader identification
// =============================================================================================
enum class Kind { Other, FsrEasu, FsrRcas, Compose };

const char* KindName(Kind k) {
    switch (k) {
        case Kind::FsrEasu: return "FSR_EASU";
        case Kind::FsrRcas: return "FSR_RCAS";
        case Kind::Compose: return "TONEMAP";
        default: return "other";
    }
}

// The SPIR-V keeps debug names and the text of included headers, but not the main file's source.
// These identifiers are declared only in each main file (checked against the shared headers):
//   fsr_pass0.fs / fsr_pass1.fs : UBO member "fsrSharpening"; only pass1 defines prng()
//   hdr/compose.fs              : legacyToneMapAndGammaAndContrastBump() / member "applyBloom"
Kind Classify(const void* code, size_t size) {
    std::string_view s(static_cast<const char*>(code), size);
    auto has = [&](const char* t) { return s.find(t) != std::string_view::npos; };
    if (has("fsrSharpening")) return has("prng") ? Kind::FsrRcas : Kind::FsrEasu;
    if (has("legacyToneMapAndGammaAndContrastBump") || has("applyBloom")) return Kind::Compose;
    return Kind::Other;
}

// =============================================================================================
// Resource tracking
// =============================================================================================
struct ImageInfo {
    uint32_t w = 0, h = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;  // the game's MSAA setting makes its depth multisampled
};

struct DescItem {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    VkImageView view = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, range = 0;
};

struct LayoutBinding {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count;
};

struct TemplateEntry {
    uint32_t binding, arrayElement, count;
    VkDescriptorType type;
    size_t offset, stride;
};

struct BufferInfo {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize memOffset = 0;
};

struct Mapping {
    char* ptr = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = VK_WHOLE_SIZE;  // as mapped: VK_WHOLE_SIZE means up to the end of the allocation
    VkDeviceSize end = 0;               // where the mapping ends, in bytes from the start of the allocation
};

struct BoundSet {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<uint32_t> dynOffsets;                   // raw dynamic offsets for this set (for re-binding)
    std::vector<std::pair<uint32_t, uint32_t>> dyn;     // binding -> dynamic offset (few; reused per bind)
};

// ---- Object probe (milestone 6, per-object motion vectors: feasibility check) ----------------
// Ordinary models take their world transform from a per-instance vertex attribute
// (mat4 instAttrModel, shaders/mat/vs/std/*.vs); animated ones use bone matrices in a UBO
// (set 3 binding 11, shaders/mat/vs/skinning/util.vs). The probe reads those per-instance
// matrices on two consecutive frames and logs whether objects can be followed between frames.
struct VsInfo {
    int mdlLoc = -1, posLoc = -1;
    int inflLoc = -1;  // skinned: attrInfluence (joint index + weight per component)
    bool skinned = false;
    std::string tag;  // its attr*/instAttr* input names, to recognise it (draw log, highlight fix)
    // Inputs whose values reach gl_Position (from the SPIR-V data flow), as {location, name}.
    bool traced = false;
    std::vector<std::pair<int, std::string>> posInputs;
};
struct PipeVtx {
    bool hasMdl = false, instanceRate = false, skinned = false;
    uint32_t mdlBinding = 0, stride = 0, cols = 0, comps = 0;
    uint32_t colOffset[4] = {};
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t posBinding = UINT32_MAX;
    VkFormat posFormat = VK_FORMAT_UNDEFINED;
    uint32_t posOffset = 0, posStride = 0;
    bool posInstanceRate = false;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool primitiveRestart = false;
    // skinned models: where attrInfluence comes from
    uint32_t inflBinding = UINT32_MAX;
    VkFormat inflFormat = VK_FORMAT_UNDEFINED;
    uint32_t inflOffset = 0, inflStride = 0;
    bool inflInstanceRate = false;
};
// One game draw of an animated (skinned) model, replayed by the skin pass with last frame's joints.
struct SkinDraw {
    PipeVtx layout;
    VkBuffer posBuf = VK_NULL_HANDLE, inflBuf = VK_NULL_HANDLE, ib = VK_NULL_HANDLE;
    VkDeviceSize posOff = 0, inflOff = 0, ibOff = 0;
    VkIndexType ibType = VK_INDEX_TYPE_UINT16;
    bool indexed = false;
    uint32_t count = 0, first = 0;
    int32_t vertexOffset = 0;
    VkBuffer jointsBuf = VK_NULL_HANDLE;  // the game's u_skinned block (set 3 binding 11) for this draw
    VkDeviceSize jointsOff = 0, jointsLen = 0;
    uint64_t mesh = 0;
    uint32_t cmd = 0;               // its entry in our joints/indirect buffers (assigned when recorded)
};
// One game draw of a (possibly) moving mesh, replayed by the object motion pass.
struct ObjDraw {
    PipeVtx layout;                 // vertex layout of the game's pipeline
    VkBuffer posBuf = VK_NULL_HANDLE, mdlBuf = VK_NULL_HANDLE, ib = VK_NULL_HANDLE;
    VkDeviceSize posOff = 0, mdlOff = 0, ibOff = 0;  // mdlOff already includes firstInstance
    VkIndexType ibType = VK_INDEX_TYPE_UINT16;
    bool indexed = false;
    uint32_t count = 0, first = 0, instances = 0;
    int32_t vertexOffset = 0;
    uint64_t mesh = 0;
    uint32_t dst = 0;               // first entry in our previous-matrix buffer (assigned when recorded)
    uint32_t cmd = 0;               // its draw command in our indirect buffer (assigned when recorded)
};
struct ObjProbe {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize base = 0;  // buffer offset of instance 0 (bound offset)
    uint32_t stride = 0, first = 0, count = 0, cols = 0, comps = 0;
    uint32_t colOffset[4] = {};
    uint64_t mesh = 0;  // identifies the mesh: vertex/index buffer and range
    bool skinned = false;
};

struct PipeInfo;
struct CmdState {
    Kind kind = Kind::Other;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const PipeInfo* pipe = nullptr;  // what the layer knows about `pipeline` (null: nothing)
    std::vector<BoundSet> sets;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    bool fbIsScene = false;  // current framebuffer has a full-size, non-square depth buffer (main camera)
    VkImage passDepth = VK_NULL_HANDLE;  // that depth buffer (scene passes only) ...
    uint32_t passDraws = 0;              // ... and the draws into it in this render pass:
    uint32_t passFullDraws = 0, passOddDraws = 0;  // with a viewport covering the framebuffer, or another one
    VkViewport passOddVp{};                        // (the last other one)
    // contour_fix: our copy of the game's set is bound at contourIdx in place of cs.sets[contourIdx]
    bool contourBound = false;
    uint32_t contourIdx = 0;
    VkDescriptorSet contourOurs = VK_NULL_HANDLE;
    bool jitterSet = false;  // jitter chosen for this frame (when DLSS was recorded)
    bool capture = false;    // this frame's MV/depth/colour are being copied out for analysis
    std::string capPhase;
    float jx = 0.f, jy = 0.f;  // jitter in render pixels
    uint32_t jitterIdx = 0, jitterPhases = 0;
    std::unordered_map<VkImage, VkImageLayout> layouts;  // layouts as recorded in this command buffer
    // camera UBO
    bool hasView = false;
    VkBuffer viewBuf = VK_NULL_HANDLE;
    VkDeviceSize viewOff = 0, viewRange = 0;
    // DLSS inputs gathered while recording this frame
    VkImageView colorView = VK_NULL_HANDLE;  // EASU input
    VkImage colorImage = VK_NULL_HANDLE;
    VkImage depthImage = VK_NULL_HANDLE;     // depth attachment of the tonemap pass = main depth
    VkImage rcasOut = VK_NULL_HANDLE;
    bool rcasInThisPass = false;
    bool dlssDone = false;
    bool blitCopied = false;  // the upscaled image was copied into RCAS's output (blit_copy): no swap needed
    uint32_t swaps = 0;       // draws given the upscaled image in this command buffer
    // motion vectors: the matrices for this frame are uploaded at submit into ring slot mvSlot
    bool mvPending = false;
    uint32_t mvSlot = 0;
    // object probe (milestone 6 feasibility): bound vertex/index buffers and the scene draws seen
    std::pair<VkBuffer, VkDeviceSize> vb[16] = {};
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceSize ibOff = 0;
    std::vector<struct ObjProbe> probes;
    uint32_t fbW = 0, fbH = 0;  // size of the current framebuffer
    // viewport jitter: the game's viewport and the one currently set on the command buffer
    bool hasGameVp = false, hasCurVp = false;
    VkViewport gameVp{}, curVp{};
    bool hasScissor = false;
    VkRect2D scissor{};
    VkIndexType ibType = VK_INDEX_TYPE_UINT16;
    // object motion pass recorded in this command buffer; previous matrices are filled at submit
    std::vector<ObjDraw> objDraws;
    uint32_t objSlot = 0;
    bool objPending = false;
    // skin pass recorded in this command buffer; the joints are copied at submit
    std::vector<SkinDraw> skinDraws;
    uint32_t skinSlot = 0;
    bool skinPending = false;
    // the blit search (OnDraw) only runs again when a descriptor set was bound since the last one
    uint32_t setsGen = 0, blitGen = UINT32_MAX;
    std::pair<int, int> blitHit{-1, -1};
    uint32_t viewGen = UINT32_MAX;  // setsGen when the camera buffer was last looked for (CheckForView)
    // the scene viewport seen in this command buffer, handed to g_dlss when its render pass ends
    bool hasSceneVp = false;
    VkViewport sceneVp{};
    std::shared_ptr<const std::unordered_set<uint64_t>> moving;  // g_movingSnap when the pass began
};

// Render state of a pipeline, for the scene draw log (Ctrl+Shift+L).
struct PipeState {
    uint32_t colorMask = 0;      // OR of all attachments' write masks (0 = writes no colour)
    uint32_t attachments = 0;
    bool blend = false;
    bool depthTest = false, depthWrite = false, stencil = false;
    VkCompareOp depthOp = VK_COMPARE_OP_ALWAYS;
    VkStencilOp stencilPass = VK_STENCIL_OP_KEEP;
    VkCullModeFlags cull = 0;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    std::string vsNames;         // a few identifiers from the vertex shader, to recognise it
    std::string fsNames;         // the fragment shader's textures/uniforms
};
struct PipeViewport {
    bool dynamic = false;  // viewport is dynamic state (originally, or because we made it so)
    bool patched = false;  // we made it dynamic: the game never sets it, we set staticVp
    VkViewport staticVp{};
};

struct RenderPassInfo {
    std::vector<VkImageLayout> finalLayouts;
};

// What the draw hooks need to know about a pipeline; fixed once the pipeline is created.
struct PipeInfo {
    Kind kind = Kind::Other;
    PipeViewport vp;
    bool hasVtx = false;
    PipeVtx vtx;
    bool screenPass = false;  // no depth test: a full-screen pass (not jittered by default)
    int contourSet = -1;      // the fragment shader samples colorMapDepthTex (terrain contours) here ...
    uint32_t contourBinding = 0;  // ... at this binding; -1 = it doesn't
    VkPipelineLayout layout = VK_NULL_HANDLE;  // the pipeline's layout (the blit swap binds with it)
};

// Guards everything below. Recursive: the FSR runtime may record through the loader (and so
// through our own hooks) while we hold it inside RecordUpscale.
std::recursive_mutex g_t;

// ---------------------------------------------------------------------------------------------
// Performance measurement (perf=1 in tf3_dlss.cfg), CPU side. Time spent in the layer's own code,
// by kind of call, read with the CPU's time-stamp counter (a few nanoseconds per reading). The
// driver's time isn't included: each scope ends before the call is passed on. Only the outermost
// scope on a thread counts (DLSS records through our hooks while we record it). The GPU side and
// the report are further down (GpuPerf, PerfPresent).
// ---------------------------------------------------------------------------------------------
enum PerfCat { kPerfDraw, kPerfBind, kPerfState, kPerfPass, kPerfDesc, kPerfUpscale, kPerfSubmit, kPerfPresent,
               kPerfCreate, kPerfCount };
const char* const kPerfNames[kPerfCount] = {"draws", "descriptor binds", "other commands", "render passes",
                                            "descriptor updates", "upscaler recording", "submit", "present",
                                            "shader/pipeline creation"};
struct PerfCounters {
    std::atomic<uint64_t> ticks[kPerfCount];
    std::atomic<uint64_t> calls[kPerfCount];
    std::atomic<uint64_t> lockWaits, lockWaitTicks;  // a thread had to wait for another one holding g_t
} g_perf;  // zero-initialised (global)
thread_local int t_perfDepth = 0;

struct PerfScope {
    PerfCat cat;
    uint64_t t0 = 0;
    bool active = false;
    explicit PerfScope(PerfCat c) : cat(c) {
        if (!g_cfg.perf) return;
        active = true;
        if (t_perfDepth++ == 0) t0 = __rdtsc();
    }
    ~PerfScope() {
        if (!active) return;
        --t_perfDepth;
        if (!t0) return;
        g_perf.ticks[cat].fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        g_perf.calls[cat].fetch_add(1, std::memory_order_relaxed);
    }
    PerfScope(const PerfScope&) = delete;
    PerfScope& operator=(const PerfScope&) = delete;
};

uint32_t CurrentThreadId() {
#ifdef _WIN32
    return (uint32_t)GetCurrentThreadId();
#else
    return (uint32_t)std::hash<std::thread::id>{}(std::this_thread::get_id());
#endif
}
// Frame generation is hosted by version.dll (Streamline); it does the once-per-frame present work.
std::atomic<bool> g_fgAttached{false};
// Streamline's shutdown took NGX down: no more NGX calls (tf3dlss_FgBeforeShutdown). Guarded by g_t.
bool g_ngxGone = false;
// Which thread holds g_t (0: none), for the hang watchdog's report.
std::atomic<uint32_t> g_tOwner{0};
thread_local int t_tDepth = 0;

// Holds g_t. With perf=1 it also counts the times a thread had to wait for another one.
struct TLock {
    std::recursive_mutex& m;
    explicit TLock(std::recursive_mutex& mu) : m(mu) {
        if (!m.try_lock()) {
            uint64_t t0 = g_cfg.perf ? __rdtsc() : 0;
            m.lock();
            if (t0) {
                g_perf.lockWaits.fetch_add(1, std::memory_order_relaxed);
                g_perf.lockWaitTicks.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
            }
        }
        if (&m == &g_t && t_tDepth++ == 0) g_tOwner.store(CurrentThreadId(), std::memory_order_relaxed);
    }
    ~TLock() {
        if (&m == &g_t && --t_tDepth == 0) g_tOwner.store(0, std::memory_order_relaxed);
        m.unlock();
    }
    TLock(const TLock&) = delete;
    TLock& operator=(const TLock&) = delete;
};
std::unordered_map<VkShaderModule, Kind> g_moduleKind;
std::unordered_map<VkPipeline, Kind> g_pipelineKind;
std::unordered_map<VkShaderModule, VsInfo> g_vsInfo;
std::unordered_map<VkPipeline, PipeVtx> g_pipeVtx;
std::unordered_map<VkPipeline, PipeViewport> g_pipeVp;
std::unordered_map<VkPipeline, PipeState> g_pipeState;
std::unordered_map<VkShaderModule, std::string> g_moduleTag;  // short description of each vertex shader
std::unordered_map<VkShaderModule, std::string> g_moduleRes;  // its textures/uniforms (ShaderResourceNames)
std::unordered_map<VkShaderModule, std::pair<uint32_t, uint32_t>> g_moduleContour;  // colorMapDepthTex set, binding
std::unordered_map<VkImage, ImageInfo> g_images;
std::unordered_map<VkImageView, VkImage> g_viewImage;
std::unordered_map<VkFramebuffer, std::vector<VkImageView>> g_fbViews;
std::unordered_map<VkRenderPass, RenderPassInfo> g_renderPasses;
std::unordered_map<VkImage, VkImageLayout> g_layout;  // last layout recorded anywhere
std::unordered_map<VkDescriptorSetLayout, std::vector<LayoutBinding>> g_setLayouts;
// Pipeline layouts: the set layout at each index (the blit swap checks it). Guarded by g_t.
std::unordered_map<VkPipelineLayout, std::vector<VkDescriptorSetLayout>> g_pipeLayoutSets;
std::unordered_set<VkDescriptorSetLayout> g_updateAfterBindLayouts;  // their sets need an update-after-bind pool
std::unordered_map<VkDescriptorSet, VkDescriptorSetLayout> g_setLayoutOf;
std::unordered_map<VkDescriptorSet, std::map<uint32_t, std::vector<DescItem>>> g_setContents;
std::unordered_map<VkDescriptorUpdateTemplate, std::vector<TemplateEntry>> g_templates;
std::unordered_map<VkBuffer, BufferInfo> g_buffers;
std::unordered_map<VkDeviceMemory, Mapping> g_mapped;
std::unordered_map<VkDeviceMemory, VkDeviceSize> g_memSize;  // allocation sizes, so a mapping's end is known
char* RefData(VkBuffer buf, VkDeviceSize off, VkDeviceSize len);
// vkDeviceWaitIdle needs every queue to itself, but the game submits from several threads, and our
// QueueSubmit/QueuePresent hooks call the driver outside g_t. So those driver calls hold this shared
// and WaitIdle holds it exclusively. Never taken together with g_t in the other order: the hooks
// release it before they take g_t again.
std::shared_mutex g_queueSync;
std::atomic<int> g_queueShared{0};          // driver queue calls in flight (hang report)
std::atomic<uint32_t> g_queueExclusive{0};  // thread in WaitIdle (hang report)
struct QueueShared {
    QueueShared() {
        g_queueSync.lock_shared();
        g_queueShared.fetch_add(1, std::memory_order_relaxed);
    }
    ~QueueShared() {
        g_queueShared.fetch_sub(1, std::memory_order_relaxed);
        g_queueSync.unlock_shared();
    }
    QueueShared(const QueueShared&) = delete;
    QueueShared& operator=(const QueueShared&) = delete;
};
// Waits for the whole GPU. Avoid it while the game runs: with frame generation on, Streamline's own
// threads submit and present through this layer, and its GPU work can wait on semaphores that only
// those threads signal later, so a device-wide wait (holding every queue, and usually g_t) can wait
// forever. Objects the GPU may still use are retired instead (Retire, below). What's left: device
// destruction, and settings the frame-generation setup doesn't use (debug views, FSR, the overlay).
void WaitIdle(DeviceData* d, const char* why) {
    Log("[sync] waiting for the GPU to finish (%s)%s", why,
        g_fgAttached.load(std::memory_order_relaxed) ? " with frame generation on" : "");
    std::unique_lock<std::shared_mutex> ql(g_queueSync);
    g_queueExclusive.store(CurrentThreadId(), std::memory_order_relaxed);
    d->DeviceWaitIdle(d->device);
    g_queueExclusive.store(0, std::memory_order_relaxed);
}
std::unordered_map<VkCommandBuffer, CmdState> g_cmd;  // entries are never erased, so pointers to them stay valid

// The state of a command buffer. A thread records into one command buffer at a time, so it keeps the
// last one it looked up. Caller holds g_t.
// A command buffer is recorded by one thread at a time, so its CmdState needs no lock while it is being
// recorded; only finding it in g_cmd does (on a miss of this thread's small cache).
CmdState& CmdFor(VkCommandBuffer cb) {
    thread_local VkCommandBuffer cbs[4] = {};
    thread_local CmdState* states[4] = {};
    thread_local uint32_t next = 0;
    for (uint32_t i = 0; i < 4; ++i)
        if (cbs[i] == cb && states[i]) return *states[i];
    CmdState* s;
    {
        TLock lk(g_t);
        s = &g_cmd[cb];
    }
    cbs[next] = cb;
    states[next] = s;
    next = (next + 1) % 4;
    return *s;
}

// ---- Read by the per-command hooks without g_t ---------------------------------------------------
// The game records a frame on several threads. Taking g_t in every draw, bind and state call made those
// threads queue behind each other (thousands of waits per frame, several ms). Those hooks now work on
// their own command buffer's state, on the pipeline information below and on per-frame values that are
// written under g_t (at present) and read here as atomics; they take g_t only for the few draws that
// need more: the passes the layer replaces, moving objects, the first draws looking for the camera.
std::shared_mutex g_pipeInfoLock;  // guards g_pipeInfo (written under g_t as well)
std::unordered_map<VkPipeline, std::unique_ptr<PipeInfo>> g_pipeInfo;
std::atomic<uint32_t> g_pipeInfoGen{0};  // bumped when a pipeline is destroyed: per-thread caches start over

const PipeInfo* FindPipeInfo(VkPipeline p) {
    thread_local std::unordered_map<VkPipeline, const PipeInfo*> cache;
    thread_local uint32_t cacheGen = UINT32_MAX;
    uint32_t gen = g_pipeInfoGen.load(std::memory_order_acquire);
    if (gen != cacheGen) {
        cache.clear();
        cacheGen = gen;
    }
    auto c = cache.find(p);
    if (c != cache.end()) return c->second;
    const PipeInfo* info = nullptr;
    {
        std::shared_lock<std::shared_mutex> lk(g_pipeInfoLock);
        auto it = g_pipeInfo.find(p);
        if (it != g_pipeInfo.end()) info = it->second.get();
    }
    if (info) cache.emplace(p, info);  // (not cached while unknown: it may be registered a moment later)
    return info;
}

// Guards g_setLayoutOf and g_setLayouts for the descriptor-set bind hook (written under g_t as well).
std::shared_mutex g_descLock;

struct HotState {
    std::atomic<uint64_t> frame{0};            // g_frame
    std::atomic<bool> drawLog{false};          // the draw log (Ctrl+Shift+L) covers this frame
    std::atomic<bool> probe{false};            // ProbeFrame(g_frame): read the model matrices this frame
    std::atomic<bool> objects{false};          // object motion on and some meshes known to move
    std::atomic<bool> skin{false};             // motion vectors for skinned models (people, animals)
    std::atomic<bool> jitter{false};           // ViewportJitterOn()
    std::atomic<bool> jitterScreen{false};     // jitter_screen_passes
    std::atomic<bool> jitterOther{false};      // jitter_other_targets
    std::atomic<bool> contour{false};          // ContourOn(): swap in the un-jittered depth for contour draws
    std::atomic<uint32_t> inW{0}, inH{0};      // render size
    std::atomic<uint64_t> jitterFrame{UINT64_MAX};  // the frame jitterXY belongs to
    std::atomic<uint64_t> jitterXY{0};         // that frame's jitter, two floats
} g_hot;
// The un-jittered depth (g_dlss.contourImage) was written since it was created; else it's undefined.
std::atomic<bool> g_contourWritten{false};
// Meshes that moved recently (g_movingMeshes), rebuilt at present; a render pass takes a reference.
std::shared_ptr<const std::unordered_set<uint64_t>> g_movingSnap;
VkExtent2D g_swapExtent = {0, 0};
uint32_t g_sceneRenderW = 0;  // width of the scene depth buffer = render width

uint64_t g_frame = 0;
uint64_t g_firstFsrFrame = 0;

// ---- Deferred destruction --------------------------------------------------------------------
// Objects the GPU may still be using (descriptor pools whose sets were bound in recent frames, a
// framebuffer, a DLSS feature) are destroyed kRetireFrames game frames later, at present, instead of
// waiting for the GPU (see WaitIdle). The game keeps at most a few frames in flight, frame generation
// one or two more. Caller holds g_t.
constexpr uint64_t kRetireFrames = 8;
struct Retired {
    uint64_t frame;
    std::function<void(DeviceData*)> destroy;
};
std::vector<Retired> g_retired;
void Retire(std::function<void(DeviceData*)> destroy) { g_retired.push_back({g_frame, std::move(destroy)}); }
// all = true at device destruction (after a wait), else only what is old enough.
void RunRetired(DeviceData* d, bool all) {
    if (!d || g_retired.empty()) return;
    size_t keep = 0;
    for (size_t i = 0; i < g_retired.size(); ++i) {
        if (all || g_retired[i].frame + kRetireFrames <= g_frame) g_retired[i].destroy(d);
        else g_retired[keep++] = std::move(g_retired[i]);
    }
    g_retired.resize(keep);
}

// Our descriptor pools remember how they were made, so RenewPool can swap a pool for a fresh one and
// retire the old one (with every set in it) instead of waiting for the GPU and resetting it.
struct PoolSpec {
    VkDescriptorPoolCreateFlags flags = 0;
    uint32_t maxSets = 0;
    std::vector<VkDescriptorPoolSize> sizes;
};
std::unordered_map<VkDescriptorPool, PoolSpec> g_poolSpecs;
VkResult CreatePool(DeviceData* d, const VkDescriptorPoolCreateInfo* pi, VkDescriptorPool* pool) {
    VkResult r = d->CreateDescriptorPool(d->device, pi, nullptr, pool);
    if (r == VK_SUCCESS)
        g_poolSpecs[*pool] = {pi->flags, pi->maxSets,
                              std::vector<VkDescriptorPoolSize>(pi->pPoolSizes, pi->pPoolSizes + pi->poolSizeCount)};
    return r;
}
// The sets allocated from `pool` must not be used for new work after this.
void RenewPool(DeviceData* d, VkDescriptorPool& pool) {
    if (!pool) return;
    auto it = g_poolSpecs.find(pool);
    if (it == g_poolSpecs.end()) {  // not made by CreatePool (can't happen): the old way
        WaitIdle(d, "descriptor pool reset");
        d->ResetDescriptorPool(d->device, pool, 0);
        return;
    }
    PoolSpec spec = it->second;
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = spec.flags;
    pi.maxSets = spec.maxSets;
    pi.poolSizeCount = (uint32_t)spec.sizes.size();
    pi.pPoolSizes = spec.sizes.data();
    VkDescriptorPool fresh = VK_NULL_HANDLE;
    if (CreatePool(d, &pi, &fresh) != VK_SUCCESS) {
        WaitIdle(d, "out of memory for a new descriptor pool");
        d->ResetDescriptorPool(d->device, pool, 0);
        return;
    }
    VkDescriptorPool old = pool;
    g_poolSpecs.erase(old);
    Retire([old](DeviceData* dd) { dd->DestroyDescriptorPool(dd->device, old, nullptr); });
    pool = fresh;
}
// Frame generation (version.dll hosts it with Streamline, see proxy/fg_bridge.h): what this frame
// gives it, recorded when the frame is upscaled, and the camera of this and the previous frame.
struct FgRecord {
    uint64_t frame = UINT64_MAX;
    Tf3FgImage depth{}, mvec{}, hudless{};
    float jitter[2] = {0.f, 0.f};
    bool reset = true;
} g_fgRec;
struct FgCamera {
    uint64_t frame = UINT64_MAX, prevFrame = UINT64_MAX;
    float cur[116] = {}, prev[116] = {};
} g_fgCam;
uint64_t g_lastViewLogFrame = UINT64_MAX;
uint64_t g_lastBlitLogFrame = UINT64_MAX;
uint64_t g_lastDlssFrame = UINT64_MAX;
uint64_t g_lastSwapFrame = UINT64_MAX;
// The last frames in brief, logged after a GPU crash: what the layer did in each (ReportDeviceLost).
struct FrameNote {
    uint64_t frame = UINT64_MAX;
    bool upscaled = false, swapped = false, fgInputs = false;
    uint32_t submits = 0, cbs = 0;
};
constexpr size_t kFrameNotes = 32;
FrameNote g_frameNotes[kFrameNotes];
std::atomic<uint32_t> g_frameSubmits{0}, g_frameCbs{0};  // this frame so far

bool LogFrame(uint64_t f) {
    if (g_firstFsrFrame && f >= g_firstFsrFrame && f < g_firstFsrFrame + 3) return true;
    return g_firstFsrFrame && g_cfg.logEvery > 0 && f % (uint64_t)g_cfg.logEvery == 0;
}

bool IsDepthFormat(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
bool HasStencil(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
bool IsImageType(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}
bool IsBufferType(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
           t == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || t == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}
bool IsDynamic(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || t == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

const char* FormatName(VkFormat f) {
    switch (f) {
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return "R11G11B10_FLOAT";
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return "B10G10R10A2_UNORM";
        case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
        case VK_FORMAT_D24_UNORM_S8_UINT: return "D24S8";
        case VK_FORMAT_D32_SFLOAT: return "D32F";
        case VK_FORMAT_D16_UNORM: return "D16";
        case VK_FORMAT_R8_UNORM: return "R8_UNORM";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "R16G16B16A16_FLOAT";
        case VK_FORMAT_R16G16_SFLOAT: return "R16G16_FLOAT";
        default: return nullptr;
    }
}

std::string ImageDesc(VkImage img) {  // caller holds g_t
    auto it = g_images.find(img);
    if (it == g_images.end()) return H(img) + " (untracked)";
    char b[160];
    const char* fn = FormatName(it->second.fmt);
    std::snprintf(b, sizeof b, "%s %ux%u %s%s usage=0x%x", H(img).c_str(), it->second.w, it->second.h,
                  fn ? fn : "fmt#", fn ? "" : std::to_string((int)it->second.fmt).c_str(), (unsigned)it->second.usage);
    return b;
}
VkImage ViewImage(VkImageView v) {
    auto it = g_viewImage.find(v);
    return it == g_viewImage.end() ? VK_NULL_HANDLE : it->second;
}
std::vector<VkImage> FbImages(VkFramebuffer fb) {
    std::vector<VkImage> out;
    auto it = g_fbViews.find(fb);
    if (it != g_fbViews.end())
        for (VkImageView v : it->second) out.push_back(ViewImage(v));
    return out;
}
void NoteContourRewrite(VkDescriptorSet set);
void StoreDesc(VkDescriptorSet set, uint32_t binding, uint32_t element, const DescItem& d) {
    if (g_cfg.contourDebug) NoteContourRewrite(set);
    auto& v = g_setContents[set][binding];
    if (v.size() <= element) v.resize(element + 1);
    v[element] = d;
}
VkImageLayout CurrentLayout(const CmdState& cs, VkImage img) {
    auto a = cs.layouts.find(img);
    if (a != cs.layouts.end()) return a->second;
    auto b = g_layout.find(img);
    return b == g_layout.end() ? VK_IMAGE_LAYOUT_MAX_ENUM : b->second;
}
void SetLayout(CmdState& cs, VkImage img, VkImageLayout l) {
    cs.layouts[img] = l;
    g_layout[img] = l;
}

// =============================================================================================
// Camera UBO (std140 layout of "View" in shaders/pbr/view.h.glsl)
// =============================================================================================
constexpr size_t kViewSize = 464;
namespace ViewOff {
constexpr size_t projView = 0, projViewInverse = 64, proj = 128, view = 256, camPos = 384, near_ = 416,
                 far_ = 420, width = 428, height = 432, fov = 456;
}

void MatMul(const float* a, const float* b, float* out) {  // column-major: out = a * b
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + r] * b[c * 4 + k];
            out[c * 4 + r] = s;
        }
}
float MaxDiff(const float* a, const float* b) {
    float m = 0;
    for (int i = 0; i < 16; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void LogViewFromMemory(const CmdState& cs) {  // caller holds g_t
    const char* p = RefData(cs.viewBuf, cs.viewOff, kViewSize);
    if (!p) {
        Log("[view] camera UBO memory is not host-mapped");
        return;
    }
    float pv[16], pvi[16], proj[16], view[16], tmp[16], ident[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::memcpy(pv, p + ViewOff::projView, 64);
    std::memcpy(pvi, p + ViewOff::projViewInverse, 64);
    std::memcpy(proj, p + ViewOff::proj, 64);
    std::memcpy(view, p + ViewOff::view, 64);
    float cam[3], nearF, farF, fov;
    int32_t width, height;
    std::memcpy(cam, p + ViewOff::camPos, 12);
    std::memcpy(&nearF, p + ViewOff::near_, 4);
    std::memcpy(&farF, p + ViewOff::far_, 4);
    std::memcpy(&width, p + ViewOff::width, 4);
    std::memcpy(&height, p + ViewOff::height, 4);
    std::memcpy(&fov, p + ViewOff::fov, 4);
    MatMul(proj, view, tmp);
    float e1 = MaxDiff(tmp, pv);
    MatMul(pv, pvi, tmp);
    float e2 = MaxDiff(tmp, ident);
    Log("[view] frame %llu: %dx%d near=%.3g far=%.3g fov=%.4g cam=(%.1f, %.1f, %.1f) %s",
        (unsigned long long)g_frame, width, height, nearF, farF, fov, cam[0], cam[1], cam[2],
        (e1 < 1e-2f && e2 < 1e-2f) ? "LOOKS RIGHT" : "MISMATCH");
}

// Camera UBO = set 0, binding 10, >= kViewSize bytes, taken from a draw into the main scene
// framebuffer. (Other passes - shadow cascades, environment cubemaps - use their own cameras.)
void CheckForView(CmdState& cs) {
    if (cs.hasView || cs.sets.empty() || !cs.fbIsScene) return;
    cs.viewGen = cs.setsGen;  // BeforeDraw looks again only after another bind
    const BoundSet& bs = cs.sets[0];
    auto c = g_setContents.find(bs.set);
    if (c == g_setContents.end()) return;
    auto b = c->second.find(10);
    if (b == c->second.end() || b->second.empty()) return;
    const DescItem& d = b->second[0];
    if (!(d.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || d.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) return;
    if (d.range != VK_WHOLE_SIZE && d.range < kViewSize) return;
    VkDeviceSize off = d.offset;
    for (const auto& [binding, o] : bs.dyn)
        if (binding == 10) off += o;
    cs.hasView = true;
    cs.viewBuf = d.buffer;
    cs.viewOff = off;
    cs.viewRange = d.range;
}

// Returns {set index, binding} of the first bound image descriptor that views `img`, or {-1,-1}.
std::pair<int, int> FindSampled(const CmdState& cs, VkImage img) {
    for (size_t si = 0; si < cs.sets.size(); ++si) {
        auto c = g_setContents.find(cs.sets[si].set);
        if (c == g_setContents.end()) continue;
        for (auto& [binding, items] : c->second)
            for (auto& d : items)
                if (IsImageType(d.type) && d.view && ViewImage(d.view) == img) return {(int)si, (int)binding};
    }
    return {-1, -1};
}

// =============================================================================================
// DLSS state
// =============================================================================================
enum class Backend { None, Dlss, Fsr, Test };
const char* BackendName(Backend b) {
    return b == Backend::Dlss ? "DLSS" : b == Backend::Fsr ? "FSR 3.1" : b == Backend::Test ? "test upscaler" : "none";
}
// TF3_DLSS_TEST_UPSCALER=1 (the test harness): a bilinear resize (test_upscale.comp) replaces DLSS and
// FSR 3.1, so everything around the upscaler can be tested on any GPU. Not a cfg setting on purpose.
bool TestUpscaler() {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("TF3_DLSS_TEST_UPSCALER");
        on = e && *e == '1' ? 1 : 0;
    }
    return on != 0;
}

// Shared upscaler state (the name is historical: it holds DLSS and everything common to both).
struct Dlss {
    bool ngxReady = false;       // NGX initialised and DLSS reported available
    bool enabled = true;         // Ctrl+Shift+D toggle
    bool failed = false;         // DLSS failed permanently (auto mode then uses FSR)
    bool ngxInited = false;
    bool imagesFailed = false;   // couldn't create our images (out of video memory?)
    std::string why = "not initialised";  // why DLSS isn't available
    Backend backend = Backend::None;      // the upscaler in use
    int override_ = -1;          // Ctrl+Shift+U: forced backend (Backend as int), -1 = follow the cfg
    DeviceData* dev = nullptr;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* handle = nullptr;
    uint32_t featInW = 0, featInH = 0, featOutW = 0, featOutH = 0;  // the DLSS feature's sizes
    uint32_t inW = 0, inH = 0, outW = 0, outH = 0;  // render and output size of our images
    // camera (last values seen at submit; used by FSR, which records before this frame's submit)
    float camNear = 0.5f, camFar = 10000.f, camFovY = 1.0f;
    // depth as R32_SFLOAT, written by the motion-vector pass (FSR reads this, not the D24S8 buffer)
    VkImage depth32Image = VK_NULL_HANDLE;
    VkImageView depth32View = VK_NULL_HANDLE;
    // the same with the jitter taken out, for the terrain contour lines (ContourSync); written by the
    // motion-vector pass, then read by the next frame's terrain draws
    VkImage contourImage = VK_NULL_HANDLE;
    VkImageView contourView = VK_NULL_HANDLE;
    bool resetNext = true;
    // our resources
    VkImage outImage = VK_NULL_HANDLE;
    VkImageView outView = VK_NULL_HANDLE;
    VkImageLayout outLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage mvImage = VK_NULL_HANDLE;
    VkImageView mvView = VK_NULL_HANDLE;
    VkImageLayout mvLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    int presetInUse = -1;
    // motion-vector compute pass
    bool mvReady = false;
    VkDescriptorSetLayout mvSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout mvPipeLayout = VK_NULL_HANDLE;
    VkPipeline mvPipeline = VK_NULL_HANDLE;
    VkDescriptorPool mvPool = VK_NULL_HANDLE;
    VkDescriptorSet mvSet = VK_NULL_HANDLE;  // the one for the current depth view (from mvSets)
    // The game alternates between depth buffers (one per frame in flight), so keep a descriptor set
    // per view instead of rewriting one (which would need a full GPU wait every frame).
    std::vector<std::pair<VkImageView, VkDescriptorSet>> mvSets, objSets, dbgSets;
    VkSampler pointSampler = VK_NULL_HANDLE;
    VkBuffer mvBuffer = VK_NULL_HANDLE;   // packed half2 per pixel, copied into mvImage
    VkBuffer uboBuffer = VK_NULL_HANDLE;  // kMvSlots x kMvStride, host-visible
    char* uboPtr = nullptr;
    VkImageView mvDepthView = VK_NULL_HANDLE;  // depth view currently written into mvSet
    bool mvSetUsed = false;
    // the motion pass's set 1: what the un-jittered depth for the contour lines is made from (the
    // game's colorMapDepthTex, or the scene depth until a terrain draw was seen), one set per view
    VkDescriptorSetLayout contourSrcLayout = VK_NULL_HANDLE;
    VkDescriptorPool contourSrcPool = VK_NULL_HANDLE;
    std::vector<std::pair<VkImageView, VkDescriptorSet>> contourSrcSets;
    // camera history
    bool havePrev = false;
    float prevPV[16] = {};
    float prevCam[3] = {};
    uint64_t mvNoViewWarned = 0;
    uint64_t mvCounter = 0;
    uint64_t jitterIndex = 0;
    uint32_t jitterHold = 0;
    // One jitter per frame, shared by every command buffer that frame (see FrameJitter).
    uint64_t jitterFrame = UINT64_MAX;
    float frameJx = 0.f, frameJy = 0.f;
    uint32_t frameJitterIdx = 0, frameJitterPhases = 0;
    uint64_t mvBadViewWarned = 0;
    // debug view (motion vectors drawn into the output image)
    VkDescriptorSetLayout dbgSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout dbgPipeLayout = VK_NULL_HANDLE;
    VkPipeline dbgPipeline = VK_NULL_HANDLE;
    VkDescriptorPool dbgPool = VK_NULL_HANDLE;
    VkDescriptorSet dbgSet = VK_NULL_HANDLE;
    VkImageView dbgBoundMv = VK_NULL_HANDLE;
    VkBuffer dbgBoundCamBuf = VK_NULL_HANDLE;
    VkImageView dbgBoundView = VK_NULL_HANDLE;
    VkImageView dbgBoundColor = VK_NULL_HANDLE;
    VkSampler dbgSampler = VK_NULL_HANDLE;
    bool dbgSetUsed = false;
    bool dbgFailed = false;
    std::unordered_map<VkImage, VkImageView> depthViews;  // depth-aspect views we created
    // Scene depth snapshot (DepthSnapshot, depth_snap.comp): taken right before the tonemap pass
    VkRenderPass composeRp = VK_NULL_HANDLE;  // the tonemap pass's render pass, learned from its draws
    VkImage sceneDepth = VK_NULL_HANDLE;      // the depth buffer most scene draws go to (learned per frame)
    uint64_t composeFrame = UINT64_MAX;       // frame of the last tonemap draw: no copies after it
    std::unordered_map<VkImage, uint64_t> sceneDepthDraws;  // this frame: draws per scene depth buffer
    VkImage snapImage = VK_NULL_HANDLE;       // R32F, render size
    VkImageView snapView = VK_NULL_HANDLE;
    uint32_t snapW = 0, snapH = 0;
    VkImage snapSrc = VK_NULL_HANDLE;  // the game depth it was taken from ...
    uint64_t snapFrame = UINT64_MAX;   // ... on this frame
    VkDescriptorSetLayout snapSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout snapPipeLayout = VK_NULL_HANDLE;
    VkPipeline snapPipeline = VK_NULL_HANDLE;
    VkPipeline snapMsPipeline = VK_NULL_HANDLE;  // for a multisampled depth buffer (sample 0)
    VkSampler snapSampler = VK_NULL_HANDLE;       // nearest; its own (the copy runs before the other passes exist)
    VkDescriptorPool snapPool = VK_NULL_HANDLE;
    std::vector<std::pair<VkImageView, VkDescriptorSet>> snapSets;
    bool snapSetUsed = false, snapFailed = false, snapLogged = false, snapUsedLogged = false;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::unordered_map<VkDescriptorSetLayout, VkDescriptorSet> blitSets;  // our sets, keyed by layout
    // sharpening after DLSS
    bool shpFailed = false, shpSetUsed = false;
    VkDescriptorSetLayout shpSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout shpPipeLayout = VK_NULL_HANDLE;
    VkPipeline shpPipeline = VK_NULL_HANDLE;
    VkDescriptorPool shpPool = VK_NULL_HANDLE;
    VkDescriptorSet shpSet = VK_NULL_HANDLE;
    VkImage shpImage = VK_NULL_HANDLE;   // temporary result, copied back into outImage
    VkImageView shpView = VK_NULL_HANDLE;
    VkImageView shpBoundOut = VK_NULL_HANDLE;
    // test upscaler (TestUpscaler)
    bool tstFailed = false;
    VkDescriptorSetLayout tstSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout tstPipeLayout = VK_NULL_HANDLE;
    VkPipeline tstPipeline = VK_NULL_HANDLE;
    VkDescriptorPool tstPool = VK_NULL_HANDLE;
    VkSampler tstSampler = VK_NULL_HANDLE;
    VkImageView tstBoundOut = VK_NULL_HANDLE;  // the output view the cached sets point at
    std::vector<std::pair<VkImageView, VkDescriptorSet>> tstSets;  // one per input colour view
    bool tstSetUsed = false;
    // on-screen info box (overlay.comp)
    bool ovFailed = false, ovSetUsed = false;
    VkDescriptorSetLayout ovSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout ovPipeLayout = VK_NULL_HANDLE;
    VkPipeline ovPipeline = VK_NULL_HANDLE;
    VkDescriptorPool ovPool = VK_NULL_HANDLE;
    VkDescriptorSet ovSet = VK_NULL_HANDLE;
    VkImageView ovBoundOut = VK_NULL_HANDLE;
    VkBuffer ovBuffer = VK_NULL_HANDLE;  // font + kOvSlots text slots, host-visible
    char* ovPtr = nullptr;
    uint64_t ovCounter = 0;
    // object motion pass
    VkViewport sceneVp{};  // the game's viewport for the scene passes (without our jitter)
    bool sceneVpValid = false;
    bool objFailed = false;
    VkDescriptorSetLayout objSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout objPipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool objPool = VK_NULL_HANDLE;
    VkDescriptorSet objSet = VK_NULL_HANDLE;
    VkImageView objDepthView = VK_NULL_HANDLE;
    bool objSetUsed = false;
    VkRenderPass objRenderPass = VK_NULL_HANDLE;
    VkFramebuffer objFb = VK_NULL_HANDLE;
    VkImageView objFbView = VK_NULL_HANDLE;
    VkShaderModule objVs = VK_NULL_HANDLE, objFs = VK_NULL_HANDLE;
    std::map<std::string, VkPipeline> objPipelines;  // keyed by vertex layout
    VkBuffer objBuf = VK_NULL_HANDLE;  // previous-frame model matrices, kObjSlots x kObjMax x 64 bytes
    char* objPtr = nullptr;
    // the object pass's draw commands, kObjSlots x kObjMax: written at submit, with no instances for
    // a draw none of whose instances moved (most of them: parked and waiting vehicles)
    VkBuffer objIndBuf = VK_NULL_HANDLE;
    char* objIndPtr = nullptr;
    uint64_t objCounter = 0;
    // skinned models (people, animals): kSkinSlots x kSkinMax entries of this frame's and last frame's
    // joints, and the skin pass's draw commands (enabled at submit for the models that moved)
    VkDescriptorSetLayout skinSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout skinPipeLayout = VK_NULL_HANDLE;
    VkDescriptorSet skinSet = VK_NULL_HANDLE;
    VkShaderModule skinVs = VK_NULL_HANDLE;
    std::map<std::string, VkPipeline> skinPipelines;  // keyed by vertex layout
    VkBuffer skinBuf = VK_NULL_HANDLE;
    char* skinPtr = nullptr;
    VkBuffer skinIndBuf = VK_NULL_HANDLE;
    char* skinIndPtr = nullptr;
    bool skinFailed = false;
    uint64_t skinCounter = 0;
    std::vector<VkDeviceMemory> memories;
} g_dlss;

void NGX_LogCallback(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
    std::string m(message ? message : "");
    while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) m.pop_back();
    Log("[ngx] %s", m.c_str());
}

uint32_t FindMemoryType(DeviceData* d, uint32_t typeBits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties mp{};
    d->instance->GetPhysicalDeviceMemoryProperties(d->physicalDevice, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    return UINT32_MAX;
}

// The top of the device's Vulkan chain, as the game calls it (through the loader). The layer's own images
// are created there, not with the next layer's functions: layers above this one then see them too - ReShade
// and its add-ons (the RenoDX DLSS 5 neural rendering add-on needs to know the DLSS output image's size
// and format, which it learns when ReShade sees the image created). Our own hooks handle those calls
// like the game's. Falls back to the next layer when the loader can't be found.
struct TopFns {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
} g_top;
const TopFns* Top(DeviceData* d) {
    if (g_top.device == d->device) return g_top.CreateImage ? &g_top : nullptr;
    g_top = TopFns{};
    g_top.device = d->device;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
#ifdef _WIN32
    if (HMODULE loader = GetModuleHandleW(L"vulkan-1.dll"))
        gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(loader, "vkGetDeviceProcAddr"));
#else
    if (void* loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_NOLOAD)) {
        gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(loader, "vkGetDeviceProcAddr"));
        dlclose(loader);
    }
#endif
    if (!gdpa) {
        Log("[image] the Vulkan loader isn't reachable: own images are created below the layers above this one");
        return nullptr;
    }
#define TOP(name) g_top.name = reinterpret_cast<PFN_vk##name>(gdpa(d->device, "vk" #name))
    TOP(CreateImage);
    TOP(DestroyImage);
    TOP(BindImageMemory);
    TOP(CreateImageView);
    TOP(DestroyImageView);
#undef TOP
    if (!g_top.CreateImage || !g_top.DestroyImage || !g_top.BindImageMemory || !g_top.CreateImageView ||
        !g_top.DestroyImageView) {
        g_top.CreateImage = nullptr;
        return nullptr;
    }
    Log("[image] own images are created through the top of the Vulkan chain (layers above see them)");
    return &g_top;
}
void DestroyOwnImage(DeviceData* d, VkImage img, VkImageView view) {
    const TopFns* t = g_cfg.ownImagesViaTop ? Top(d) : nullptr;
    if (view) (t ? t->DestroyImageView : d->DestroyImageView)(d->device, view, nullptr);
    if (img) (t ? t->DestroyImage : d->DestroyImage)(d->device, img, nullptr);
}

bool CreateOwnImage(DeviceData* d, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImage* img,
                    VkImageView* view) {
    const TopFns* t = g_cfg.ownImagesViaTop ? Top(d) : nullptr;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if ((t ? t->CreateImage : d->CreateImage)(d->device, &ci, nullptr, img) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    d->GetImageMemoryRequirements(d->device, *img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) return false;
    VkDeviceMemory mem;
    if (d->AllocateMemory(d->device, &ai, nullptr, &mem) != VK_SUCCESS) return false;
    g_dlss.memories.push_back(mem);
    if ((t ? t->BindImageMemory : d->BindImageMemory)(d->device, *img, mem, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = *img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return (t ? t->CreateImageView : d->CreateImageView)(d->device, &vi, nullptr, view) == VK_SUCCESS;
}

VkImageView DepthView(DeviceData* d, VkImage depth) {
    auto it = g_dlss.depthViews.find(depth);
    if (it != g_dlss.depthViews.end()) return it->second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = depth;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = g_images[depth].fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (d->CreateImageView(d->device, &vi, nullptr, &v) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_dlss.depthViews[depth] = v;
    return v;
}

void Barrier(DeviceData* d, VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from,
             VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                          0, nullptr, 1, &b);
}

// ---------------------------------------------------------------------------------------------
// Motion-vector compute pass
// ---------------------------------------------------------------------------------------------
const uint32_t kMvSpirv[] = {
#include "camera_mv.spv.inc"
};
// Per-frame camera data is written by the CPU at submit while the GPU may still be on earlier
// frames, so the ring must be longer than the frames that can be queued. 16 is far more than any
// swapchain allows (the old 4 relied on a GPU wait every frame that no longer exists).
constexpr uint32_t kMvSlots = 16;
constexpr uint32_t kMvStride = 256;   // max minUniformBufferOffsetAlignment allowed by the spec
struct MvUbo {
    float curInvViewProj[16];  // jittered (matches the depth buffer); with sizeAndScale[3] = 1 it is the
                               // whole reprojection (current clip -> previous clip, see UploadMvMatrices)
    float prevViewProj[16];    // unjittered
    float sizeAndScale[4];     // xy = render size, z = 1 for motion, w = 1 if curInvViewProj is the reprojection
    float jitterPx[4];         // this frame's jitter in render pixels (xy); z = 1: write the un-jittered depth
    // object motion pass (object_mv.vert/.frag)
    float curViewProj[16];     // unjittered (jitter comes from the viewport)
    float params[4];           // near, far, 1 = flip y in the shader
};
static_assert(sizeof(MvUbo) <= 256, "MvUbo must fit a ring slot");

// Motion-vector recording (part of the Ctrl+Shift+T test): copies MV, depth and colour of a few
// frames to host memory and writes them to disk with the matrices used, for offline checking.
struct CaptureFrame {
    uint64_t frame = 0;
    std::string phase;
    MvUbo ubo{};
    float curPV[16] = {};  // unjittered projView of this frame
    float jx = 0, jy = 0;
};
struct Capture {
    int requested = 0;  // frames still to capture
    std::string phase;
    int counter = 0;
    VkBuffer mv = VK_NULL_HANDLE, depth = VK_NULL_HANDLE, color = VK_NULL_HANDLE;
    char *mvPtr = nullptr, *depthPtr = nullptr, *colorPtr = nullptr;
    VkBuffer mvFinal = VK_NULL_HANDLE, out = VK_NULL_HANDLE;  // motion incl. objects; DLSS output
    char *mvFinalPtr = nullptr, *outPtr = nullptr;
    uint32_t outW = 0, outH = 0;
    bool outPending = false;  // this frame's DLSS output still to copy (after Evaluate)
    uint32_t w = 0, h = 0;
    bool failed = false;
    bool depthR32 = false;  // the depth file holds R32F floats (the depth copy), else D24 in the low 24 bits
    std::vector<CaptureFrame> pending;  // filled at submit, written after the GPU finishes
} g_cap;

// TF3_DLSS_CAPTURE=90,190 (test harness): record two frames in a row after each of these frames,
// as the Ctrl+Shift+T test does.
bool CaptureRequestedAt(uint64_t frame) {
    static std::vector<uint64_t> frames = [] {
        std::vector<uint64_t> v;
        const char* e = std::getenv("TF3_DLSS_CAPTURE");
        for (const char* p = e; p && *p;) {
            char* end = nullptr;
            unsigned long long f = std::strtoull(p, &end, 10);
            if (end == p) break;
            v.push_back(f);
            p = *end ? end + 1 : end;
        }
        return v;
    }();
    return std::find(frames.begin(), frames.end(), frame) != frames.end();
}
bool RecordingPossible() {
    static const bool env = [] {
        const char* e = std::getenv("TF3_DLSS_CAPTURE");
        return e && *e;
    }();
    return env || g_cfg.debugKeys;
}

// Frame trace (Ctrl+Shift+T): one log line per frame for kTraceFrames frames.
constexpr uint64_t kTraceFrames = 240;
uint64_t g_traceUntil = 0;

double NowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Frame pacing (pace_seconds > 0): the time between the game's own frames (one per rendered frame) and between
// all presents this layer sees, which with frame generation includes the generated ones Streamline presents. A
// display shows a smooth picture only if both are even; frame generation bunching its presents, or hitches in the
// game's frames, read as choppy however high the frame counter is.
struct Pace {
    std::mutex m;
    double start = -1, lastReal = -1, lastAny = -1;
    std::vector<float> real, any;
} g_pace;
std::string PaceSummary(std::vector<float>& v, const char* what) {
    if (v.empty()) return std::string(what) + ": none";
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[(size_t)(f * (double)(v.size() - 1))]; };
    double sum = 0;
    for (float x : v) sum += x;
    size_t over50 = 0, over100 = 0;
    for (float x : v) over50 += x > 50.f, over100 += x > 100.f;
    char b[320];
    std::snprintf(b, sizeof b,
                  "%s: %zu, avg %.2f ms, p10 %.2f, p50 %.2f, p90 %.2f, p99 %.2f, max %.1f ms; over 50 ms: %zu, over "
                  "100 ms: %zu",
                  what, v.size(), sum / (double)v.size(), q(0.10), q(0.50), q(0.90), q(0.99), v.back(), over50,
                  over100);
    return b;
}
void PaceNote(bool real) {
    if (g_cfg.paceSeconds <= 0.f) return;
    double now = NowMs();
    std::lock_guard<std::mutex> lk(g_pace.m);
    if (g_pace.start < 0) g_pace.start = now;
    double& last = real ? g_pace.lastReal : g_pace.lastAny;
    if (last >= 0) (real ? g_pace.real : g_pace.any).push_back((float)(now - last));
    last = now;
    if (!real || now - g_pace.start < g_cfg.paceSeconds * 1000.0) return;
    Log("[pace] %.1f s: %s", (now - g_pace.start) / 1000.0, PaceSummary(g_pace.real, "rendered frames").c_str());
    Log("[pace]   %s", PaceSummary(g_pace.any, "presents (with generated frames)").c_str());
    g_pace.real.clear();
    g_pace.any.clear();
    g_pace.start = now;
}

// Frames per second for the info box: frames presented in the last half second or so.
float g_fps = 0.f;
void CountFrameForFps() {
    static double start = 0.0;
    static uint32_t frames = 0;
    double now = NowMs();
    if (start == 0.0) start = now;
    ++frames;
    if (now - start >= 500.0) {
        g_fps = (float)(frames * 1000.0 / (now - start));
        start = now;
        frames = 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Automated camera test (Ctrl+Shift+T): drives the camera with synthetic input while the frame
// trace runs, so motion can be checked without anyone holding keys. TF3 controls:
// WASD pan, mouse wheel zoom, middle button + mouse up/down tilt.
// ---------------------------------------------------------------------------------------------
#ifdef _WIN32
enum class Act { None, Key, Wheel, Tilt, Wobble };
struct TestPhase {
    const char* name;
    Act act;
    WORD vk;      // for Key
    int amount;   // wheel notches per step / mouse pixels per frame
    double ms;
};
const TestPhase kTest[] = {
    {"still", Act::None, 0, 0, 1000},
    {"pan right (hold D)", Act::Key, 'D', 0, 1500},
    {"pause", Act::None, 0, 0, 600},
    {"pan left (hold A)", Act::Key, 'A', 0, 1500},
    {"pause", Act::None, 0, 0, 600},
    {"pan forward (hold W)", Act::Key, 'W', 0, 1500},
    {"pause", Act::None, 0, 0, 600},
    {"pan back (hold S)", Act::Key, 'S', 0, 1500},
    {"pause", Act::None, 0, 0, 600},
    {"zoom in (wheel)", Act::Wheel, 0, 1, 1200},
    {"pause", Act::None, 0, 0, 600},
    {"zoom out (wheel)", Act::Wheel, 0, -1, 1200},
    {"pause", Act::None, 0, 0, 600},
    {"tilt (middle drag up)", Act::Tilt, 0, -4, 1200},
    {"pause", Act::None, 0, 0, 600},
    {"tilt (middle drag down)", Act::Tilt, 0, 4, 1200},
    {"still", Act::None, 0, 0, 800},
};
// Ctrl+Shift+Y: small tilts back and forth (orbit wobble), recording 8 frames in a row mid-way.
const TestPhase kWobbleTest[] = {
    {"still", Act::None, 0, 0, 800},
    {"tilt wobble (quick middle drags up/down)", Act::Wobble, 0, 6, 3000},
    {"still", Act::None, 0, 0, 600},
};
constexpr int kWobbleFrames = 8;

struct AutoTest {
    const TestPhase* phases = nullptr;  // kTest or kWobbleTest
    int count = 0;
    int captureFrames = 2;  // consecutive frames recorded per phase
    bool armed = false;    // waiting for Ctrl/Shift to be released
    bool running = false;
    int phase = -1;
    double phaseStart = 0, lastWheel = 0;
    bool captured = false;  // this phase's recording was requested
} g_test;

void SendKey(WORD vk, bool down) {
    INPUT in{};
    in.type = INPUT_KEYBOARD;
    in.ki.wScan = (WORD)MapVirtualKeyW(vk, MAPVK_VK_TO_VSC);
    in.ki.dwFlags = KEYEVENTF_SCANCODE | (down ? 0 : KEYEVENTF_KEYUP);
    SendInput(1, &in, sizeof in);
}
void SendMouse(DWORD flags, LONG dx = 0, LONG dy = 0, DWORD data = 0) {
    INPUT in{};
    in.type = INPUT_MOUSE;
    in.mi.dwFlags = flags;
    in.mi.dx = dx;
    in.mi.dy = dy;
    in.mi.mouseData = data;
    SendInput(1, &in, sizeof in);
}
void EndPhase(const TestPhase& p) {
    if (p.act == Act::Key) SendKey(p.vk, false);
    if (p.act == Act::Tilt || p.act == Act::Wobble) SendMouse(MOUSEEVENTF_MIDDLEUP);
}
void StartPhase(const TestPhase& p) {
    if (p.act == Act::Key) SendKey(p.vk, true);
    if (p.act == Act::Tilt || p.act == Act::Wobble) SendMouse(MOUSEEVENTF_MIDDLEDOWN);
}
void StopTest(const char* why) {
    if (g_test.running && g_test.phase >= 0 && g_test.phase < g_test.count) EndPhase(g_test.phases[g_test.phase]);
    g_test = AutoTest{};
    g_traceUntil = 0;
    Log("[test] camera test finished (%s)", why);
}

// Called once per presented frame (caller holds g_t).
void AutoTestStep(bool focused, bool ctrlOrShiftHeld) {
    if (g_test.armed && !g_test.running) {
        if (ctrlOrShiftHeld) return;  // wait until the hotkey is released, or keys would combine
        g_test.running = true;
        g_test.phase = -1;
        g_test.phaseStart = 0;
        g_traceUntil = UINT64_MAX;
        Log("[test] camera test started (frame %llu)", (unsigned long long)g_frame);
    }
    if (!g_test.running) return;
    if (!focused) {
        StopTest("game window lost focus");
        return;
    }
    double now = NowMs();
    if (g_test.phase < 0 || now - g_test.phaseStart >= g_test.phases[g_test.phase].ms) {
        if (g_test.phase >= 0) EndPhase(g_test.phases[g_test.phase]);
        if (++g_test.phase >= g_test.count) {
            StopTest("completed");
            return;
        }
        g_test.phaseStart = now;
        g_test.lastWheel = 0;
        g_test.captured = false;
        StartPhase(g_test.phases[g_test.phase]);
        Log("[test] phase %d: %s (frame %llu)", g_test.phase, g_test.phases[g_test.phase].name,
            (unsigned long long)g_frame);
    }
    const TestPhase& p = g_test.phases[g_test.phase];
    if (!g_test.captured && std::strcmp(p.name, "pause") != 0 && now - g_test.phaseStart >= 0.4 * p.ms) {
        g_cap.requested = g_test.captureFrames;  // consecutive frames, mid-phase
        g_cap.phase = p.name;
        g_test.captured = true;
    }
    if (p.act == Act::Wheel && now - g_test.lastWheel >= 100) {  // one notch every 100 ms
        SendMouse(MOUSEEVENTF_WHEEL, 0, 0, (DWORD)(p.amount * WHEEL_DELTA));
        g_test.lastWheel = now;
    }
    if (p.act == Act::Tilt) SendMouse(MOUSEEVENTF_MOVE, 0, p.amount);
    if (p.act == Act::Wobble) {  // 6 px per frame (was 2), reversing every 200 ms (was 150): quicker, wider
        int dir = ((int)((now - g_test.phaseStart) / 200.0) % 2) ? 1 : -1;
        SendMouse(MOUSEEVENTF_MOVE, 0, dir * p.amount);
    }
}
#endif

// Expected motion (pixels) of the point at NDC (x, y, z) between prevPV and the current frame.
void MotionAt(const float* curInv, const float* prevPV, float x, float y, float z, float w, float h, float out[2]) {
    float ndc[4] = {x, y, z, 1.f}, world[4] = {}, prev[4] = {};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) world[r] += curInv[k * 4 + r] * ndc[k];
    for (int r = 0; r < 4; ++r) world[r] /= world[3];
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) prev[r] += prevPV[k * 4 + r] * world[k];
    out[0] = (prev[0] / prev[3] - x) * 0.5f * w;
    out[1] = -(prev[1] / prev[3] - y) * 0.5f * h;  // pixel rows run top-down
}

bool CreateBuffer(DeviceData* d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                  VkBuffer* buf, char** mapped) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    if (d->CreateBuffer(d->device, &bi, nullptr, buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    d->GetBufferMemoryRequirements(d->device, *buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(d, req.memoryTypeBits, props);
    if (ai.memoryTypeIndex == UINT32_MAX) return false;
    VkDeviceMemory mem;
    if (d->AllocateMemory(d->device, &ai, nullptr, &mem) != VK_SUCCESS) return false;
    g_dlss.memories.push_back(mem);
    if (d->BindBufferMemory(d->device, *buf, mem, 0) != VK_SUCCESS) return false;
    if (mapped) {
        void* p = nullptr;
        if (d->MapMemory(d->device, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
        *mapped = static_cast<char*>(p);
    }
    return true;
}

// A descriptor set per image view from a small cache. Returns the cached set, or a new one with
// `isNew` set so the caller fills it. When the pool is full (only if the game cycles through more
// views than the pool holds) every cache starts over with fresh pools (InvalidateViewCaches), or,
// while none of the sets was used yet, the oldest is reused.
void InvalidateViewCaches(DeviceData* d);
VkDescriptorSet CachedSetRaw(DeviceData* d, std::vector<std::pair<VkImageView, VkDescriptorSet>>& cache,
                             VkImageView view, VkDescriptorPool& pool, VkDescriptorSetLayout layout, bool used,
                             bool& isNew) {
    isNew = false;
    for (auto& e : cache)
        if (e.first == view) return e.second;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    if (d->AllocateDescriptorSets(d->device, &ai, &set) != VK_SUCCESS) {
        if (cache.empty()) return VK_NULL_HANDLE;
        Log("[dlss] more than %zu views in rotation; %s", cache.size(),
            used ? "starting over with fresh descriptor pools" : "reusing a descriptor set");
        if (used) {
            InvalidateViewCaches(d);  // clears `cache` and replaces `pool`
            ai.descriptorPool = pool;
            if (d->AllocateDescriptorSets(d->device, &ai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
        } else {
            set = cache.front().second;
            cache.erase(cache.begin());
        }
    }
    cache.push_back({view, set});
    isNew = true;
    return set;
}

void WriteMvSet(DeviceData* d, VkDescriptorSet set, VkImageView depthView) {
    VkDescriptorImageInfo ii{g_dlss.pointSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo sb{g_dlss.mvBuffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo ub{g_dlss.uboBuffer, 0, sizeof(MvUbo)};
    VkDescriptorImageInfo di{VK_NULL_HANDLE, g_dlss.depth32View, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ci{VK_NULL_HANDLE, g_dlss.contourView, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[5] = {};
    w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            &ii, nullptr, nullptr};
    w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr,
            &sb, nullptr};
    w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            nullptr, &ub, nullptr};
    w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &di,
            nullptr, nullptr};
    w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ci,
            nullptr, nullptr};
    d->UpdateDescriptorSets(d->device, 5, w, 0, nullptr);
}

VkDescriptorSet CachedSet(DeviceData* d, std::vector<std::pair<VkImageView, VkDescriptorSet>>& cache,
                          VkImageView view, VkDescriptorPool& pool, VkDescriptorSetLayout layout, bool used,
                          VkDescriptorSet /*current*/) {
    bool isNew = false;
    VkDescriptorSet set = CachedSetRaw(d, cache, view, pool, layout, used, isNew);
    if (set && isNew) WriteMvSet(d, set, view);
    return set;
}

// Drop every descriptor set that points at a game image view (depth for the motion passes, the
// DLSS input colour for the debug view). Called when the game destroys render targets (resolution
// change): the sets get rebuilt from the new images on the next frame. Caller holds g_t.
void InvalidateViewCaches(DeviceData* d) {
    // Frames in flight may still use the sets: swap in fresh pools, destroy the old ones later.
    RenewPool(d, g_dlss.mvPool);
    RenewPool(d, g_dlss.objPool);
    RenewPool(d, g_dlss.dbgPool);
    g_dlss.mvSets.clear();
    g_dlss.objSets.clear();
    g_dlss.dbgSets.clear();
    g_dlss.mvSet = g_dlss.objSet = g_dlss.dbgSet = VK_NULL_HANDLE;
    g_dlss.mvDepthView = g_dlss.objDepthView = VK_NULL_HANDLE;
    g_dlss.mvSetUsed = g_dlss.objSetUsed = g_dlss.dbgSetUsed = false;
    g_dlss.dbgBoundMv = VK_NULL_HANDLE;  // forces the debug view to rebuild its sets too
    RenewPool(d, g_dlss.tstPool);
    g_dlss.tstSets.clear();
    RenewPool(d, g_dlss.contourSrcPool);
    g_dlss.contourSrcSets.clear();
    RenewPool(d, g_dlss.snapPool);
    g_dlss.snapSets.clear();
    g_dlss.snapSetUsed = false;
    g_dlss.tstSetUsed = false;
}

// Pipeline objects (once) and the per-size buffer. Caller holds g_t.
bool CreateMvResources(DeviceData* d, uint32_t w, uint32_t h) {
    if (!g_dlss.mvPipeline) {
        VkDescriptorSetLayoutBinding b[5] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};  // depth copy
        b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};  // un-jittered
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 5;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.mvSetLayout) != VK_SUCCESS) return false;
        VkDescriptorSetLayoutBinding cb0 = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                                            nullptr};
        li.bindingCount = 1;
        li.pBindings = &cb0;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.contourSrcLayout) != VK_SUCCESS) return false;
        VkDescriptorPoolSize cs = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16};
        VkDescriptorPoolCreateInfo cpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        cpi.maxSets = 16;
        cpi.poolSizeCount = 1;
        cpi.pPoolSizes = &cs;
        if (CreatePool(d, &cpi, &g_dlss.contourSrcPool) != VK_SUCCESS) return false;
        VkDescriptorSetLayout setLayouts[2] = {g_dlss.mvSetLayout, g_dlss.contourSrcLayout};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 2;
        pli.pSetLayouts = setLayouts;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.mvPipeLayout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof kMvSpirv;
        si.pCode = kMvSpirv;
        VkShaderModule mod;
        if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_dlss.mvPipeLayout;
        VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_dlss.mvPipeline);
        d->DestroyShaderModule(d->device, mod, nullptr);
        if (r != VK_SUCCESS) return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 8;
        pi.poolSizeCount = 4;
        pi.pPoolSizes = sizes;
        if (CreatePool(d, &pi, &g_dlss.mvPool) != VK_SUCCESS) return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_NEAREST;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d->CreateSampler(d->device, &smp, nullptr, &g_dlss.pointSampler) != VK_SUCCESS) return false;
        if (!CreateBuffer(d, kMvSlots * kMvStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &g_dlss.uboBuffer, &g_dlss.uboPtr))
            return false;
        std::memset(g_dlss.uboPtr, 0, kMvSlots * kMvStride);
    }
    if (!CreateBuffer(d, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &g_dlss.mvBuffer, nullptr))
        return false;
    // new size: the sets (and the depth views in them) belong to the old render targets
    InvalidateViewCaches(d);
    g_dlss.mvReady = true;
    Log("[mv] motion-vector pass ready (%ux%u)", w, h);
    return true;
}

// Pick (or make) the compute pass's descriptor set for this depth view.
bool UpdateMvDepth(DeviceData* d, VkImageView depthView) {
    if (g_dlss.mvDepthView == depthView && g_dlss.mvSet) return true;
    VkDescriptorSet set = CachedSet(d, g_dlss.mvSets, depthView, g_dlss.mvPool, g_dlss.mvSetLayout,
                                    g_dlss.mvSetUsed, g_dlss.mvSet);
    if (!set) return false;
    g_dlss.mvSet = set;
    g_dlss.mvDepthView = depthView;
    return true;
}

// The motion pass's set 1 for this view (see contourSrcLayout). Sets live until the next
// InvalidateViewCaches (the game's render targets go away); the views in rotation are few.
VkDescriptorSet ContourSrcSet(DeviceData* d, VkImageView view) {
    for (const auto& [v, set] : g_dlss.contourSrcSets)
        if (v == view) return set;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = g_dlss.contourSrcPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_dlss.contourSrcLayout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (d->AllocateDescriptorSets(d->device, &ai, &set) != VK_SUCCESS) {
        static int warned = 0;
        if (warned++ < 4) Log("[contour] more than 16 depth views to un-jitter; using the oldest set");
        if (g_dlss.contourSrcSets.empty()) return VK_NULL_HANDLE;
        return g_dlss.contourSrcSets.front().second;  // stale but valid: only the contour lines can be off
    }
    VkDescriptorImageInfo ii{g_dlss.pointSampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    d->UpdateDescriptorSets(d->device, 1, &w, 0, nullptr);
    g_dlss.contourSrcSets.push_back({view, set});
    return set;
}

const uint32_t kDbgSpirv[] = {
#include "mv_debug.spv.inc"
};
struct DbgPush {  // must match the push-constant block in mv_debug.comp (48 bytes)
    int32_t inSize[2];
    int32_t outSize[2];
    float scale;
    int32_t mode;
    int32_t phases;
    int32_t phaseIndex;
    float jitterApplied[2];
    float jitterSent[2];
    float objScale;
};
static_assert(sizeof(DbgPush) == 52, "DbgPush layout");

// Debug-view pipeline (once) and its descriptor set (re-pointed when our images change).
bool EnsureDebugResources(DeviceData* d, VkImageView colorView) {
    if (g_dlss.dbgFailed) return false;
    if (!g_dlss.dbgPipeline) {
        g_dlss.dbgFailed = true;  // cleared on success
        VkDescriptorSetLayoutBinding b[4] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 4;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.dbgSetLayout) != VK_SUCCESS) return false;
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DbgPush)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_dlss.dbgSetLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.dbgPipeLayout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof kDbgSpirv;
        si.pCode = kDbgSpirv;
        VkShaderModule mod;
        if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_dlss.dbgPipeLayout;
        VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_dlss.dbgPipeline);
        d->DestroyShaderModule(d->device, mod, nullptr);
        if (r != VK_SUCCESS) return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
                                        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 8;
        pi.poolSizeCount = 3;
        pi.pPoolSizes = sizes;
        if (CreatePool(d, &pi, &g_dlss.dbgPool) != VK_SUCCESS) return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_NEAREST;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d->CreateSampler(d->device, &smp, nullptr, &g_dlss.dbgSampler) != VK_SUCCESS) return false;
        g_dlss.dbgFailed = false;
        Log("[debug] debug views ready");
    }
    // Our images rarely change (resize): then every cached set is stale; wait once and drop them.
    if (g_dlss.dbgBoundMv != g_dlss.mvView || g_dlss.dbgBoundCamBuf != g_dlss.mvBuffer ||
        g_dlss.dbgBoundView != g_dlss.outView) {
        if (!g_dlss.dbgSets.empty()) {
            if (g_dlss.dbgSetUsed) WaitIdle(d, "debug view: new images");
            for (auto& e : g_dlss.dbgSets) e.first = VK_NULL_HANDLE;  // force a rewrite below
        }
        g_dlss.dbgBoundMv = g_dlss.mvView;
        g_dlss.dbgBoundCamBuf = g_dlss.mvBuffer;
        g_dlss.dbgBoundView = g_dlss.outView;
    }
    // One set per game colour view (the game alternates between two).
    VkDescriptorSet set = VK_NULL_HANDLE;
    for (auto& e : g_dlss.dbgSets)
        if (e.first == colorView) set = e.second;
    if (!set) {
        for (auto& e : g_dlss.dbgSets)  // a stale one from a resize
            if (!e.first) {
                e.first = colorView;
                set = e.second;
                break;
            }
        if (!set) {
            bool isNew = false;
            set = CachedSetRaw(d, g_dlss.dbgSets, colorView, g_dlss.dbgPool, g_dlss.dbgSetLayout, g_dlss.dbgSetUsed,
                               isNew);
            if (!set) return false;
        }
        VkDescriptorImageInfo mi{g_dlss.pointSampler, g_dlss.mvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, g_dlss.outView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo ci{g_dlss.dbgSampler, colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo cbi{g_dlss.mvBuffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[4] = {};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mi, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii,
                nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ci, nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                nullptr, &cbi, nullptr};
        d->UpdateDescriptorSets(d->device, 4, w, 0, nullptr);
    }
    g_dlss.dbgSet = set;
    return true;
}

// Overwrite the DLSS output (in GENERAL layout) with a debug picture (mode 1 motion, 2 jitter).
void RecordDebugView(DeviceData* d, VkCommandBuffer cb, const CmdState& cs) {
    if (!EnsureDebugResources(d, cs.colorView)) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                          nullptr, 0, nullptr);
    DbgPush pc{};
    pc.inSize[0] = (int32_t)g_dlss.inW;
    pc.inSize[1] = (int32_t)g_dlss.inH;
    pc.outSize[0] = (int32_t)g_dlss.outW;
    pc.outSize[1] = (int32_t)g_dlss.outH;
    pc.scale = g_cfg.debugScale;
    pc.mode = g_cfg.debugView;
    pc.phases = cs.jitterSet ? (int32_t)cs.jitterPhases : 0;
    pc.phaseIndex = cs.jitterSet ? (int32_t)cs.jitterIdx : 0;
    pc.jitterApplied[0] = cs.jitterSet ? cs.jx : 0.f;
    pc.jitterApplied[1] = cs.jitterSet ? cs.jy : 0.f;
    pc.jitterSent[0] = cs.jitterSet ? cs.jx * g_cfg.jitterSignX : 0.f;
    pc.jitterSent[1] = cs.jitterSet ? cs.jy * g_cfg.jitterSignY : 0.f;
    pc.objScale = g_cfg.debugObjectScale;
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.dbgPipeline);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.dbgPipeLayout, 0, 1, &g_dlss.dbgSet, 0, nullptr);
    d->CmdPushConstants(cb, g_dlss.dbgPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    d->CmdDispatch(cb, (g_dlss.outW + 7) / 8, (g_dlss.outH + 7) / 8, 1);
    g_dlss.dbgSetUsed = true;
}

// ---------------------------------------------------------------------------------------------
// Jitter
// ---------------------------------------------------------------------------------------------
float Halton(uint32_t i, uint32_t base) {
    float f = 1.f, r = 0.f;
    while (i > 0) {
        f /= (float)base;
        r += f * (float)(i % base);
        i /= base;
    }
    return r;
}

// The jitter for the current frame. The game records a frame into several command buffers that
// all read the same camera buffer, so the offset must be per frame, not per command buffer:
// otherwise buffers without the DLSS pass write the unjittered camera back while others write
// the jittered one, and passes randomly see one or the other (flickering spots).
void FrameJitter(float& jx, float& jy, uint32_t* idxOut = nullptr, uint32_t* phasesOut = nullptr) {
    if (g_dlss.jitterFrame != g_frame) {
        g_dlss.jitterFrame = g_frame;
        float ratio = g_dlss.inW ? (float)g_dlss.outW / (float)g_dlss.inW : 1.f;
        uint32_t phases = g_cfg.jitterPhases > 0 ? (uint32_t)g_cfg.jitterPhases
                                                 : (uint32_t)std::max(8.f, std::ceil(8.f * ratio * ratio));
        // In the jitter debug view, hold each offset for 30 frames so it can be followed by eye.
        if (g_cfg.debugView != 2 || ++g_dlss.jitterHold >= 30) {
            g_dlss.jitterHold = 0;
            ++g_dlss.jitterIndex;
        }
        uint32_t idx = (uint32_t)(g_dlss.jitterIndex % phases) + 1;  // Halton starts at 1
        g_dlss.frameJx = Halton(idx, 2) - 0.5f;
        g_dlss.frameJy = Halton(idx, 3) - 0.5f;
        g_dlss.frameJitterIdx = idx;
        g_dlss.frameJitterPhases = phases;
        uint32_t bx, by;
        std::memcpy(&bx, &g_dlss.frameJx, 4);
        std::memcpy(&by, &g_dlss.frameJy, 4);
        g_hot.jitterXY.store(bx | (uint64_t)by << 32, std::memory_order_relaxed);
        g_hot.jitterFrame.store(g_frame, std::memory_order_release);
    }
    jx = g_dlss.frameJx;
    jy = g_dlss.frameJy;
    if (idxOut) *idxOut = g_dlss.frameJitterIdx;
    if (phasesOut) *phasesOut = g_dlss.frameJitterPhases;
}

// FrameJitter for the draw hooks: no lock once this frame's jitter has been worked out.
void HotFrameJitter(float& jx, float& jy) {
    if (g_hot.jitterFrame.load(std::memory_order_acquire) != g_hot.frame.load(std::memory_order_acquire)) {
        TLock lk(g_t);
        FrameJitter(jx, jy);
        return;
    }
    uint64_t xy = g_hot.jitterXY.load(std::memory_order_relaxed);
    uint32_t bx = (uint32_t)xy, by = (uint32_t)(xy >> 32);
    std::memcpy(&jx, &bx, 4);
    std::memcpy(&jy, &by, 4);
}

// Jitter is on while DLSS is running (it ran this frame or the previous one).
bool JitterActive() {
    return g_cfg.jitter && g_dlss.enabled && g_lastDlssFrame != UINT64_MAX && g_lastDlssFrame + 1 >= g_frame;
}

// Pointer to `len` bytes at `off` in a buffer's host-mapped memory, or nullptr unless all of them are
// inside the current mapping (the game may map only part of an allocation, unmap it or free it).
// Caller holds g_t.
char* RefData(VkBuffer buf, VkDeviceSize off, VkDeviceSize len) {
    auto bi = g_buffers.find(buf);
    if (bi == g_buffers.end()) return nullptr;
    auto mi = g_mapped.find(bi->second.memory);
    if (mi == g_mapped.end()) return nullptr;
    const Mapping& mp = mi->second;
    VkDeviceSize at = bi->second.memOffset + off;
    if (at < mp.offset || at > mp.end || len > mp.end - at) return nullptr;
    return mp.ptr + (at - mp.offset);
}

// Copies n bytes out of the game's mapped memory. That memory is usually write-combined (HOST_VISIBLE
// without HOST_CACHED): the CPU writes it fast but reads it uncached, so plain loads of instance data cost
// a round trip each (12000 vehicles: about 20 ms per frame on an RTX 3080). Streaming loads (SSE4.1)
// read it a cache line at a time instead; on cached memory they're ordinary loads. The 16-byte blocks
// read around src and src + n never cross a page, so they stay inside the mapping.
#if defined(_M_X64) || defined(__x86_64__)
#if defined(__GNUC__)
__attribute__((target("sse4.1")))
#endif
static void CopyFromMapped(void* dst, const char* src, size_t n) {
    if (!n) return;
    const uintptr_t a = (uintptr_t)src & ~(uintptr_t)15, end = ((uintptr_t)src + n + 15) & ~(uintptr_t)15;
    struct alignas(16) Block { char b[16]; };
    thread_local std::vector<Block> tmp;
    tmp.resize((end - a) / 16);
    _mm_mfence();  // the game's earlier writes come first
    for (size_t i = 0; i < tmp.size(); ++i)
        _mm_store_si128(reinterpret_cast<__m128i*>(&tmp[i]), _mm_stream_load_si128(reinterpret_cast<__m128i*>(a + i * 16)));
    std::memcpy(dst, reinterpret_cast<const char*>(tmp.data()) + ((uintptr_t)src - a), n);
}
#else
static void CopyFromMapped(void* dst, const char* src, size_t n) { std::memcpy(dst, src, n); }
#endif

// Jitter an inverse view-projection: Inv' = Inv * T^-1, T = translate(dx*w, dy*w) in NDC (only the
// fourth column changes). Used to reconstruct positions from the jittered depth buffer.
void JitterInverse(float* m, float dx, float dy) {
    for (int r = 0; r < 4; ++r) m[12 + r] -= dx * m[0 + r] + dy * m[4 + r];
}

// Column-major 4x4 helpers in double, for the camera reprojection.
void MulD(const double* a, const double* b, double* o) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            double t = 0;
            for (int k = 0; k < 4; ++k) t += a[k * 4 + r] * b[c * 4 + k];
            o[c * 4 + r] = t;
        }
}

// Gauss-Jordan with partial pivoting. False if m is singular.
bool InvertD(const double* m, double* inv) {
    double a[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            a[r][c] = m[c * 4 + r];
            a[r][4 + c] = r == c ? 1.0 : 0.0;
        }
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        for (int r = c + 1; r < 4; ++r)
            if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
        if (std::fabs(a[piv][c]) < 1e-300) return false;
        if (piv != c)
            for (int k = 0; k < 8; ++k) std::swap(a[c][k], a[piv][k]);
        double d = a[c][c];
        for (int k = 0; k < 8; ++k) a[c][k] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == c || a[r][c] == 0.0) continue;
            double f = a[r][c];
            for (int k = 0; k < 8; ++k) a[r][k] -= f * a[c][k];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) inv[c * 4 + r] = a[r][4 + c];
    return true;
}

// Camera reprojection from this frame's jittered clip space to last frame's clip space:
// prevPV * (curPV)^-1 * T^-1 (T = the jitter translation, as in JitterInverse), in double.
// The game's own projViewInverse is float: far from the map origin its rounding alone tells
// DLSS that a still image moves by ~0.1 render pixels (0.12 px at 8 km). Inverting projView
// here in double and folding both matrices into one keeps the large world translation out of
// the float maths on the GPU, leaving ~0.0001 px (simulated; research/mv-precision).
bool ReprojectionD(const float* curPV, const float* prevPV, float dx, float dy, float* out) {
    double cur[16], prev[16], inv[16], r[16];
    for (int i = 0; i < 16; ++i) {
        cur[i] = curPV[i];
        prev[i] = prevPV[i];
    }
    if (!InvertD(cur, inv)) return false;
    for (int k = 0; k < 4; ++k) inv[12 + k] -= double(dx) * inv[0 + k] + double(dy) * inv[4 + k];
    MulD(prev, inv, r);
    for (int i = 0; i < 16; ++i) out[i] = (float)r[i];
    return true;
}

// Pointer to this command buffer's camera UBO contents in mapped memory, or nullptr.
const char* ViewData(const CmdState& cs) {
    if (!cs.hasView) return nullptr;
    return RefData(cs.viewBuf, cs.viewOff, kViewSize);
}

void ContourDebugNoteJitter(uint64_t frame, float jx, float jy);
void ContourDebugCopies(DeviceData* d, VkCommandBuffer cb, CmdState& cs, uint32_t w, uint32_t h);
VkImageView ContourSourceView(const CmdState& cs, uint32_t w, uint32_t h);

// Called at submit, after the game has written this frame's camera data. Caller holds g_t.
void UploadMvMatrices(const CmdState& cs) {
    MvUbo u{};
    u.sizeAndScale[0] = (float)g_dlss.inW;
    u.sizeAndScale[1] = (float)g_dlss.inH;
    const char* v = ViewData(cs);
    if (!v) {
        if (g_dlss.mvNoViewWarned++ < 3) Log("[mv] camera data not available this frame; motion vectors set to zero");
        u.sizeAndScale[2] = 0.f;
    } else {
        int32_t vw = 0, vh = 0;
        std::memcpy(&vw, v + ViewOff::width, 4);
        std::memcpy(&vh, v + ViewOff::height, 4);
        if ((uint32_t)vw != g_dlss.inW || (uint32_t)vh != g_dlss.inH) {
            if (g_dlss.mvBadViewWarned++ < 10)
                Log("[mv] frame %llu: camera buffer is %dx%d, not the %ux%u scene camera; zero motion this frame",
                    (unsigned long long)g_frame, vw, vh, g_dlss.inW, g_dlss.inH);
            u.sizeAndScale[2] = 0.f;
            std::memcpy(g_dlss.uboPtr + cs.mvSlot * kMvStride, &u, sizeof u);
            return;
        }
        if (g_fgCam.frame != g_frame) {  // frame generation's camera constants (fg_bridge.h)
            if (g_fgCam.frame != UINT64_MAX) {
                std::memcpy(g_fgCam.prev, g_fgCam.cur, sizeof g_fgCam.cur);
                g_fgCam.prevFrame = g_fgCam.frame;
            }
            std::memcpy(g_fgCam.cur, v, kViewSize);
            g_fgCam.frame = g_frame;
        }
        float pv[16], cam[3];  // the camera data is never jittered (jitter goes through the viewport)
        std::memcpy(pv, v + ViewOff::projView, 64);
        std::memcpy(u.curInvViewProj, v + ViewOff::projViewInverse, 64);
        std::memcpy(cam, v + ViewOff::camPos, 12);
        float jx = cs.jitterSet ? cs.jx : 0.f, jy = cs.jitterSet ? cs.jy : 0.f;
        if (jx != 0.f || jy != 0.f)  // depth was rendered jittered: reconstruct with the jittered inverse
            JitterInverse(u.curInvViewProj, 2.f * jx / (float)vw, -2.f * jy / (float)vh);
        u.jitterPx[0] = jx;
        u.jitterPx[1] = jy;
        u.jitterPx[2] = g_cfg.contourFix ? 1.f : 0.f;  // contour_fix=0 skips that work (comparable with perf=1)
        ContourDebugNoteJitter(g_frame, jx, jy);
        bool jump = false;
        if (g_dlss.havePrev) {
            float dx = cam[0] - g_dlss.prevCam[0], dy = cam[1] - g_dlss.prevCam[1], dz = cam[2] - g_dlss.prevCam[2];
            jump = std::sqrt(dx * dx + dy * dy + dz * dz) > g_cfg.resetDistance;
        }
        if (jump) {
            g_dlss.resetNext = true;
            Log("[mv] camera jumped (frame %llu); resetting DLSS history", (unsigned long long)g_frame);
        }
        if (LogFrame(g_frame)) {
            float dx = cam[0] - g_dlss.prevCam[0], dy = cam[1] - g_dlss.prevCam[1], dz = cam[2] - g_dlss.prevCam[2];
            Log("[mv] frame %llu: slot %u, camera moved %.2f since last upload, buffer %s+%llu",
                (unsigned long long)g_frame, cs.mvSlot, std::sqrt(dx * dx + dy * dy + dz * dz), H(cs.viewBuf).c_str(),
                (unsigned long long)cs.viewOff);
        }
        std::memcpy(u.prevViewProj, (g_dlss.havePrev && !jump) ? g_dlss.prevPV : pv, 64);
        // mv_double=1: replace the float inverse with the whole reprojection, built in double. The object
        // pass keeps using prevViewProj; only the camera pass (camera_mv.comp) reads curInvViewProj.
        static const float kIdentity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        const float* tracePrev = u.prevViewProj;
        if (g_cfg.mvDouble &&
            ReprojectionD(pv, u.prevViewProj, 2.f * jx / (float)vw, -2.f * jy / (float)vh, u.curInvViewProj)) {
            u.sizeAndScale[3] = 1.f;
            tracePrev = kIdentity;
        }
        if (g_frame < g_traceUntil) {
            static double lastMs = 0;
            double now = NowMs();
            float dx = cam[0] - g_dlss.prevCam[0], dy = cam[1] - g_dlss.prevCam[1], dz = cam[2] - g_dlss.prevCam[2];
            float mNear[2], mFar[2], mLeft[2];
            float W = (float)g_dlss.inW, Hh = (float)g_dlss.inH;
            MotionAt(u.curInvViewProj, tracePrev, 0.f, 0.f, 0.90f, W, Hh, mNear);  // screen centre, nearer
            MotionAt(u.curInvViewProj, tracePrev, 0.f, 0.f, 0.999f, W, Hh, mFar);  // screen centre, far
            MotionAt(u.curInvViewProj, tracePrev, -0.8f, 0.f, 0.99f, W, Hh, mLeft); // left edge
            Log("[trace] frame %llu dt=%.2fms slot=%u cam=(%.2f,%.2f,%.2f) d=%.3f mv_centre_near=(%.2f,%.2f) "
                "mv_centre_far=(%.2f,%.2f) mv_left=(%.2f,%.2f) mv=%s",
                (unsigned long long)g_frame, now - lastMs, cs.mvSlot, cam[0], cam[1], cam[2],
                std::sqrt(dx * dx + dy * dy + dz * dz), mNear[0], mNear[1], mFar[0], mFar[1], mLeft[0], mLeft[1],
                g_cfg.motionVectors ? "on" : "off");
            lastMs = now;
        }
        u.sizeAndScale[2] = g_cfg.motionVectors ? 1.f : 0.f;
        std::memcpy(u.curViewProj, pv, 64);
        std::memcpy(&u.params[0], v + ViewOff::near_, 4);
        std::memcpy(&u.params[1], v + ViewOff::far_, 4);
        {   // camera values for FSR (used from the next frame on: FSR is recorded before submit)
            float p11 = 0.f;
            std::memcpy(&p11, v + ViewOff::proj + 5 * 4, 4);
            if (u.params[0] > 0.f && u.params[1] > u.params[0]) {
                g_dlss.camNear = u.params[0];
                g_dlss.camFar = u.params[1];
            }
            if (std::fabs(p11) > 1e-6f) g_dlss.camFovY = 2.f * std::atan(1.f / std::fabs(p11));
        }
        u.params[2] = g_dlss.sceneVpValid && g_dlss.sceneVp.height > 0.f ? 1.f : 0.f;
        u.params[3] = g_cfg.objectDepthTest ? 0.f : 1.f;
        if (cs.capture) {
            CaptureFrame f;
            f.frame = g_frame;
            f.phase = cs.capPhase;
            f.ubo = u;
            std::memcpy(f.curPV, pv, 64);
            g_cap.pending.push_back(f);
        }
        std::memcpy(g_dlss.prevPV, pv, 64);
        std::memcpy(g_dlss.prevCam, cam, 12);
        g_dlss.havePrev = true;
    }
    std::memcpy(g_dlss.uboPtr + cs.mvSlot * kMvStride, &u, sizeof u);
}

// ---------------------------------------------------------------------------------------------
// Recording helpers
// ---------------------------------------------------------------------------------------------
std::filesystem::path CaptureDir() {
    // next to the log (logs\ in a development run, the mod folder or %TEMP% otherwise)
    std::filesystem::path base = g_logPath.empty() ? std::filesystem::path(RootDir())
                                                   : std::filesystem::path(g_logPath).parent_path();
    return base / "mvcap";
}

bool EnsureCaptureBuffers(DeviceData* d, uint32_t w, uint32_t h) {
    if (g_cap.failed) return false;
    if (g_cap.mv && g_cap.w == w && g_cap.h == h && g_cap.outW == g_dlss.outW && g_cap.outH == g_dlss.outH) return true;
    VkDeviceSize size = (VkDeviceSize)w * h * 4;
    // Host-cached memory reads back much faster; fall back to plain host-visible.
    for (VkMemoryPropertyFlags props :
         {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
          VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}) {
        VkDeviceSize outSize = (VkDeviceSize)g_dlss.outW * g_dlss.outH * 4;
        if (CreateBuffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, &g_cap.mv, &g_cap.mvPtr) &&
            CreateBuffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, &g_cap.depth, &g_cap.depthPtr) &&
            CreateBuffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, &g_cap.color, &g_cap.colorPtr) &&
            CreateBuffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, &g_cap.mvFinal, &g_cap.mvFinalPtr) &&
            CreateBuffer(d, outSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, &g_cap.out, &g_cap.outPtr)) {
            g_cap.w = w;
            g_cap.h = h;
            g_cap.outW = g_dlss.outW;
            g_cap.outH = g_dlss.outH;
            return true;
        }
    }
    g_cap.failed = true;
    Log("[record] could not create readback buffers; recording disabled");
    return false;
}

// Copy this frame's motion vectors, depth and colour into the readback buffers.
// Called inside RecordUpscale after the MV pass, with depth and colour in SHADER_READ_ONLY.
void RecordCaptureCopies(DeviceData* d, VkCommandBuffer cb, CmdState& cs, VkImageAspectFlags depthAspects, bool snap) {
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkBufferCopy bc{0, 0, (VkDeviceSize)g_cap.w * g_cap.h * 4};
    d->CmdCopyBuffer(cb, g_dlss.mvBuffer, g_cap.mv, 1, &bc);
    VkBufferImageCopy ic{};
    ic.imageExtent = {g_cap.w, g_cap.h, 1};
    if (snap) {  // the copy the layer's passes read (R32F)
        Barrier(d, cb, g_dlss.snapImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, SRC);
        ic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        d->CmdCopyImageToBuffer(cb, g_dlss.snapImage, SRC, g_cap.depth, 1, &ic);
        Barrier(d, cb, g_dlss.snapImage, VK_IMAGE_ASPECT_COLOR_BIT, SRC, RO);
    } else {
        Barrier(d, cb, cs.depthImage, depthAspects, RO, SRC);
        ic.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        d->CmdCopyImageToBuffer(cb, cs.depthImage, SRC, g_cap.depth, 1, &ic);
        Barrier(d, cb, cs.depthImage, depthAspects, SRC, RO);
    }
    g_cap.depthR32 = snap;
    Barrier(d, cb, cs.colorImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, SRC);
    ic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    d->CmdCopyImageToBuffer(cb, cs.colorImage, SRC, g_cap.color, 1, &ic);
    Barrier(d, cb, cs.colorImage, VK_IMAGE_ASPECT_COLOR_BIT, SRC, RO);
    // final motion vectors (camera + object pass), as DLSS gets them
    Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, SRC);
    d->CmdCopyImageToBuffer(cb, g_dlss.mvImage, SRC, g_cap.mvFinal, 1, &ic);
    Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, SRC, RO);
    g_cap.outPending = true;  // the DLSS output is copied right after Evaluate
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                          nullptr);
    cs.capture = true;
    cs.capPhase = g_cap.phase;
}

// Write one recorded frame (half resolution, every other pixel) plus a JSON description.
void WriteCapture(const CaptureFrame& f) {
    std::error_code ec;
    std::filesystem::path dir = CaptureDir();
    std::filesystem::create_directories(dir, ec);
    std::string tag = f.phase;
    for (char& c : tag)
        if (!std::isalnum((unsigned char)c)) c = '_';
    char base[160];
    std::snprintf(base, sizeof base, "cap%03d_f%llu_%s", g_cap.counter++, (unsigned long long)f.frame, tag.c_str());
    uint32_t w2 = g_cap.w / 2, h2 = g_cap.h / 2;
    std::vector<uint32_t> tmp((size_t)w2 * h2);
    auto dump = [&](const char* src, const char* ext, uint32_t sw, uint32_t sh) {  // every other pixel
        uint32_t dw = sw / 2, dh = sh / 2;
        std::vector<uint32_t> t((size_t)dw * dh);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t y = 0; y < dh; ++y)
            for (uint32_t x = 0; x < dw; ++x) t[(size_t)y * dw + x] = s32[(size_t)(y * 2) * sw + x * 2];
        std::ofstream o(dir / (std::string(base) + ext), std::ios::binary);
        o.write(reinterpret_cast<const char*>(t.data()), (std::streamsize)(t.size() * 4));
    };
    dump(g_cap.mvPtr, ".mv.bin", g_cap.w, g_cap.h);              // camera motion: packed half2, render pixels
    dump(g_cap.mvFinalPtr, ".mvfinal.bin", g_cap.w, g_cap.h);    // what DLSS gets (camera + objects)
    dump(g_cap.depthPtr, ".depth.bin", g_cap.w, g_cap.h);        // D24 in the low 24 bits, or R32F (depth_r32f)
    dump(g_cap.colorPtr, ".color.bin", g_cap.w, g_cap.h);        // DLSS input colour, R11G11B10 float
    if (g_cap.outPtr) dump(g_cap.outPtr, ".out.bin", g_cap.outW, g_cap.outH);  // DLSS output, RGBA8
    std::ofstream j(dir / (std::string(base) + ".json"));
    auto arr = [&](const float* v, int n) {
        std::string out = "[";
        char b[32];
        for (int i = 0; i < n; ++i) {
            std::snprintf(b, sizeof b, "%s%.9g", i ? "," : "", v[i]);
            out += b;
        }
        return out + "]";
    };
    j << "{\n  \"frame\": " << f.frame << ",\n  \"phase\": \"" << f.phase << "\",\n  \"render_w\": " << g_cap.w
      << ",\n  \"render_h\": " << g_cap.h << ",\n  \"file_w\": " << w2 << ",\n  \"file_h\": " << h2
      << ",\n  \"file_step\": 2,\n  \"out_file_w\": " << g_cap.outW / 2 << ",\n  \"out_file_h\": " << g_cap.outH / 2
      << ",\n  \"jitter_px\": " << arr(f.ubo.jitterPx, 2)
      << ",\n  \"mv_enabled\": " << f.ubo.sizeAndScale[2]
      << ",\n  \"depth_r32f\": " << (g_cap.depthR32 ? "true" : "false")
      << ",\n  \"cur_inv_view_proj_jittered\": " << arr(f.ubo.curInvViewProj, 16)
      << ",\n  \"cur_inv_is_reprojection\": " << (f.ubo.sizeAndScale[3] == 1.f ? "true" : "false")
      << ",\n  \"prev_view_proj\": " << arr(f.ubo.prevViewProj, 16) << ",\n  \"cur_view_proj\": " << arr(f.curPV, 16)
      << ",\n  \"matrix_layout\": \"column-major (GLSL)\"\n}\n";
    Log("[record] wrote %s (%ux%u)", base, w2, h2);
}

// (Re)create our images for the given render and output sizes. Caller holds g_t.
bool EnsureImages(DeviceData* d, uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH) {
    if (g_dlss.imagesFailed) return false;  // don't retry (and leak) every frame
    if (!g_dlss.outImage || g_dlss.outW != outW || g_dlss.outH != outH) {
        if (g_dlss.outImage) Log("[upscale] output size changed to %ux%u", outW, outH);
        if (!CreateOwnImage(d, outW, outH, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,  // copied out by recordings
                            &g_dlss.outImage, &g_dlss.outView)) {
            Log("[upscale] failed to create the %ux%u output image; upscaling stops", outW, outH);
            g_dlss.outImage = VK_NULL_HANDLE;
            g_dlss.imagesFailed = true;
            return false;
        }
        g_dlss.outLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        g_dlss.blitSets.clear();  // they point at the old view
        g_dlss.outW = outW;
        g_dlss.outH = outH;
        g_dlss.resetNext = true;
    }
    if (!g_dlss.mvImage || g_dlss.inW != inW || g_dlss.inH != inH) {
        if (g_dlss.mvImage) Log("[upscale] render size changed to %ux%u", inW, inH);
        if (!CreateOwnImage(d, inW, inH, VK_FORMAT_R16G16_SFLOAT,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,  // recordings
                            &g_dlss.mvImage, &g_dlss.mvView) ||
            !CreateOwnImage(d, inW, inH, VK_FORMAT_R32_SFLOAT,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            &g_dlss.depth32Image, &g_dlss.depth32View) ||  // TRANSFER_SRC: contour_debug
            !CreateOwnImage(d, inW, inH, VK_FORMAT_R32_SFLOAT,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            &g_dlss.contourImage, &g_dlss.contourView)) {
            Log("[upscale] failed to create the motion-vector / depth images; upscaling stops");
            g_dlss.mvImage = VK_NULL_HANDLE;
            g_dlss.imagesFailed = true;
            return false;
        }
        g_dlss.mvLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        g_contourWritten = false;
        g_dlss.inW = inW;
        g_dlss.inH = inH;
        g_dlss.resetNext = true;
        if (!CreateMvResources(d, inW, inH)) {
            Log("[mv] failed to create the motion-vector pass; the upscaler will run with zero motion");
            g_dlss.mvReady = false;
        }
    }
    return true;
}

// (Re)create the DLSS feature for the current sizes and preset. Caller holds g_t.
bool EnsureDlssFeature(DeviceData* d, VkCommandBuffer cb) {
    if (g_dlss.handle && g_dlss.featInW == g_dlss.inW && g_dlss.featInH == g_dlss.inH &&
        g_dlss.featOutW == g_dlss.outW && g_dlss.featOutH == g_dlss.outH && g_dlss.presetInUse == g_cfg.preset)
        return true;
    if (g_dlss.handle) {
        Log("[dlss] size or preset changed, recreating feature");
        NVSDK_NGX_Handle* old = g_dlss.handle;  // frames in flight may still run it: released later
        Retire([old](DeviceData*) {
            if (!g_ngxGone) NVSDK_NGX_VULKAN_ReleaseFeature(old);
        });
        g_dlss.handle = nullptr;
    }
    {
        const char* presetKeys[] = {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
                                    NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
                                    NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
                                    NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
                                    NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
                                    NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality};
        for (const char* k : presetKeys) NVSDK_NGX_Parameter_SetUI(g_dlss.params, k, (unsigned)g_cfg.preset);
    }
    NVSDK_NGX_DLSS_Create_Params cp{};
    cp.Feature.InWidth = g_dlss.inW;
    cp.Feature.InHeight = g_dlss.inH;
    cp.Feature.InTargetWidth = g_dlss.outW;
    cp.Feature.InTargetHeight = g_dlss.outH;
    cp.Feature.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_MaxQuality;
    cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;  // LDR input, MVs at render res
    NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSS_EXT1(d->device, cb, 1, 1, &g_dlss.handle, g_dlss.params, &cp);
    if (NVSDK_NGX_FAILED(r)) {
        Log("[dlss] CreateFeature failed: 0x%08x", (unsigned)r);
        char b[96];
        std::snprintf(b, sizeof b, "DLSS could not be started (NGX error 0x%08x)", (unsigned)r);
        g_dlss.why = b;
        g_dlss.failed = true;
        g_dlss.handle = nullptr;
        return false;
    }
    g_dlss.featInW = g_dlss.inW;
    g_dlss.featInH = g_dlss.inH;
    g_dlss.featOutW = g_dlss.outW;
    g_dlss.featOutH = g_dlss.outH;
    g_dlss.resetNext = true;
    g_dlss.presetInUse = g_cfg.preset;
    Log("[dlss] feature created: %ux%u -> %ux%u, preset %d", g_dlss.inW, g_dlss.inH, g_dlss.outW, g_dlss.outH,
        g_cfg.preset);
    return true;
}

// Re-bind the game's graphics pipeline and descriptor sets after NGX touched the command buffer.
// ---------------------------------------------------------------------------------------------
// Sharpening after DLSS (optional)
// ---------------------------------------------------------------------------------------------
const uint32_t kShpSpirv[] = {
#include "sharpen.spv.inc"
};
struct ShpPush {
    int32_t size[2];
    float sharpness;
};

bool EnsureSharpen(DeviceData* d) {
    if (g_dlss.shpFailed) return false;
    if (!g_dlss.shpPipeline) {
        g_dlss.shpFailed = true;  // cleared on success
        VkDescriptorSetLayoutBinding b[2] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.shpSetLayout) != VK_SUCCESS) return false;
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ShpPush)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_dlss.shpSetLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.shpPipeLayout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof kShpSpirv;
        si.pCode = kShpSpirv;
        VkShaderModule mod;
        if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_dlss.shpPipeLayout;
        VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_dlss.shpPipeline);
        d->DestroyShaderModule(d->device, mod, nullptr);
        if (r != VK_SUCCESS) return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = sizes;
        if (CreatePool(d, &pi, &g_dlss.shpPool) != VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = g_dlss.shpPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &g_dlss.shpSetLayout;
        if (d->AllocateDescriptorSets(d->device, &ai, &g_dlss.shpSet) != VK_SUCCESS) return false;
        g_dlss.shpFailed = false;
        Log("[sharpen] sharpening pass ready");
    }
    if (g_dlss.shpBoundOut != g_dlss.outView) {  // output size changed (rare): new temporary image
        if (g_dlss.shpSetUsed) {  // frames in flight may still use the set: a new one from a fresh pool
            RenewPool(d, g_dlss.shpPool);
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = g_dlss.shpPool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &g_dlss.shpSetLayout;
            if (d->AllocateDescriptorSets(d->device, &ai, &g_dlss.shpSet) != VK_SUCCESS) {
                g_dlss.shpFailed = true;
                Log("[sharpen] couldn't allocate a descriptor set; sharpening off");
                return false;
            }
            g_dlss.shpSetUsed = false;
        }
        if (!CreateOwnImage(d, g_dlss.outW, g_dlss.outH, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &g_dlss.shpImage,
                            &g_dlss.shpView)) {
            g_dlss.shpFailed = true;
            Log("[sharpen] couldn't create the %ux%u image; sharpening off", g_dlss.outW, g_dlss.outH);
            return false;
        }
        VkDescriptorImageInfo src{g_dlss.pointSampler, g_dlss.outView, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo dst{VK_NULL_HANDLE, g_dlss.shpView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2] = {};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_dlss.shpSet, 0, 0, 1,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_dlss.shpSet, 1, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dst, nullptr, nullptr};
        d->UpdateDescriptorSets(d->device, 2, w, 0, nullptr);
        g_dlss.shpBoundOut = g_dlss.outView;
    }
    return true;
}

// After Evaluate, with outImage in GENERAL: sharpen into shpImage, copy back into outImage.
void RecordSharpen(DeviceData* d, VkCommandBuffer cb) {
    if (g_cfg.sharpness <= 0.f || !g_dlss.pointSampler || !EnsureSharpen(d)) return;
    VkImageMemoryBarrier b[2] = {};
    for (auto& x : b) {
        x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    // DLSS output written -> readable; temp image (contents not needed) -> writable
    b[0].image = g_dlss.outImage;
    b[0].oldLayout = b[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b[1].image = g_dlss.shpImage;
    b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[1].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    b[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                          0, nullptr, 2, b);
    ShpPush pc{{(int32_t)g_dlss.outW, (int32_t)g_dlss.outH}, g_cfg.sharpness};
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.shpPipeline);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.shpPipeLayout, 0, 1, &g_dlss.shpSet, 0, nullptr);
    d->CmdPushConstants(cb, g_dlss.shpPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    d->CmdDispatch(cb, (g_dlss.outW + 7) / 8, (g_dlss.outH + 7) / 8, 1);
    // copy back: temp -> source, output -> destination
    b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b[1].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                          nullptr, 2, b);
    VkImageCopy ic{};
    ic.srcSubresource = ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.extent = {g_dlss.outW, g_dlss.outH, 1};
    d->CmdCopyImage(cb, g_dlss.shpImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_dlss.outImage,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                          nullptr, 1, b);
    g_dlss.shpSetUsed = true;
}

// ---------------------------------------------------------------------------------------------
// Object motion pass (milestone 6)
// ---------------------------------------------------------------------------------------------
// Moving objects (vehicles...) only get camera motion from the compute pass. For meshes seen
// moving recently, the scene draws are replayed into the motion-vector image with object_mv.vert/
// .frag, which use this frame's model matrix (the game's instance data) and last frame's (matched
// on the CPU: nearest copy of the same mesh, within kObjMatchDist).
const uint32_t kObjVsSpirv[] = {
#include "object_mv_vert.spv.inc"
};
const uint32_t kObjFsSpirv[] = {
#include "object_mv_frag.spv.inc"
};
constexpr uint32_t kObjSlots = 16;  // see kMvSlots
constexpr uint32_t kObjMax = 16384;      // instances per frame
using objmatch::kObjMatchDist;
using objmatch::kObjMaxSearch;
constexpr uint64_t kObjMeshKeep = 300;   // frames a mesh stays "moving" after it last moved

std::unordered_map<uint64_t, uint64_t> g_movingMeshes;  // mesh -> last frame it was seen moving
struct ObjFrame {
    uint64_t frame = UINT64_MAX;
    std::vector<ObjDraw> draws;
    std::set<std::pair<VkBuffer, VkDeviceSize>> seen;  // depth prepass + colour pass draw the same
    uint32_t instances = 0;
} g_objFrame;
uint64_t g_objPrevFrame = UINT64_MAX;
struct ObjStats {
    uint64_t frames = 0, draws = 0, drawn = 0, instances = 0, moved = 0, unmatched = 0;
} g_objStats;

std::string ObjLayoutKey(const PipeVtx& p) {
    char k[160];
    std::snprintf(k, sizeof k, "%d/%u/%u/%d|%u/%d/%u/%u/%u/%u|%d/%d", (int)p.posFormat, p.posOffset, p.posStride,
                  (int)p.posInstanceRate, p.stride, (int)p.fmt, p.colOffset[0], p.colOffset[1], p.colOffset[2],
                  p.colOffset[3], (int)p.topology, (int)p.primitiveRestart);
    return k;
}

bool EnsureObjResources(DeviceData* d) {
    if (g_dlss.objFailed) return false;
    if (g_dlss.objRenderPass) return true;
    if (!d->CmdDrawIndirect || !d->CmdDrawIndexedIndirect) return false;
    g_dlss.objFailed = true;  // cleared on success
    VkDescriptorSetLayoutBinding b[2] = {};
    b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 2;
    li.pBindings = b;
    if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.objSetLayout) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_dlss.objSetLayout;
    if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.objPipeLayout) != VK_SUCCESS) return false;
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
                                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 8;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;
    if (CreatePool(d, &pi, &g_dlss.objPool) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    si.codeSize = sizeof kObjVsSpirv;
    si.pCode = kObjVsSpirv;
    if (d->CreateShaderModule(d->device, &si, nullptr, &g_dlss.objVs) != VK_SUCCESS) return false;
    si.codeSize = sizeof kObjFsSpirv;
    si.pCode = kObjFsSpirv;
    if (d->CreateShaderModule(d->device, &si, nullptr, &g_dlss.objFs) != VK_SUCCESS) return false;
    if (!CreateBuffer(d, (VkDeviceSize)kObjSlots * kObjMax * 64, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_dlss.objBuf,
                      &g_dlss.objPtr))
        return false;
    if (!CreateBuffer(d, (VkDeviceSize)kObjSlots * kObjMax * sizeof(VkDrawIndexedIndirectCommand),
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_dlss.objIndBuf,
                      &g_dlss.objIndPtr))
        return false;
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R16G16_SFLOAT;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpi{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    if (d->CreateRenderPass(d->device, &rpi, nullptr, &g_dlss.objRenderPass) != VK_SUCCESS) {
        g_dlss.objRenderPass = VK_NULL_HANDLE;
        return false;
    }
    g_dlss.objFailed = false;
    Log("[obj] object motion pass ready");
    return true;
}

VkPipeline ObjPipeline(DeviceData* d, const PipeVtx& p) {
    std::string key = ObjLayoutKey(p);
    auto it = g_dlss.objPipelines.find(key);
    if (it != g_dlss.objPipelines.end()) return it->second;
    VkVertexInputBindingDescription bind[3] = {
        {0, p.posStride, p.posInstanceRate ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX},
        {1, p.stride, VK_VERTEX_INPUT_RATE_INSTANCE},
        {2, 64, VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription attr[9];
    attr[0] = {0, 0, p.posFormat, p.posOffset};
    for (uint32_t c = 0; c < 4; ++c) {
        attr[1 + c] = {1 + c, 1, p.fmt, p.colOffset[c]};
        attr[5 + c] = {5 + c, 2, VK_FORMAT_R32G32B32A32_SFLOAT, c * 16};
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 3;
    vi.pVertexBindingDescriptions = bind;
    vi.vertexAttributeDescriptionCount = 9;
    vi.pVertexAttributeDescriptions = attr;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    ia.primitiveRestartEnable = p.primitiveRestart;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkPipelineShaderStageCreateInfo st[2] = {};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, g_dlss.objVs,
             "main", nullptr};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, g_dlss.objFs,
             "main", nullptr};
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = st;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &ds;
    gi.layout = g_dlss.objPipeLayout;
    gi.renderPass = g_dlss.objRenderPass;
    VkPipeline pipe = VK_NULL_HANDLE;
    // straight to the driver: our own CreateGraphicsPipelines hook must not patch or track it
    if (d->CreateGraphicsPipelines(d->device, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    g_dlss.objPipelines[key] = pipe;
    Log("[obj] pipeline for layout %s: %s", key.c_str(), pipe ? "created" : "FAILED");
    return pipe;
}

uint64_t Mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
uint64_t MeshHash(const CmdState& cs, const PipeVtx& pv, bool indexed, uint32_t count, uint32_t first,
                  int32_t vertexOffset) {
    uint64_t h = indexed ? Mix((uint64_t)(uintptr_t)cs.ib, cs.ibOff) : 0;
    h = Mix(h, ((uint64_t)first << 32) | count);
    h = Mix(h, (uint64_t)(int64_t)vertexOffset);
    if (pv.posBinding < 16) h = Mix(Mix(h, (uint64_t)(uintptr_t)cs.vb[pv.posBinding].first), cs.vb[pv.posBinding].second);
    return h;
}
uint32_t FormatComps(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 4;
        case VK_FORMAT_R32G32B32_SFLOAT: return 3;
        default: return 0;
    }
}
bool ViewportJitterOn() { return JitterActive(); }

// Which draws get the jitter. Only 3D geometry: full-screen passes (reflections, ambient occlusion,
// bloom, ...) work per pixel on images that are already jittered, and shifting them as well made the
// screen-space reflections flicker black on water. 3D draws are jittered in every render-size target,
// so passes that the scene reads back (the water normals) line up with it. No lock needed.
bool JitterThisDraw(const CmdState& cs) {
    if (!g_hot.jitter.load(std::memory_order_relaxed)) return false;
    bool screenPass = cs.pipe && cs.pipe->screenPass;
    if (screenPass && !g_hot.jitterScreen.load(std::memory_order_relaxed)) return false;
    if (cs.fbIsScene) return true;
    uint32_t w = g_hot.inW.load(std::memory_order_relaxed), h = g_hot.inH.load(std::memory_order_relaxed);
    return g_hot.jitterOther.load(std::memory_order_relaxed) && !screenPass && w && cs.fbW == w && cs.fbH == h;
}
// Solid geometry only: overlay lines/points drawn in 3D (guides, routes...) aren't objects.
bool IsTriangles(VkPrimitiveTopology t) {
    return t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST || t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
           t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
}

// Every scene draw, without a lock: the mesh if this draw is of a mesh that moved recently, else 0.
uint64_t ObjCandidate(const CmdState& cs, bool indexed, uint32_t count, uint32_t instanceCount, uint32_t first,
                      int32_t vertexOffset) {
    if (!g_hot.objects.load(std::memory_order_relaxed) || !cs.fbIsScene || !instanceCount || !cs.moving ||
        !cs.pipe || !cs.pipe->hasVtx)
        return 0;
    const PipeVtx& pv = cs.pipe->vtx;
    if (!pv.hasMdl || !pv.instanceRate || !IsTriangles(pv.topology) || pv.cols != 4 ||
        pv.fmt != VK_FORMAT_R32G32B32A32_SFLOAT || pv.mdlBinding >= 16 ||
        pv.posBinding >= 16 || !FormatComps(pv.posFormat) || pv.posInstanceRate)
        return 0;
    uint64_t mesh = MeshHash(cs, pv, indexed, count, first, vertexOffset);
    return cs.moving->count(mesh) ? mesh : 0;
}

// For a draw ObjCandidate picked: remember it for the object motion pass. Caller holds g_t.
void ObjRecordDraw(CmdState& cs, uint64_t mesh, bool indexed, uint32_t count, uint32_t instanceCount,
                   uint32_t first, int32_t vertexOffset, uint32_t firstInstance) {
    const PipeVtx& pv = cs.pipe->vtx;
    if (g_objFrame.frame != g_frame) {
        g_objFrame = ObjFrame{};
        g_objFrame.frame = g_frame;
    }
    ObjDraw od;
    od.layout = pv;
    od.posBuf = cs.vb[pv.posBinding].first;
    od.posOff = cs.vb[pv.posBinding].second;
    od.mdlBuf = cs.vb[pv.mdlBinding].first;
    od.mdlOff = cs.vb[pv.mdlBinding].second + (VkDeviceSize)firstInstance * pv.stride;
    if (!od.posBuf || !od.mdlBuf || (indexed && !cs.ib)) return;
    if (!g_objFrame.seen.insert({od.mdlBuf, od.mdlOff}).second) return;
    if (g_objFrame.instances + instanceCount > kObjMax) return;
    od.ib = cs.ib;
    od.ibOff = cs.ibOff;
    od.ibType = cs.ibType;
    od.indexed = indexed;
    od.count = count;
    od.first = first;
    od.instances = instanceCount;
    od.vertexOffset = vertexOffset;
    od.mesh = mesh;
    g_objFrame.instances += instanceCount;
    g_objFrame.draws.push_back(od);
}

// ---------------------------------------------------------------------------------------------
// Skin pass: motion vectors for animated models (people, animals)
// ---------------------------------------------------------------------------------------------
// TF3 draws them with shaders/mat/vs/skinning/*.vs: no model matrix, but 45 joint matrices in world
// space (u_skinned, set 3 binding 11) and a per-vertex attrInfluence (joint index + weight in each
// component). The camera pass gives them only the camera's motion, so walking people and animals
// smear. Here each skinned draw of the main 3D pass is replayed into the motion-vector image with
// skin_mv.vert, which skins every vertex with this frame's joints and last frame's. Last frame's are
// those of the same model nearest to where this one stands (its first joint), matched like vehicles
// (obj_match.h). Characters that didn't move or animate are left out at submit.
const uint32_t kSkinVsSpirv[] = {
#include "skin_mv_vert.spv.inc"
};
constexpr uint32_t kSkinSlots = 8;                  // command buffers in flight, like kObjSlots
constexpr uint32_t kSkinMax = 512;                  // skinned draws per frame
constexpr uint32_t kJoints = 45, kJointsBytes = kJoints * 64;
constexpr uint32_t kSkinStride = 5888;              // 2 x kJointsBytes, rounded up to a multiple of 256

struct SkinFrame {
    uint64_t frame = UINT64_MAX;
    std::vector<SkinDraw> draws;
    std::unordered_set<uint64_t> seen;  // the depth prepass and the colour pass draw the same model
} g_skinFrame;
struct SkinStats {
    uint64_t frames = 0, draws = 0, drawn = 0, unmatched = 0, unread = 0;
} g_skinStats;

bool EnsureSkinResources(DeviceData* d) {
    if (g_dlss.skinFailed) return false;
    if (g_dlss.skinPipeLayout) return true;
    g_dlss.skinFailed = true;  // cleared on success
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 1;
    li.pBindings = &b;
    if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.skinSetLayout) != VK_SUCCESS) return false;
    VkDescriptorSetLayout sets[2] = {g_dlss.objSetLayout, g_dlss.skinSetLayout};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 2;
    pli.pSetLayouts = sets;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (d->CreatePipelineLayout(d->device, &pli, nullptr, &layout) != VK_SUCCESS) return false;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (d->CreateDescriptorPool(d->device, &pi, nullptr, &pool) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_dlss.skinSetLayout;
    if (d->AllocateDescriptorSets(d->device, &ai, &g_dlss.skinSet) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    si.codeSize = sizeof kSkinVsSpirv;
    si.pCode = kSkinVsSpirv;
    if (d->CreateShaderModule(d->device, &si, nullptr, &g_dlss.skinVs) != VK_SUCCESS) return false;
    if (!CreateBuffer(d, (VkDeviceSize)kSkinSlots * kSkinMax * kSkinStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_dlss.skinBuf,
                      &g_dlss.skinPtr))
        return false;
    if (!CreateBuffer(d, (VkDeviceSize)kSkinSlots * kSkinMax * sizeof(VkDrawIndexedIndirectCommand),
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_dlss.skinIndBuf,
                      &g_dlss.skinIndPtr))
        return false;
    VkDescriptorBufferInfo bi{g_dlss.skinBuf, 0, 2 * kJointsBytes};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = g_dlss.skinSet;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w.pBufferInfo = &bi;
    d->UpdateDescriptorSets(d->device, 1, &w, 0, nullptr);
    g_dlss.skinPipeLayout = layout;
    g_dlss.skinFailed = false;
    Log("[skin] skin pass ready");
    return true;
}

bool SkinInflFormatOk(VkFormat f) {
    return f == VK_FORMAT_R32G32B32A32_SFLOAT || f == VK_FORMAT_R16G16B16A16_SFLOAT;
}

VkPipeline SkinPipeline(DeviceData* d, const PipeVtx& p) {
    char k[160];
    std::snprintf(k, sizeof k, "%d/%u/%u|%d/%u/%u|%d/%d", (int)p.posFormat, p.posOffset, p.posStride,
                  (int)p.inflFormat, p.inflOffset, p.inflStride, (int)p.topology, (int)p.primitiveRestart);
    std::string key = k;
    auto it = g_dlss.skinPipelines.find(key);
    if (it != g_dlss.skinPipelines.end()) return it->second;
    VkVertexInputBindingDescription bind[2] = {{0, p.posStride, VK_VERTEX_INPUT_RATE_VERTEX},
                                               {1, p.inflStride, VK_VERTEX_INPUT_RATE_VERTEX}};
    VkVertexInputAttributeDescription attr[2] = {{0, 0, p.posFormat, p.posOffset}, {1, 1, p.inflFormat, p.inflOffset}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 2;
    vi.pVertexBindingDescriptions = bind;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions = attr;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = p.topology;
    ia.primitiveRestartEnable = p.primitiveRestart;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkPipelineShaderStageCreateInfo st[2] = {};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, g_dlss.skinVs,
             "main", nullptr};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, g_dlss.objFs,
             "main", nullptr};
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = st;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &ds;
    gi.layout = g_dlss.skinPipeLayout;
    gi.renderPass = g_dlss.objRenderPass;
    VkPipeline pipe = VK_NULL_HANDLE;
    // straight to the driver: our own CreateGraphicsPipelines hook must not patch or track it
    if (d->CreateGraphicsPipelines(d->device, VK_NULL_HANDLE, 1, &gi, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    g_dlss.skinPipelines[key] = pipe;
    Log("[skin] pipeline for layout %s: %s", key.c_str(), pipe ? "created" : "FAILED");
    return pipe;
}

// Every scene draw, without a lock: is this one of an animated model the skin pass can replay?
bool SkinCandidate(const CmdState& cs, uint32_t instanceCount) {
    if (!g_hot.skin.load(std::memory_order_relaxed) || !cs.fbIsScene || instanceCount != 1 || !cs.pipe ||
        !cs.pipe->hasVtx || cs.sets.size() < 4)
        return false;
    const PipeVtx& pv = cs.pipe->vtx;
    return pv.skinned && IsTriangles(pv.topology) && pv.posBinding < 16 && FormatComps(pv.posFormat) &&
           !pv.posInstanceRate && pv.inflBinding < 16 && !pv.inflInstanceRate && SkinInflFormatOk(pv.inflFormat);
}

// For a draw SkinCandidate picked: remember it, with where its joints are. Caller holds g_t.
void SkinRecordDraw(CmdState& cs, bool indexed, uint32_t count, uint32_t first, int32_t vertexOffset) {
    const PipeVtx& pv = cs.pipe->vtx;
    if (g_skinFrame.frame != g_frame) {
        g_skinFrame = SkinFrame{};
        g_skinFrame.frame = g_frame;
    }
    if (g_skinFrame.draws.size() >= kSkinMax) return;
    SkinDraw sd;
    {   // the joints: set 3, binding 11 (u_skinned), plus its dynamic offset
        const BoundSet& bs = cs.sets[3];
        std::shared_lock<std::shared_mutex> dl(g_descLock);
        auto c = g_setContents.find(bs.set);
        if (c == g_setContents.end()) return;
        auto b = c->second.find(11);
        if (b == c->second.end() || b->second.empty()) return;
        const DescItem& di = b->second[0];
        if (di.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && di.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) return;
        sd.jointsBuf = di.buffer;
        sd.jointsOff = di.offset;
        for (const auto& [binding, o] : bs.dyn)
            if (binding == 11) sd.jointsOff += o;
        sd.jointsLen = di.range == VK_WHOLE_SIZE ? kJointsBytes : std::min<VkDeviceSize>(di.range, kJointsBytes);
    }
    sd.layout = pv;
    sd.posBuf = cs.vb[pv.posBinding].first;
    sd.posOff = cs.vb[pv.posBinding].second;
    sd.inflBuf = cs.vb[pv.inflBinding].first;
    sd.inflOff = cs.vb[pv.inflBinding].second;
    if (!sd.jointsBuf || !sd.posBuf || !sd.inflBuf || (indexed && !cs.ib) || sd.jointsLen < 64) return;
    sd.ib = cs.ib;
    sd.ibOff = cs.ibOff;
    sd.ibType = cs.ibType;
    sd.indexed = indexed;
    sd.count = count;
    sd.first = first;
    sd.vertexOffset = vertexOffset;
    sd.mesh = MeshHash(cs, pv, indexed, count, first, vertexOffset);
    if (!g_skinFrame.seen.insert(Mix(Mix(sd.mesh, (uint64_t)(uintptr_t)sd.jointsBuf), sd.jointsOff)).second) return;
    g_skinFrame.draws.push_back(sd);
}

// Inside the object pass's render pass (RecordObjectPass): replay this frame's skinned draws. Each one
// draws nothing until SkinFillPrev enables it at submit.
void RecordSkinDraws(DeviceData* d, VkCommandBuffer cb, CmdState& cs, uint32_t dyn) {
    cs.skinDraws.clear();
    uint32_t slot = (uint32_t)(g_dlss.skinCounter++ % kSkinSlots);
    VkPipeline bound = VK_NULL_HANDLE;
    for (SkinDraw sd : g_skinFrame.draws) {
        VkPipeline pipe = SkinPipeline(d, sd.layout);
        if (!pipe) continue;
        if (pipe != bound) {
            d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            bound = pipe;
        }
        sd.cmd = (uint32_t)cs.skinDraws.size();
        uint32_t entry = slot * kSkinMax + sd.cmd;
        VkDescriptorSet sets[2] = {g_dlss.objSet, g_dlss.skinSet};
        uint32_t dyns[2] = {dyn, entry * kSkinStride};
        d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_dlss.skinPipeLayout, 0, 2, sets, 2, dyns);
        VkBuffer bufs[2] = {sd.posBuf, sd.inflBuf};
        VkDeviceSize offs[2] = {sd.posOff, sd.inflOff};
        d->CmdBindVertexBuffers(cb, 0, 2, bufs, offs);
        VkDeviceSize cmdOff = (VkDeviceSize)entry * sizeof(VkDrawIndexedIndirectCommand);
        auto* ic = reinterpret_cast<VkDrawIndexedIndirectCommand*>(g_dlss.skinIndPtr + cmdOff);
        if (sd.indexed) {
            *ic = {sd.count, 0, sd.first, sd.vertexOffset, 0};
            d->CmdBindIndexBuffer(cb, sd.ib, sd.ibOff, sd.ibType);
            d->CmdDrawIndexedIndirect(cb, g_dlss.skinIndBuf, cmdOff, 1, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            *reinterpret_cast<VkDrawIndirectCommand*>(ic) = {sd.count, 0, sd.first, 0};
            d->CmdDrawIndirect(cb, g_dlss.skinIndBuf, cmdOff, 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        cs.skinDraws.push_back(sd);
    }
    cs.skinSlot = slot;
    cs.skinPending = !cs.skinDraws.empty();
}

// In RecordUpscale, after the camera motion vectors are in mvImage (TRANSFER_DST layout).
// Returns true if the pass was recorded (mvImage is then in COLOR_ATTACHMENT layout).
bool RecordObjectPass(DeviceData* d, VkCommandBuffer cb, CmdState& cs, VkImageView depthView, uint32_t dyn) {
    bool haveObj = g_cfg.objectMotion && g_objFrame.frame == g_frame && !g_objFrame.draws.empty();
    bool haveSkin = g_cfg.objectMotion && g_cfg.skinMotion && g_skinFrame.frame == g_frame && !g_skinFrame.draws.empty();
    if ((!haveObj && !haveSkin) || !g_dlss.sceneVpValid) return false;
    if (!EnsureObjResources(d)) return false;
    if (haveSkin && !EnsureSkinResources(d)) haveSkin = false;
    if (!haveObj && !haveSkin) return false;
    if (g_dlss.objDepthView != depthView || !g_dlss.objSet) {
        bool isNew = false;
        VkDescriptorSet set = CachedSetRaw(d, g_dlss.objSets, depthView, g_dlss.objPool, g_dlss.objSetLayout,
                                           g_dlss.objSetUsed, isNew);
        if (!set) return false;
        if (isNew) {
            VkDescriptorImageInfo ii{g_dlss.pointSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorBufferInfo ub{g_dlss.uboBuffer, 0, sizeof(MvUbo)};
            VkWriteDescriptorSet w[2] = {};
            w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii, nullptr, nullptr};
            w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &ub, nullptr};
            d->UpdateDescriptorSets(d->device, 2, w, 0, nullptr);
        }
        g_dlss.objSet = set;
        g_dlss.objDepthView = depthView;
    }
    if (g_dlss.objFbView != g_dlss.mvView) {
        if (g_dlss.objFb) {  // frames in flight may still use it
            VkFramebuffer old = g_dlss.objFb;
            Retire([old](DeviceData* dd) { dd->DestroyFramebuffer(dd->device, old, nullptr); });
        }
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = g_dlss.objRenderPass;
        fi.attachmentCount = 1;
        fi.pAttachments = &g_dlss.mvView;
        fi.width = g_dlss.inW;
        fi.height = g_dlss.inH;
        fi.layers = 1;
        g_dlss.objFb = VK_NULL_HANDLE;
        if (d->CreateFramebuffer(d->device, &fi, nullptr, &g_dlss.objFb) != VK_SUCCESS) {
            g_dlss.objFb = VK_NULL_HANDLE;
            g_dlss.objFailed = true;
            Log("[obj] couldn't create the framebuffer; object motion off");
            return false;
        }
        g_dlss.objFbView = g_dlss.mvView;
    }
    uint32_t slot = (uint32_t)(g_dlss.objCounter++ % kObjSlots);
    Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rb.renderPass = g_dlss.objRenderPass;
    rb.framebuffer = g_dlss.objFb;
    rb.renderArea = {{0, 0}, {g_dlss.inW, g_dlss.inH}};
    d->CmdBeginRenderPass(cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp = g_dlss.sceneVp;
    if (ViewportJitterOn()) {
        float jx, jy;
        FrameJitter(jx, jy);
        vp.x += jx;
        vp.y += jy;
    }
    VkRect2D sc{{0, 0}, {g_dlss.inW, g_dlss.inH}};
    d->CmdSetViewport(cb, 0, 1, &vp);
    d->CmdSetScissor(cb, 0, 1, &sc);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_dlss.objPipeLayout, 0, 1, &g_dlss.objSet, 1, &dyn);
    cs.objDraws.clear();
    uint32_t next = 0;
    VkPipeline bound = VK_NULL_HANDLE;
    static const std::vector<ObjDraw> kNoDraws;
    for (ObjDraw od : haveObj ? g_objFrame.draws : kNoDraws) {
        VkPipeline pipe = ObjPipeline(d, od.layout);
        if (!pipe) continue;
        if (pipe != bound) {
            d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            bound = pipe;
        }
        od.dst = next;
        next += od.instances;
        od.cmd = (uint32_t)cs.objDraws.size();
        VkBuffer bufs[3] = {od.posBuf, od.mdlBuf, g_dlss.objBuf};
        VkDeviceSize offs[3] = {od.posOff, od.mdlOff, ((VkDeviceSize)slot * kObjMax + od.dst) * 64};
        d->CmdBindVertexBuffers(cb, 0, 3, bufs, offs);
        // Indirect, so that ObjFillPrev can drop the draw at submit if none of its instances moved. Until
        // then it draws nothing, also if this command buffer is never submitted.
        VkDeviceSize cmdOff = ((VkDeviceSize)slot * kObjMax + od.cmd) * sizeof(VkDrawIndexedIndirectCommand);
        auto* ic = reinterpret_cast<VkDrawIndexedIndirectCommand*>(g_dlss.objIndPtr + cmdOff);
        if (od.indexed) {
            *ic = {od.count, 0, od.first, od.vertexOffset, 0};
            d->CmdBindIndexBuffer(cb, od.ib, od.ibOff, od.ibType);
            d->CmdDrawIndexedIndirect(cb, g_dlss.objIndBuf, cmdOff, 1, sizeof(VkDrawIndexedIndirectCommand));
        } else {
            *reinterpret_cast<VkDrawIndirectCommand*>(ic) = {od.count, 0, od.first, 0};
            d->CmdDrawIndirect(cb, g_dlss.objIndBuf, cmdOff, 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        cs.objDraws.push_back(od);
    }
    if (haveSkin) RecordSkinDraws(d, cb, cs, dyn);
    else cs.skinDraws.clear(), cs.skinPending = false;
    d->CmdEndRenderPass(cb);
    g_dlss.objSetUsed = true;
    cs.objSlot = slot;
    cs.objPending = !cs.objDraws.empty();
    return true;
}

// At submit: fill last frame's model matrix for every replayed instance (or this frame's when the
// object can't be matched, which leaves it with camera motion only). Matching: obj_match.h.
// The buffers below are kept between frames (cleared, not freed): at 10000+ vehicles, per-frame
// allocations would cost more than the matching itself.
struct ObjMatchState {
    std::unordered_map<uint64_t, std::vector<objmatch::PrevInst>> prev, next;  // mesh -> copies
    objmatch::ExactTable prevExact, nextExact;
    struct Cur {
        float m[16];
        bool valid;
    };
    std::vector<Cur> cur;                 // this frame's instances, draw after draw
    std::vector<uint32_t> drawFirst;      // first entry in `cur` of each draw
    std::unordered_map<uint64_t, std::vector<uint32_t>> meshDraws;  // mesh -> its draws
    std::vector<float> trans;
    std::vector<int> match;
    std::vector<uint32_t> idx;
    std::vector<char> copy;
} g_om;

uint64_t ObjExactKey(const float* m) {
    uint32_t x, y, z;
    std::memcpy(&x, &m[12], 4);
    std::memcpy(&y, &m[13], 4);
    std::memcpy(&z, &m[14], 4);
    return Mix(Mix(Mix(0x6a09e667f3bcc908ull, x), y), z);
}

void ObjFillPrev(CmdState& cs) {
    if (!cs.objPending || !g_dlss.objPtr) return;
    cs.objPending = false;
    ObjMatchState& s = g_om;
    bool havePrev = g_objPrevFrame != UINT64_MAX && g_objPrevFrame + 1 == g_frame;
    if (!havePrev) {
        for (auto& [m, v] : s.prev) v.clear();
        s.prevExact.Reset(0);
    }
    // 1. Read every replayed instance's matrix (each draw all at once, or not at all).
    s.cur.clear();
    s.drawFirst.resize(cs.objDraws.size());
    for (auto& [m, v] : s.meshDraws) v.clear();
    for (uint32_t di = 0; di < (uint32_t)cs.objDraws.size(); ++di) {
        const ObjDraw& od = cs.objDraws[di];
        s.drawFirst[di] = (uint32_t)s.cur.size();
        s.meshDraws[od.mesh].push_back(di);
        size_t span = 0;
        for (int c = 0; c < 4; ++c) span = std::max(span, (size_t)od.layout.colOffset[c] + 16);
        if (od.instances) span += (size_t)(od.instances - 1) * od.layout.stride;
        char* src = od.instances ? RefData(od.mdlBuf, od.mdlOff, span) : nullptr;
        if (src) {
            s.copy.resize(span);
            CopyFromMapped(s.copy.data(), src, span);
            src = s.copy.data();
        }
        for (uint32_t i = 0; i < od.instances; ++i) {
            ObjMatchState::Cur c{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, src != nullptr};
            if (src)
                for (int k = 0; k < 4; ++k)
                    std::memcpy(c.m + k * 4, src + (size_t)i * od.layout.stride + od.layout.colOffset[k], 16);
            s.cur.push_back(c);
        }
    }
    // 2. Match per mesh (its copies can be spread over several draws), 3. write each instance's previous
    // matrix: last frame's copy, or its own (no motion) if it has none.
    for (auto& [m, v] : s.next) v.clear();
    s.nextExact.Reset(s.cur.size());
    std::vector<char> drawMoved(cs.objDraws.size(), 0);
    uint64_t moved = 0, unmatched = 0, total = 0;
    uint32_t predicted = 0;
    char* base = g_dlss.objPtr + (size_t)cs.objSlot * kObjMax * 64;
    for (auto& [mesh, draws] : s.meshDraws) {
        if (draws.empty()) continue;
        s.idx.clear();
        for (uint32_t di : draws)
            for (uint32_t i = 0; i < cs.objDraws[di].instances; ++i) s.idx.push_back(s.drawFirst[di] + i);
        auto pp = s.prev.find(mesh);
        std::vector<objmatch::PrevInst>* prev = pp != s.prev.end() && !pp->second.empty() ? &pp->second : nullptr;
        s.match.assign(s.idx.size(), -1);
        if (prev) {
            s.trans.resize(s.idx.size() * 3);
            for (size_t i = 0; i < s.idx.size(); ++i) std::memcpy(&s.trans[i * 3], &s.cur[s.idx[i]].m[12], 12);
            objmatch::MeshGrids grids;
            objmatch::MatchAll(s.trans.data(), (uint32_t)s.idx.size(), *prev, grids,
                               [&](uint32_t i) -> int {
                                   const auto& c = s.cur[s.idx[i]];
                                   if (!c.valid) return -1;
                                   int k = s.prevExact.Find(ObjExactKey(c.m), mesh);
                                   return k >= 0 && (size_t)k < prev->size() ? k : -1;
                               },
                               s.match, &predicted);
        }
        auto& list = s.next[mesh];
        uint32_t di = 0;
        for (size_t i = 0; i < s.idx.size(); ++i) {
            const auto& c = s.cur[s.idx[i]];
            int k = c.valid ? s.match[i] : -1;  // never pair what we couldn't read
            while (di + 1 < draws.size() && s.idx[i] >= s.drawFirst[draws[di + 1]]) ++di;
            const ObjDraw& od = cs.objDraws[draws[di]];
            uint32_t inst = s.idx[i] - s.drawFirst[draws[di]];
            const float* prevM = k >= 0 ? (*prev)[k].m : c.m;
            if (k < 0) ++unmatched;
            else if (std::memcmp(prevM, c.m, 64) != 0) ++moved, drawMoved[draws[di]] = 1;
            // A draw is read all or none, so an unread draw has no matched instance and stays disabled.
            std::memcpy(base + (size_t)(od.dst + inst) * 64, prevM, 64);
            if (c.valid) {
                objmatch::PrevInst pi{};
                std::memcpy(pi.m, c.m, 64);
                if (k >= 0)
                    for (int a = 0; a < 3; ++a) pi.vel[a] = c.m[12 + a] - (*prev)[k].m[12 + a];
                s.nextExact.Insert(ObjExactKey(c.m), mesh, (uint32_t)list.size());
                list.push_back(pi);
            }
            ++total;
        }
    }
    // Only draws with a moving instance: for the others, the camera pass already has the full motion.
    // (object_mv.vert drops the instances that didn't move in the draws that remain.)
    uint64_t drawn = 0;
    for (uint32_t di = 0; di < (uint32_t)cs.objDraws.size(); ++di) {
        if (!drawMoved[di]) continue;
        const ObjDraw& od = cs.objDraws[di];
        auto* ic = reinterpret_cast<VkDrawIndexedIndirectCommand*>(
            g_dlss.objIndPtr + ((size_t)cs.objSlot * kObjMax + od.cmd) * sizeof(VkDrawIndexedIndirectCommand));
        ic->instanceCount = od.instances;  // the same field in VkDrawIndirectCommand
        ++drawn;
    }
    std::swap(s.prev, s.next);
    std::swap(s.prevExact, s.nextExact);
    if (g_frame % 600 == 0) {  // forget meshes that are gone
        for (auto it = s.prev.begin(); it != s.prev.end();) it = it->second.empty() ? s.prev.erase(it) : std::next(it);
        for (auto it = s.meshDraws.begin(); it != s.meshDraws.end();)
            it = it->second.empty() ? s.meshDraws.erase(it) : std::next(it);
        s.next.clear();
    }
    g_objPrevFrame = g_frame;
    ++g_objStats.frames;
    g_objStats.draws += cs.objDraws.size();
    g_objStats.drawn += drawn;
    g_objStats.instances += total;
    g_objStats.moved += moved;
    g_objStats.unmatched += unmatched;
    if (LogFrame(g_frame))
        Log("[obj] frame %llu: %zu draws (%llu with moving instances drawn), %llu instances of %zu moving "
            "meshes; %llu moved (%u found by their speed), %llu unmatched (totals: %llu frames, %llu instances, "
            "%llu moved)",
            (unsigned long long)g_frame, cs.objDraws.size(), (unsigned long long)drawn, (unsigned long long)total,
            g_movingMeshes.size(), (unsigned long long)moved, predicted, (unsigned long long)unmatched,
            (unsigned long long)g_objStats.frames, (unsigned long long)g_objStats.instances,
            (unsigned long long)g_objStats.moved);
}

// At submit: copy each replayed character's joints, find last frame's joints of the same character
// and enable the draws of those that moved or animated.
struct SkinPrevChar {
    std::array<float, kJoints * 16> joints;
};
struct SkinMatchState {
    std::unordered_map<uint64_t, std::vector<objmatch::PrevInst>> prevInst, nextInst;  // mesh -> first joints
    std::unordered_map<uint64_t, std::vector<SkinPrevChar>> prev, next;              // mesh -> all joints
    uint64_t frame = UINT64_MAX;
} g_sm;

void SkinFillPrev(CmdState& cs) {
    if (!cs.skinPending || !g_dlss.skinPtr) return;
    cs.skinPending = false;
    SkinMatchState& s = g_sm;
    if (s.frame == UINT64_MAX || s.frame + 1 != g_frame) {
        s.prevInst.clear();
        s.prev.clear();
    }
    size_t n = cs.skinDraws.size();
    std::vector<SkinPrevChar> cur(n);
    std::vector<char> valid(n, 0);
    std::unordered_map<uint64_t, std::vector<uint32_t>> byMesh;
    for (uint32_t i = 0; i < (uint32_t)n; ++i) {
        const SkinDraw& sd = cs.skinDraws[i];
        cur[i].joints.fill(0.f);
        if (char* src = RefData(sd.jointsBuf, sd.jointsOff, sd.jointsLen)) {
            CopyFromMapped(cur[i].joints.data(), src, (size_t)sd.jointsLen);
            valid[i] = 1;
            byMesh[sd.mesh].push_back(i);
        } else {
            ++g_skinStats.unread;
        }
    }
    for (auto& [m, v] : s.nextInst) v.clear();
    for (auto& [m, v] : s.next) v.clear();
    uint64_t drawn = 0, unmatched = 0;
    std::vector<float> trans;
    std::vector<int> match;
    for (auto& [mesh, idx] : byMesh) {
        auto pi = s.prevInst.find(mesh);
        auto pj = s.prev.find(mesh);
        bool have = pi != s.prevInst.end() && pj != s.prev.end() && !pi->second.empty() &&
                    pi->second.size() == pj->second.size();
        match.assign(idx.size(), -1);
        if (have) {
            trans.resize(idx.size() * 3);
            for (size_t k = 0; k < idx.size(); ++k) std::memcpy(&trans[k * 3], &cur[idx[k]].joints[12], 12);
            objmatch::MeshGrids grids;
            objmatch::MatchAll(trans.data(), (uint32_t)idx.size(), pi->second, grids, [](uint32_t) { return -1; },
                               match);
        }
        auto& ni = s.nextInst[mesh];
        auto& nj = s.next[mesh];
        for (size_t k = 0; k < idx.size(); ++k) {
            uint32_t i = idx[k];
            const SkinDraw& sd = cs.skinDraws[i];
            const float* prevJ = match[k] >= 0 ? pj->second[match[k]].joints.data() : cur[i].joints.data();
            char* dst = g_dlss.skinPtr + ((size_t)cs.skinSlot * kSkinMax + sd.cmd) * kSkinStride;
            std::memcpy(dst, cur[i].joints.data(), kJointsBytes);
            std::memcpy(dst + kJointsBytes, prevJ, kJointsBytes);
            if (match[k] < 0) ++unmatched;
            else if (std::memcmp(prevJ, cur[i].joints.data(), kJointsBytes) != 0) {
                auto* ic = reinterpret_cast<VkDrawIndexedIndirectCommand*>(
                    g_dlss.skinIndPtr + ((size_t)cs.skinSlot * kSkinMax + sd.cmd) * sizeof(VkDrawIndexedIndirectCommand));
                ic->instanceCount = 1;  // the same field in VkDrawIndirectCommand
                ++drawn;
            }
            objmatch::PrevInst p{};
            std::memcpy(p.m, cur[i].joints.data(), 64);
            if (match[k] >= 0)
                for (int a = 0; a < 3; ++a) p.vel[a] = cur[i].joints[12 + a] - pi->second[match[k]].m[12 + a];
            ni.push_back(p);
            nj.push_back(cur[i]);
        }
    }
    std::swap(s.prevInst, s.nextInst);
    std::swap(s.prev, s.next);
    if (g_frame % 600 == 0) {  // forget models that are gone
        for (auto it = s.prevInst.begin(); it != s.prevInst.end();)
            it = it->second.empty() ? s.prevInst.erase(it) : std::next(it);
        for (auto it = s.prev.begin(); it != s.prev.end();) it = it->second.empty() ? s.prev.erase(it) : std::next(it);
        s.nextInst.clear();
        s.next.clear();
    }
    s.frame = g_frame;
    ++g_skinStats.frames;
    g_skinStats.draws += n;
    g_skinStats.drawn += drawn;
    g_skinStats.unmatched += unmatched;
    if (LogFrame(g_frame))
        Log("[skin] frame %llu: %zu skinned draws, %llu moved or animated, %llu unmatched (totals: %llu frames, "
            "%llu draws, %llu drawn, %llu not readable)",
            (unsigned long long)g_frame, n, (unsigned long long)drawn, (unsigned long long)unmatched,
            (unsigned long long)g_skinStats.frames, (unsigned long long)g_skinStats.draws,
            (unsigned long long)g_skinStats.drawn, (unsigned long long)g_skinStats.unread);
}

// ---------------------------------------------------------------------------------------------
// FSR 3.1 (AMD FidelityFX API, amd_fidelityfx_vk.dll next to the layer)
// ---------------------------------------------------------------------------------------------
struct Fsr {
#ifdef _WIN32
    HMODULE lib = nullptr;
#endif
    bool loadTried = false, available = false, failed = false;
    bool deviceReady = false;  // the game's device was created with FSR's features
    std::string why = "not loaded";
    PfnFfxCreateContext create = nullptr;
    PfnFfxDestroyContext destroy = nullptr;
    PfnFfxDispatch dispatch = nullptr;
    PfnFfxQuery query = nullptr;
    ffxContext ctx = nullptr;
    VkPhysicalDevice appPhysicalDevice = VK_NULL_HANDLE;  // the loader's handle for our GPU (see AppPhysicalDevice)
    uint32_t inW = 0, inH = 0, outW = 0, outH = 0;
    int debugInUse = -1, srgbInUse = -1;
    double lastMs = 0;
    uint64_t dispatches = 0;
} g_fsr;

void FfxMessage(uint32_t type, const wchar_t* msg) {
    static int count = 0;
    if (count++ > 200) return;  // debug checking repeats itself every frame
    std::wstring m(msg ? msg : L"");
    while (!m.empty() && (m.back() == L'\n' || m.back() == L'\r')) m.pop_back();
    Log("[fsr] %s: %s", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", Narrow(m).c_str());
}

// Load amd_fidelityfx_vk.dll once. Caller holds g_t.
bool FsrLoad() {
    if (!g_fsr.deviceReady) return false;  // g_fsr.why says why
    if (g_fsr.loadTried) return g_fsr.available;
    g_fsr.loadTried = true;
#ifdef _WIN32
    std::wstring path = ModuleDir() + L"\\amd_fidelityfx_vk.dll";
    g_fsr.lib = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_fsr.lib) {
        g_fsr.why = "amd_fidelityfx_vk.dll is missing from the mod's bin folder";
        Log("[fsr] couldn't load %s (error %lu)", Narrow(path).c_str(), (unsigned long)GetLastError());
        return false;
    }
    g_fsr.create = (PfnFfxCreateContext)(void*)GetProcAddress(g_fsr.lib, "ffxCreateContext");
    g_fsr.destroy = (PfnFfxDestroyContext)(void*)GetProcAddress(g_fsr.lib, "ffxDestroyContext");
    g_fsr.dispatch = (PfnFfxDispatch)(void*)GetProcAddress(g_fsr.lib, "ffxDispatch");
    g_fsr.query = (PfnFfxQuery)(void*)GetProcAddress(g_fsr.lib, "ffxQuery");
    if (!g_fsr.create || !g_fsr.destroy || !g_fsr.dispatch || !g_fsr.query) {
        g_fsr.why = "amd_fidelityfx_vk.dll is not a FidelityFX API runtime (wrong file?)";
        Log("[fsr] %s", g_fsr.why.c_str());
        return false;
    }
    g_fsr.available = true;
    Log("[fsr] loaded %s", Narrow(path).c_str());
#else
    g_fsr.why = "FSR is only available on Windows";
#endif
    return g_fsr.available;
}

// The FSR runtime calls instance functions (vkGetPhysicalDeviceProperties, ...) through vulkan-1.dll,
// i.e. the loader's trampolines, which only accept the application's physical-device handles. The
// handle a layer sees in vkCreateDevice is the loader's unwrapped one; passing that to FSR makes the
// loader abort the process. So ask the loader for its handles and pick the one for our GPU (by UUID).
// Caller holds g_t.
VkPhysicalDevice AppPhysicalDevice(DeviceData* d) {
#ifdef _WIN32
    if (g_fsr.appPhysicalDevice) return g_fsr.appPhysicalDevice;
    HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
    auto enumerate = vk ? (PFN_vkEnumeratePhysicalDevices)(void*)GetProcAddress(vk, "vkEnumeratePhysicalDevices") : nullptr;
    auto loaderProps2 =
        vk ? (PFN_vkGetPhysicalDeviceProperties2)(void*)GetProcAddress(vk, "vkGetPhysicalDeviceProperties2") : nullptr;
    InstanceData* inst = d->instance;
    auto ourProps2 = inst ? (PFN_vkGetPhysicalDeviceProperties2)inst->GetInstanceProcAddr(
                                inst->instance, "vkGetPhysicalDeviceProperties2")
                          : nullptr;
    if (!enumerate || !loaderProps2 || !ourProps2) {
        Log("[fsr] can't reach the Vulkan loader's functions (vulkan-1.dll %s)", vk ? "loaded" : "not loaded");
        return VK_NULL_HANDLE;
    }
    auto uuid = [](PFN_vkGetPhysicalDeviceProperties2 fn, VkPhysicalDevice pd, uint8_t out[VK_UUID_SIZE]) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p.pNext = &id;
        fn(pd, &p);
        std::memcpy(out, id.deviceUUID, VK_UUID_SIZE);
    };
    uint8_t ours[VK_UUID_SIZE];
    uuid(ourProps2, d->physicalDevice, ours);
    uint32_t n = 0;
    enumerate(inst->instance, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    if (n) enumerate(inst->instance, &n, pds.data());
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t theirs[VK_UUID_SIZE];
        uuid(loaderProps2, pds[i], theirs);
        if (!std::memcmp(ours, theirs, VK_UUID_SIZE)) {
            g_fsr.appPhysicalDevice = pds[i];
            Log("[fsr] GPU handle for the FSR runtime: %s (layer handle %s, %u GPUs)", H(pds[i]).c_str(),
                H(d->physicalDevice).c_str(), n);
            return pds[i];
        }
    }
    Log("[fsr] none of the loader's %u GPUs matches ours", n);
#endif
    return VK_NULL_HANDLE;
}

// (Re)create the FSR context for the current sizes. Caller holds g_t.
bool FsrEnsure(DeviceData* d) {
    int dbg = g_cfg.fsrDebug ? 1 : 0;
    if (g_fsr.ctx && g_fsr.inW == g_dlss.inW && g_fsr.inH == g_dlss.inH && g_fsr.outW == g_dlss.outW &&
        g_fsr.outH == g_dlss.outH && g_fsr.debugInUse == dbg && g_fsr.srgbInUse == g_cfg.fsrColorSrgb)
        return true;
    if (g_fsr.failed || !FsrLoad()) return false;
    if (g_fsr.ctx) {
        Log("[fsr] size or settings changed, recreating the context");
        WaitIdle(d, "FSR context recreated");
        g_fsr.destroy(&g_fsr.ctx, nullptr);
        g_fsr.ctx = nullptr;
    }
    VkPhysicalDevice appPd = AppPhysicalDevice(d);
    if (!appPd) {
        g_fsr.why = "FSR 3.1 could not find the GPU through the Vulkan loader";
        g_fsr.failed = true;
        Log("[fsr] %s", g_fsr.why.c_str());
        return false;
    }
    ffxCreateBackendVKDesc be{};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    be.vkDevice = d->device;
    be.vkPhysicalDevice = appPd;  // the loader's handle: FSR calls instance functions through vulkan-1.dll
    be.vkDeviceProcAddr = d->GetDeviceProcAddr;  // the next layer's: FSR's commands bypass our hooks
    ffxCreateContextDescUpscale cd{};
    cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    cd.header.pNext = &be.header;
    // Depth is OpenGL style (near 0, far 1: not inverted); the input is tone-mapped LDR colour.
    cd.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    if (g_cfg.fsrColorSrgb) cd.flags |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
    if (dbg) cd.flags |= FFX_UPSCALE_ENABLE_DEBUG_CHECKING;
    cd.maxRenderSize = {g_dlss.inW, g_dlss.inH};
    cd.maxUpscaleSize = {g_dlss.outW, g_dlss.outH};
    cd.fpMessage = &FfxMessage;
    Log("[fsr] creating the context (%ux%u -> %ux%u)", g_dlss.inW, g_dlss.inH, g_dlss.outW, g_dlss.outH);
    ffxReturnCode_t r = g_fsr.create(&g_fsr.ctx, &cd.header, nullptr);
    if (r != FFX_API_RETURN_OK || !g_fsr.ctx) {
        char b[96];
        std::snprintf(b, sizeof b, "FSR 3.1 could not be started (FidelityFX error %u)", (unsigned)r);
        g_fsr.why = b;
        g_fsr.failed = true;
        g_fsr.ctx = nullptr;
        Log("[fsr] %s", b);
        return false;
    }
    g_fsr.inW = g_dlss.inW;
    g_fsr.inH = g_dlss.inH;
    g_fsr.outW = g_dlss.outW;
    g_fsr.outH = g_dlss.outH;
    g_fsr.debugInUse = dbg;
    g_fsr.srgbInUse = g_cfg.fsrColorSrgb;
    g_dlss.resetNext = true;
    ffxQueryGetProviderVersion pv{};
    pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    const char* ver = g_fsr.query(&g_fsr.ctx, &pv.header) == FFX_API_RETURN_OK && pv.versionName ? pv.versionName : "?";
    Log("[fsr] context created: %ux%u -> %ux%u, FSR version %s, colour %s%s", g_dlss.inW, g_dlss.inH, g_dlss.outW,
        g_dlss.outH, ver, g_cfg.fsrColorSrgb ? "sRGB" : "linear", dbg ? ", debug checking on" : "");
    return true;
}

FfxApiResource FfxImage(VkImage img, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage, uint32_t state) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.usage = usage;
    uint32_t extra = state == FFX_API_RESOURCE_STATE_UNORDERED_ACCESS ? (uint32_t)FFX_API_RESOURCE_USAGE_UAV : 0u;
    return ffxApiGetResourceVK((void*)img, ffxApiGetImageResourceDescriptionVK(img, ci, extra), state);
}

// Record FSR. Inputs are in SHADER_READ_ONLY_OPTIMAL, the output in GENERAL. Caller holds g_t.
bool RecordFsr(VkCommandBuffer cb, const CmdState& cs, const ImageInfo& ci) {
    ffxDispatchDescUpscale dd{};
    dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    dd.commandList = (void*)cb;
    const uint32_t RD = FFX_API_RESOURCE_STATE_COMPUTE_READ;
    dd.color = FfxImage(cs.colorImage, ci.fmt, ci.w, ci.h, ci.usage, RD);
    dd.depth = FfxImage(g_dlss.depth32Image, VK_FORMAT_R32_SFLOAT, g_dlss.inW, g_dlss.inH,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, RD);
    dd.motionVectors = FfxImage(g_dlss.mvImage, VK_FORMAT_R16G16_SFLOAT, g_dlss.inW, g_dlss.inH,
                                VK_IMAGE_USAGE_SAMPLED_BIT, RD);
    dd.output = FfxImage(g_dlss.outImage, VK_FORMAT_R8G8B8A8_UNORM, g_dlss.outW, g_dlss.outH,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    // Same conventions as for DLSS: jitter in render pixels, motion = previous - current in pixels.
    dd.jitterOffset = {cs.jitterSet ? cs.jx * g_cfg.fsrJitterSignX : 0.f, cs.jitterSet ? cs.jy * g_cfg.fsrJitterSignY : 0.f};
    dd.motionVectorScale = {g_cfg.mvScaleX, g_cfg.mvScaleY};
    dd.renderSize = {ci.w, ci.h};
    dd.upscaleSize = {g_dlss.outW, g_dlss.outH};
    dd.enableSharpening = g_cfg.fsrSharpness > 0.f;  // FSR's own RCAS instead of our sharpening pass
    dd.sharpness = g_cfg.fsrSharpness;
    double now = NowMs();
    dd.frameTimeDelta = g_fsr.lastMs > 0 ? (float)std::min(std::max(now - g_fsr.lastMs, 1.0), 100.0) : 16.7f;
    g_fsr.lastMs = now;
    dd.preExposure = 1.f;
    dd.reset = g_dlss.resetNext;
    dd.cameraNear = g_dlss.camNear;
    dd.cameraFar = g_dlss.camFar;
    dd.cameraFovAngleVertical = g_dlss.camFovY;
    dd.viewSpaceToMetersFactor = 1.f;  // the game works in metres
    dd.flags = (g_cfg.fsrColorSrgb ? (uint32_t)FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB : 0u) |
               (g_cfg.fsrDebug >= 2 ? (uint32_t)FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW : 0u);
    ffxReturnCode_t r = g_fsr.dispatch(&g_fsr.ctx, &dd.header);
    if (r != FFX_API_RETURN_OK) {
        static int logged = 0;
        if (logged++ < 5) Log("[fsr] dispatch failed: %u (frame %llu)", (unsigned)r, (unsigned long long)g_frame);
        return false;
    }
    ++g_fsr.dispatches;
    return true;
}

void DestroyFsr(DeviceData* d) {
    if (g_fsr.ctx) {
        WaitIdle(d, "FSR context destroyed");
        g_fsr.destroy(&g_fsr.ctx, nullptr);
        g_fsr.ctx = nullptr;
    }
    g_fsr.inW = g_fsr.inH = g_fsr.outW = g_fsr.outH = 0;
    g_fsr.appPhysicalDevice = VK_NULL_HANDLE;
}

// ---------------------------------------------------------------------------------------------
// Performance measurement (perf=1), GPU side and the report
// ---------------------------------------------------------------------------------------------
// GPU timestamps around the work the layer adds to a frame (motion vectors, the upscaler, sharpening,
// the rest), and from the game's FSR 1 passes (EASU + RCAS, whose image the upscaler replaces) to
// the start of ours. A ring of kGpuSlots frames: a slot's results are read back, without waiting,
// just before it is reused; the GPU finished that frame long before.
constexpr uint32_t kGpuSlots = 8;
enum GpuMarkId { kGmGameFsr, kGmStart, kGmCameraMv, kGmMotion, kGmUpscaler, kGmSharpen, kGmEnd, kGmCount };
constexpr uint32_t kGpuParts = kGmEnd - kGmStart;  // the intervals between kGmStart .. kGmEnd
const char* const kGpuPartNames[kGpuParts] = {"camera motion", "object motion", "upscaler", "sharpening",
                                              "info box, debug view, barriers"};
struct GpuPerf {
    VkQueryPool pool = VK_NULL_HANDLE;
    bool failed = false;
    double msPerTick = 0.0;
    uint32_t slot = 0;
    uint32_t written[kGpuSlots] = {};       // marks written into each slot since its reset, one bit per mark
    uint64_t gameFsrFrame[kGpuSlots] = {};  // frame of the slot's kGmGameFsr mark ...
    uint64_t startFrame[kGpuSlots] = {};    // ... and of its kGmStart mark: same frame = usable interval
    // sums over the report window
    double partMs[kGpuParts] = {}, totalMs = 0, gameFsrMs = 0;
    uint64_t frames = 0, gameFsrFrames = 0;
} g_gpu;

// Creates the query pool on first use and resets all of it in this command buffer (which must be
// outside a render pass). Caller holds g_t.
bool GpuPerfEnsure(DeviceData* d, VkCommandBuffer cb) {
    if (!g_cfg.perf || g_gpu.failed) return false;
    if (g_gpu.pool) return true;
    g_gpu.failed = true;  // cleared on success
    VkPhysicalDeviceProperties props{};
    if (d->instance && d->instance->GetPhysicalDeviceProperties)
        d->instance->GetPhysicalDeviceProperties(d->physicalDevice, &props);
    if (!props.limits.timestampComputeAndGraphics || props.limits.timestampPeriod <= 0.f) {
        Log("[perf] this GPU can't time graphics work (no timestamps); no GPU timings");
        return false;
    }
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = kGpuSlots * kGmCount;
    if (d->CreateQueryPool(d->device, &qi, nullptr, &g_gpu.pool) != VK_SUCCESS) {
        g_gpu.pool = VK_NULL_HANDLE;
        Log("[perf] couldn't create the timestamp query pool; no GPU timings");
        return false;
    }
    d->CmdResetQueryPool(cb, g_gpu.pool, 0, qi.queryCount);
    g_gpu.msPerTick = props.limits.timestampPeriod * 1e-6;
    g_gpu.slot = 0;
    std::memset(g_gpu.written, 0, sizeof g_gpu.written);
    g_gpu.failed = false;
    Log("[perf] GPU timings ready (timestamp period %.3g ns)", props.limits.timestampPeriod);
    return true;
}

// A timestamp into the current slot, once per slot. Caller holds g_t.
void Checkpoint(DeviceData* d, VkCommandBuffer cb, uint32_t id);
void GpuMark(DeviceData* d, VkCommandBuffer cb, GpuMarkId m) {
    Checkpoint(d, cb, m);  // gpu_crash_info=1, whether or not perf=1
    if (!g_cfg.perf || !g_gpu.pool) return;
    uint32_t bit = 1u << m;
    if (g_gpu.written[g_gpu.slot] & bit) return;  // a query is written once between resets
    d->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_gpu.pool, g_gpu.slot * kGmCount + m);
    g_gpu.written[g_gpu.slot] |= bit;
    if (m == kGmGameFsr) g_gpu.gameFsrFrame[g_gpu.slot] = g_frame;
    if (m == kGmStart) g_gpu.startFrame[g_gpu.slot] = g_frame;
}

// End of the layer's GPU work for a frame (outside a render pass): read the next slot back, add it to
// the window, reset it and make it current. Caller holds g_t.
void GpuFrameEnd(DeviceData* d, VkCommandBuffer cb) {
    if (!g_cfg.perf || !g_gpu.pool) return;
    uint32_t next = (g_gpu.slot + 1) % kGpuSlots;
    uint32_t w = g_gpu.written[next];
    if (w) {
        uint64_t q[kGmCount][2] = {};  // value, availability
        d->GetQueryPoolResults(d->device, g_gpu.pool, next * kGmCount, kGmCount, sizeof q, q, sizeof q[0],
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        auto have = [&](int m) { return ((w >> m) & 1u) && q[m][1]; };
        auto ms = [&](int a, int b) { return (double)(int64_t)(q[b][0] - q[a][0]) * g_gpu.msPerTick; };
        bool all = true;
        for (int m = kGmStart; m <= kGmEnd; ++m) all = all && have(m);
        double total = all ? ms(kGmStart, kGmEnd) : -1.0;
        if (total >= 0.0 && total < 1000.0) {
            for (uint32_t i = 0; i < kGpuParts; ++i) g_gpu.partMs[i] += ms(kGmStart + i, kGmStart + i + 1);
            g_gpu.totalMs += total;
            ++g_gpu.frames;
            double game = have(kGmGameFsr) && g_gpu.gameFsrFrame[next] == g_gpu.startFrame[next]
                              ? ms(kGmGameFsr, kGmStart) : -1.0;
            if (game >= 0.0 && game < 1000.0) {
                g_gpu.gameFsrMs += game;
                ++g_gpu.gameFsrFrames;
            }
        }
    }
    d->CmdResetQueryPool(cb, g_gpu.pool, next * kGmCount, kGmCount);
    g_gpu.written[next] = 0;
    g_gpu.slot = next;
}

void DestroyGpuPerf(DeviceData* d) {
    if (g_gpu.pool) d->DestroyQueryPool(d->device, g_gpu.pool, nullptr);
    g_gpu = GpuPerf{};
}

// ---------------------------------------------------------------------------------------------
// GPU crash info (gpu_crash_info=1). A GPU crash ("device lost") gives the game nothing but an error
// code, and its crash dump only shows the CPU side. So checkpoints go into the command stream: one at
// the start of every game command buffer and one between each of the layer's passes (the same points
// as the perf timings). After a crash the driver says which checkpoint each queue last reached at the
// top and at the bottom of its pipeline, which tells whether the GPU stopped in one of our passes or in
// the game's work. VK_EXT_device_fault adds the driver's own description and the faulting address.
// ---------------------------------------------------------------------------------------------
enum CheckpointId { kCpGameCb = kGmCount, kCpBlit, kCpAfterBlit, kCpCount };
const char* const kCheckpointNames[kCpCount] = {
    "game: its FSR 1 pass",
    "TF3-DLSS: start; camera motion vectors next",
    "TF3-DLSS: camera motion done; object (vehicle) motion next",
    "TF3-DLSS: motion vectors done; upscaler (DLSS / FSR) next",
    "TF3-DLSS: upscaler done; sharpening next",
    "TF3-DLSS: sharpening done; info box / debug view next",
    "TF3-DLSS: done; the game's commands follow",
    "game: start of a command buffer",
    "game: its final blit, reading the upscaled image (TF3-DLSS swapped the blit's input)",
    "game: final blit done; the game's UI follows",
};
static_assert(kGmEnd + 1 == kCpGameCb, "a name per GpuMarkId, then the extra checkpoints");

void Checkpoint(DeviceData* d, VkCommandBuffer cb, uint32_t id) {
    if (d->checkpoints) d->CmdSetCheckpointNV(cb, kCheckpointNames[id]);
}

const char* CheckpointName(const void* marker) {
    for (const char* n : kCheckpointNames)
        if (marker == n) return n;
    return "(not one of ours)";
}

std::mutex g_queueLock;
std::vector<VkQueue> g_queues;  // every queue the game submitted to, for the checkpoint report
std::atomic<bool> g_deviceLostReported{false};

void NoteQueue(VkQueue q) {
    thread_local VkQueue last = VK_NULL_HANDLE;
    if (q == last) return;
    last = q;
    std::lock_guard<std::mutex> lk(g_queueLock);
    if (std::find(g_queues.begin(), g_queues.end(), q) == g_queues.end()) g_queues.push_back(q);
}

const char* StageName(VkPipelineStageFlagBits s) {
    switch (s) {
        case VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: return "top of pipe (started)";
        case VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: return "bottom of pipe (finished)";
        default: return "other stage";
    }
}

const char* FaultAddressType(VkDeviceFaultAddressTypeEXT t) {
    switch (t) {
        case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "none";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "read of an invalid address";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "write to an invalid address";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "execute at an invalid address";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "instruction pointer (unknown)";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "instruction pointer (invalid)";
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "instruction pointer (fault)";
        default: return "?";
    }
}

// Once, the first time any call returns VK_ERROR_DEVICE_LOST. Doesn't take g_t: another thread may
// hold it while waiting on the dead GPU.
void ReportDeviceLost(DeviceData* d, const char* where) {
    if (!d || g_deviceLostReported.exchange(true)) return;
    Log("[gpu-crash] the GPU stopped (VK_ERROR_DEVICE_LOST, first seen by %s) around frame %llu", where,
        (unsigned long long)g_hot.frame.load());
    if (d->checkpoints) {
        std::vector<VkQueue> queues;
        {
            std::lock_guard<std::mutex> lk(g_queueLock);
            queues = g_queues;
        }
        for (VkQueue q : queues) {
            uint32_t n = 0;
            d->GetQueueCheckpointDataNV(q, &n, nullptr);
            std::vector<VkCheckpointDataNV> cps(n, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
            if (n) d->GetQueueCheckpointDataNV(q, &n, cps.data());
            if (!n) Log("[gpu-crash] queue %s: no checkpoints reached", H(q).c_str());
            for (uint32_t i = 0; i < n; ++i)
                Log("[gpu-crash] queue %s: last checkpoint at %s: %s", H(q).c_str(), StageName(cps[i].stage),
                    CheckpointName(cps[i].pCheckpointMarker));
        }
        Log("[gpu-crash] (if a queue's top and bottom of pipe name two different TF3-DLSS steps, the GPU stopped "
            "in the mod's work between them; if both say the game's, it stopped in the game's work)");
        Log("[gpu-crash] the last frames (oldest first):");
        uint64_t now = g_hot.frame.load();
        for (uint64_t f = now >= kFrameNotes ? now - kFrameNotes + 1 : 0; f <= now; ++f) {
            const FrameNote& n = g_frameNotes[f % kFrameNotes];
            if (n.frame != f) continue;
            Log("[gpu-crash]   frame %llu: upscaled %s, final blit swapped %s, frame generation inputs %s, %u submits "
                "(%u command buffers)",
                (unsigned long long)f, n.upscaled ? "yes" : "no", n.swapped ? "yes" : "no", n.fgInputs ? "yes" : "no",
                n.submits, n.cbs);
        }
    } else
        Log("[gpu-crash] no checkpoints (turn them on with gpu_crash_info=1 and restart)");
    if (d->deviceFault) {
        VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
        if (d->GetDeviceFaultInfoEXT(d->device, &counts, nullptr) != VK_SUCCESS && counts.addressInfoCount == 0 &&
            counts.vendorInfoCount == 0) {
            Log("[gpu-crash] the driver has no fault details");
            return;
        }
        std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
        VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
        info.pAddressInfos = addrs.empty() ? nullptr : addrs.data();
        info.pVendorInfos = vendor.empty() ? nullptr : vendor.data();
        counts.vendorBinarySize = 0;  // not the binary dump
        VkResult r = d->GetDeviceFaultInfoEXT(d->device, &counts, &info);
        Log("[gpu-crash] driver's fault report (%d): %s", (int)r, info.description);
        for (uint32_t i = 0; i < counts.addressInfoCount && i < addrs.size(); ++i)
            Log("[gpu-crash]   %s at 0x%llx (within 0x%llx)", FaultAddressType(addrs[i].addressType),
                (unsigned long long)addrs[i].reportedAddress, (unsigned long long)addrs[i].addressPrecision);
        for (uint32_t i = 0; i < counts.vendorInfoCount && i < vendor.size(); ++i)
            Log("[gpu-crash]   %s (code 0x%llx, data 0x%llx)", vendor[i].description,
                (unsigned long long)vendor[i].vendorFaultCode, (unsigned long long)vendor[i].vendorFaultData);
    }
}

VkResult CheckLost(DeviceData* d, VkResult r, const char* where) {
    if (r == VK_ERROR_DEVICE_LOST) ReportDeviceLost(d, where);
    return r;
}

// The report window: frame times (present to present) and the counters above, logged every
// perf_seconds and summed up in the info box.
struct PerfWindow {
    bool running = false;
    double startMs = 0, lastMs = 0;
    uint64_t startTsc = 0;
    std::vector<float> frameMs;
    double scopeTicks = 0;     // what one PerfScope costs, roughly (PerfScopeTicks)
    std::string overlayLine;   // for the info box
} g_pw;

// Rough cost of one measurement (two counter readings and two atomic adds), so the report can say
// how much the measuring itself adds.
double PerfScopeTicks() {
    std::atomic<uint64_t> a{0}, b{0};
    const int n = 4096;
    uint64_t t0 = __rdtsc();
    for (int i = 0; i < n; ++i) {
        uint64_t t = __rdtsc();
        a.fetch_add(__rdtsc() - t, std::memory_order_relaxed);
        b.fetch_add(1, std::memory_order_relaxed);
    }
    return (double)(__rdtsc() - t0) / n;
}

void PerfReset() {
    for (int c = 0; c < kPerfCount; ++c) {
        g_perf.ticks[c].store(0, std::memory_order_relaxed);
        g_perf.calls[c].store(0, std::memory_order_relaxed);
    }
    g_perf.lockWaits.store(0, std::memory_order_relaxed);
    g_perf.lockWaitTicks.store(0, std::memory_order_relaxed);
    for (double& m : g_gpu.partMs) m = 0.0;
    g_gpu.totalMs = g_gpu.gameFsrMs = 0.0;
    g_gpu.frames = g_gpu.gameFsrFrames = 0;
}

// Once per presented frame. Caller holds g_t.
void PerfPresent() {
    if (!g_cfg.perf) {
        if (g_pw.running) Log("[perf] measuring stopped");
        g_pw = PerfWindow{};
        return;
    }
    double now = NowMs();
    uint64_t tsc = __rdtsc();
    if (!g_pw.running) {
        PerfReset();
        g_pw = PerfWindow{};
        g_pw.running = true;
        g_pw.startMs = g_pw.lastMs = now;
        g_pw.startTsc = tsc;
        g_pw.scopeTicks = PerfScopeTicks();
        g_pw.overlayLine = "PERF: MEASURING...";
        Log("[perf] measuring the layer's cost: a report every %g s (perf_seconds)", g_cfg.perfSeconds);
        return;
    }
    g_pw.frameMs.push_back((float)(now - g_pw.lastMs));
    g_pw.lastMs = now;
    double winMs = now - g_pw.startMs;
    if (winMs < g_cfg.perfSeconds * 1000.0 || g_pw.frameMs.empty() || tsc <= g_pw.startTsc) return;

    double tpm = (double)(tsc - g_pw.startTsc) / winMs;  // counter ticks per millisecond
    double n = (double)g_pw.frameMs.size();
    std::vector<float> sorted = g_pw.frameMs;
    std::sort(sorted.begin(), sorted.end());
    float p99 = sorted[(size_t)(0.99 * (double)(sorted.size() - 1))];
    double avg = winMs / n;
    bool running = g_dlss.enabled && g_lastDlssFrame != UINT64_MAX && g_lastDlssFrame + 1 >= g_frame;
    char up[96];
    if (!running) std::snprintf(up, sizeof up, "upscaler not running (the game's FSR 1)");
    else if (g_dlss.backend == Backend::Dlss && g_cfg.preset > 0)
        std::snprintf(up, sizeof up, "DLSS preset %c %ux%u -> %ux%u", 'A' + g_cfg.preset - 1, g_dlss.inW, g_dlss.inH,
                      g_dlss.outW, g_dlss.outH);
    else std::snprintf(up, sizeof up, "%s %ux%u -> %ux%u", BackendName(g_dlss.backend), g_dlss.inW, g_dlss.inH,
                       g_dlss.outW, g_dlss.outH);
    Log("[perf] %.1f s, %.0f frames: %.2f ms per frame (%.1f fps), slowest 1%%: %.2f ms | %s | skip_game_fsr=%d",
        winMs / 1000.0, n, avg, 1000.0 / avg, p99, up, g_cfg.skipGameFsr);

    double cpuMs = 0.0, scopes = 0.0;
    std::string parts;
    for (int c = 0; c < kPerfCount; ++c) {
        uint64_t t = g_perf.ticks[c].load(std::memory_order_relaxed), k = g_perf.calls[c].load(std::memory_order_relaxed);
        if (!k) continue;
        double ms = (double)t / tpm / n;
        cpuMs += ms;
        scopes += (double)k;
        char b[96];
        std::snprintf(b, sizeof b, "%s%s %.3f (%.0f calls)", parts.empty() ? "" : ", ", kPerfNames[c], ms, (double)k / n);
        parts += b;
    }
    Log("[perf]   layer CPU: %.3f ms per frame (%.1f%% of the frame): %s", cpuMs, 100.0 * cpuMs / avg,
        parts.empty() ? "nothing measured" : parts.c_str());
    uint64_t waits = g_perf.lockWaits.load(std::memory_order_relaxed);
    Log("[perf]   measuring itself adds about %.3f ms per frame; game threads waited for the layer's lock %.0f times "
        "per frame, %.3f ms in all",
        g_pw.scopeTicks * scopes / tpm / n, (double)waits / n,
        (double)g_perf.lockWaitTicks.load(std::memory_order_relaxed) / tpm / n);
    double gpuMs = g_gpu.frames ? g_gpu.totalMs / (double)g_gpu.frames : 0.0;
    double upMs = g_gpu.frames ? g_gpu.partMs[kGmMotion - kGmStart] / (double)g_gpu.frames : 0.0;
    if (g_gpu.frames) {
        std::string gp;
        for (uint32_t i = 0; i < kGpuParts; ++i) {
            char b[96];
            std::snprintf(b, sizeof b, "%s%s %.3f", i ? ", " : "", kGpuPartNames[i], g_gpu.partMs[i] / (double)g_gpu.frames);
            gp += b;
        }
        char game[96] = "not measured";
        if (g_gpu.gameFsrFrames)
            std::snprintf(game, sizeof game, "%.3f ms", g_gpu.gameFsrMs / (double)g_gpu.gameFsrFrames);
        Log("[perf]   GPU: the layer's passes %.3f ms per frame (%s); the game's FSR 1 passes before them %s",
            gpuMs, gp.c_str(), game);
    } else
        Log("[perf]   GPU: %s", g_gpu.failed ? "no timings on this GPU" : "nothing measured (no upscaler ran)");
    char ov[96];
    if (g_gpu.frames)
        std::snprintf(ov, sizeof ov, "LAYER CPU %.2f MS  GPU %.2f MS  %s %.2f", cpuMs, gpuMs,
                      g_dlss.backend == Backend::Fsr ? "FSR" : "DLSS", upMs);
    else std::snprintf(ov, sizeof ov, "LAYER CPU %.2f MS  GPU -", cpuMs);
    g_pw.overlayLine = ov;

    PerfReset();
    g_pw.startMs = now;
    g_pw.startTsc = tsc;
    g_pw.frameMs.clear();
}

// ---------------------------------------------------------------------------------------------
// On-screen info box (overlay=1, or Ctrl+Shift+O with debug_keys=1)
// ---------------------------------------------------------------------------------------------
// A few lines of text drawn into the upscaled image by overlay.comp, so settings can be compared
// while tuning them with the hotkeys. Only shown while an upscaler runs (it draws into our output).
const uint32_t kOvSpirv[] = {
#include "overlay.spv.inc"
};
constexpr uint32_t kOvLines = 7, kOvCols = 44;    // at most; the 7th line is perf=1's
constexpr uint32_t kOvFontWords = 128;           // 64 glyphs (ASCII 32..95) x 2 words
constexpr uint32_t kOvSlotWords = 128;           // text of one frame: kOvLines x kOvCols bytes, rounded up
constexpr uint32_t kOvSlots = 8;                 // frames in flight never reach this
static_assert(kOvLines * kOvCols <= kOvSlotWords * 4, "overlay text must fit a slot");
struct OvPush {
    int32_t origin[2], size[2];
    int32_t scale, lines, cols, textBase;
};

// 5x7 font: 7 rows of 5 pixels per character, top row first, separated by '|'. Characters not
// listed draw blank; lower case is drawn as upper case.
struct Glyph {
    char c;
    const char* rows;
};
const Glyph kFont[] = {
    {'0', ".###.|#...#|#..##|#.#.#|##..#|#...#|.###."}, {'1', "..#..|.##..|..#..|..#..|..#..|..#..|.###."},
    {'2', ".###.|#...#|....#|...#.|..#..|.#...|#####"}, {'3', "#####|...#.|..#..|...#.|....#|#...#|.###."},
    {'4', "...#.|..##.|.#.#.|#..#.|#####|...#.|...#."}, {'5', "#####|#....|####.|....#|....#|#...#|.###."},
    {'6', "..##.|.#...|#....|####.|#...#|#...#|.###."}, {'7', "#####|....#|...#.|..#..|.#...|.#...|.#..."},
    {'8', ".###.|#...#|#...#|.###.|#...#|#...#|.###."}, {'9', ".###.|#...#|#...#|.####|....#|...#.|.##.."},
    {'A', ".###.|#...#|#...#|#####|#...#|#...#|#...#"}, {'B', "####.|#...#|#...#|####.|#...#|#...#|####."},
    {'C', ".###.|#...#|#....|#....|#....|#...#|.###."}, {'D', "###..|#..#.|#...#|#...#|#...#|#..#.|###.."},
    {'E', "#####|#....|#....|####.|#....|#....|#####"}, {'F', "#####|#....|#....|####.|#....|#....|#...."},
    {'G', ".###.|#...#|#....|#.###|#...#|#...#|.####"}, {'H', "#...#|#...#|#...#|#####|#...#|#...#|#...#"},
    {'I', ".###.|..#..|..#..|..#..|..#..|..#..|.###."}, {'J', "..###|...#.|...#.|...#.|...#.|#..#.|.##.."},
    {'K', "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#"}, {'L', "#....|#....|#....|#....|#....|#....|#####"},
    {'M', "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#"}, {'N', "#...#|#...#|##..#|#.#.#|#..##|#...#|#...#"},
    {'O', ".###.|#...#|#...#|#...#|#...#|#...#|.###."}, {'P', "####.|#...#|#...#|####.|#....|#....|#...."},
    {'Q', ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#"}, {'R', "####.|#...#|#...#|####.|#.#..|#..#.|#...#"},
    {'S', ".####|#....|#....|.###.|....#|....#|####."}, {'T', "#####|..#..|..#..|..#..|..#..|..#..|..#.."},
    {'U', "#...#|#...#|#...#|#...#|#...#|#...#|.###."}, {'V', "#...#|#...#|#...#|#...#|#...#|.#.#.|..#.."},
    {'W', "#...#|#...#|#...#|#.#.#|#.#.#|#.#.#|.#.#."}, {'X', "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#"},
    {'Y', "#...#|#...#|.#.#.|..#..|..#..|..#..|..#.."}, {'Z', "#####|....#|...#.|..#..|.#...|#....|#####"},
    {'.', ".....|.....|.....|.....|.....|.##..|.##.."}, {',', ".....|.....|.....|.....|.##..|..#..|.#..."},
    {':', ".....|.##..|.##..|.....|.##..|.##..|....."}, {'-', ".....|.....|.....|#####|.....|.....|....."},
    {'+', ".....|..#..|..#..|#####|..#..|..#..|....."}, {'(', "...#.|..#..|.#...|.#...|.#...|..#..|...#."},
    {')', ".#...|..#..|...#.|...#.|...#.|..#..|.#..."}, {'[', ".###.|.#...|.#...|.#...|.#...|.#...|.###."},
    {']', ".###.|...#.|...#.|...#.|...#.|...#.|.###."}, {'/', ".....|....#|...#.|..#..|.#...|#....|....."},
    {'>', ".#...|..#..|...#.|....#|...#.|..#..|.#..."}, {'%', "##...|##..#|...#.|..#..|.#...|#..##|...##"},
    {'=', ".....|.....|#####|.....|#####|.....|....."}, {'!', "..#..|..#..|..#..|..#..|..#..|.....|..#.."},
    {'?', ".###.|#...#|....#|...#.|..#..|.....|..#.."},
};

// Packs kFont for overlay.comp: glyph g = ASCII 32 + g, rows 0-3 in word 2g, rows 4-6 in word 2g+1,
// bit row * 5 + (4 - column).
void PackFont(uint32_t* words) {
    std::memset(words, 0, kOvFontWords * 4);
    for (const Glyph& g : kFont) {
        std::string rows;
        for (const char* r = g.rows; *r; ++r)
            if (*r == '#' || *r == '.') rows += *r;  // '|' and other separators are only for reading
        if (rows.size() != 35) {
            Log("[overlay] font: glyph '%c' has %zu pixels, not 35; drawn blank", g.c, rows.size());
            continue;
        }
        uint32_t idx = (uint32_t)(g.c - 32);
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col < 5; ++col)
                if (rows[row * 5 + col] == '#')
                    words[idx * 2 + (row < 4 ? 0 : 1)] |= 1u << ((row < 4 ? row : row - 4) * 5 + (4 - col));
    }
}

bool EnsureOverlay(DeviceData* d) {
    if (g_dlss.ovFailed) return false;
    if (!g_dlss.ovPipeline) {
        g_dlss.ovFailed = true;  // cleared on success
        VkDescriptorSetLayoutBinding b[2] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.ovSetLayout) != VK_SUCCESS) return false;
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(OvPush)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_dlss.ovSetLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.ovPipeLayout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof kOvSpirv;
        si.pCode = kOvSpirv;
        VkShaderModule mod;
        if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_dlss.ovPipeLayout;
        VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_dlss.ovPipeline);
        d->DestroyShaderModule(d->device, mod, nullptr);
        if (r != VK_SUCCESS) return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = sizes;
        if (d->CreateDescriptorPool(d->device, &pi, nullptr, &g_dlss.ovPool) != VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = g_dlss.ovPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &g_dlss.ovSetLayout;
        if (d->AllocateDescriptorSets(d->device, &ai, &g_dlss.ovSet) != VK_SUCCESS) return false;
        VkDeviceSize size = (kOvFontWords + kOvSlots * kOvSlotWords) * 4;
        if (!CreateBuffer(d, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_dlss.ovBuffer,
                          &g_dlss.ovPtr))
            return false;
        PackFont(reinterpret_cast<uint32_t*>(g_dlss.ovPtr));
        VkDescriptorBufferInfo bi{g_dlss.ovBuffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_dlss.ovSet, 1, 0, 1,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi, nullptr};
        d->UpdateDescriptorSets(d->device, 1, &w, 0, nullptr);
        g_dlss.ovFailed = false;
        Log("[overlay] info box ready");
    }
    if (g_dlss.ovBoundOut != g_dlss.outView) {  // output image recreated (size change)
        if (g_dlss.ovSetUsed) WaitIdle(d, "info box: new output image");
        VkDescriptorImageInfo img{VK_NULL_HANDLE, g_dlss.outView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_dlss.ovSet, 0, 0, 1,
                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img, nullptr, nullptr};
        d->UpdateDescriptorSets(d->device, 1, &w, 0, nullptr);
        g_dlss.ovBoundOut = g_dlss.outView;
    }
    return true;
}

// The info box's lines for this frame.
std::vector<std::string> OverlayLines(Backend backend, const CmdState& cs, uint32_t inW, uint32_t inH) {
    char b[kOvLines][96];
    bool fsr = backend == Backend::Fsr;
    if (fsr) std::snprintf(b[0], sizeof b[0], TF3_DLSS_NAME " " TF3_DLSS_VERSION "  FSR 3.1");
    else if (g_cfg.preset > 0)
        std::snprintf(b[0], sizeof b[0], TF3_DLSS_NAME " " TF3_DLSS_VERSION "  DLSS, PRESET %c", 'A' + g_cfg.preset - 1);
    else std::snprintf(b[0], sizeof b[0], TF3_DLSS_NAME " " TF3_DLSS_VERSION "  DLSS, PRESET AUTO");
    std::snprintf(b[1], sizeof b[1], "%ux%u -> %ux%u (%d%%)", inW, inH, g_dlss.outW, g_dlss.outH,
                  g_dlss.outW ? (int)std::lround(100.0 * inW / g_dlss.outW) : 0);
    std::snprintf(b[2], sizeof b[2], "SHARPNESS %.1f         [CTRL+SHIFT+UP/DOWN]",
                  fsr ? g_cfg.fsrSharpness : g_cfg.sharpness);
    float sx = fsr ? g_cfg.fsrJitterSignX : g_cfg.jitterSignX, sy = fsr ? g_cfg.fsrJitterSignY : g_cfg.jitterSignY;
    if (cs.jitterSet)
        std::snprintf(b[3], sizeof b[3], "JITTER %u/%u, SIGN X%+.0f Y%+.0f   [K, J]", cs.jitterIdx + 1,
                      cs.jitterPhases, sx, sy);
    else std::snprintf(b[3], sizeof b[3], "JITTER OFF, SIGN X%+.0f Y%+.0f       [K, J]", sx, sy);
    std::snprintf(b[4], sizeof b[4], "MOTION %s",
                  !g_cfg.motionVectors ? "OFF                     [M]"
                  : g_cfg.objectMotion ? "CAMERA + OBJECTS        [M]"
                                       : "CAMERA ONLY             [M]");
    std::snprintf(b[5], sizeof b[5], "FPS %.0f (%.1f MS)  [U]SWITCH [D]OFF [O]HIDE", g_fps,
                  g_fps > 0.f ? 1000.f / g_fps : 0.f);
    std::snprintf(b[6], sizeof b[6], "%s", g_pw.overlayLine.c_str());
    return std::vector<std::string>(std::begin(b), std::begin(b) + (g_cfg.perf ? 7 : 6));
}

// Draws the info box into outImage (in GENERAL, after the upscaler and sharpening).
void RecordOverlay(DeviceData* d, VkCommandBuffer cb, Backend backend, const CmdState& cs, uint32_t inW,
                   uint32_t inH) {
    if (!g_cfg.overlay || !EnsureOverlay(d)) return;
    uint32_t slot = (uint32_t)(g_dlss.ovCounter++ % kOvSlots);
    uint32_t base = kOvFontWords + slot * kOvSlotWords;
    char* text = g_dlss.ovPtr + base * 4;
    std::memset(text, ' ', kOvSlotWords * 4);
    std::vector<std::string> lines = OverlayLines(backend, cs, inW, inH);
    uint32_t nLines = (uint32_t)std::min<size_t>(lines.size(), kOvLines);
    for (uint32_t l = 0; l < nLines; ++l)
        for (uint32_t c = 0; c < kOvCols && c < lines[l].size(); ++c)
            text[l * kOvCols + c] = (char)std::toupper((unsigned char)lines[l][c]);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.image = g_dlss.outImage;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                          0, nullptr, 1, &b);
    int32_t scale = std::max<int32_t>(1, (int32_t)g_dlss.outH / 720);  // 3 at 4K, 2 at 1440p
    uint32_t w = (kOvCols * 6 + 3) * scale, h = (nLines * 9 + 3) * scale;
    // overlay_x / overlay_y: position in percent of the screen, kept fully on screen
    int32_t x = (int32_t)std::lround(g_cfg.overlayX / 100.0 * g_dlss.outW);
    int32_t y = (int32_t)std::lround(g_cfg.overlayY / 100.0 * g_dlss.outH);
    x = std::max(0, std::min(x, (int32_t)g_dlss.outW - (int32_t)w));
    y = std::max(0, std::min(y, (int32_t)g_dlss.outH - (int32_t)h));
    OvPush pc{{x, y}, {(int32_t)g_dlss.outW, (int32_t)g_dlss.outH}, scale, (int32_t)nLines, (int32_t)kOvCols,
              (int32_t)base};
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.ovPipeline);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.ovPipeLayout, 0, 1, &g_dlss.ovSet, 0, nullptr);
    d->CmdPushConstants(cb, g_dlss.ovPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    d->CmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                          0, nullptr, 1, &b);
    g_dlss.ovSetUsed = true;
}

// ---------------------------------------------------------------------------------------------
// Test upscaler (TestUpscaler): bilinear resize of the input colour into outImage
// ---------------------------------------------------------------------------------------------
const uint32_t kTstSpirv[] = {
#include "test_upscale.spv.inc"
};
constexpr uint32_t kTstSets = 8;

bool EnsureTestUpscale(DeviceData* d) {
    if (g_dlss.tstFailed) return false;
    if (!g_dlss.tstPipeline) {
        g_dlss.tstFailed = true;  // cleared on success
        VkDescriptorSetLayoutBinding b[2] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.tstSetLayout) != VK_SUCCESS) return false;
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_dlss.tstSetLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pr;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.tstPipeLayout) != VK_SUCCESS) return false;
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = sizeof kTstSpirv;
        si.pCode = kTstSpirv;
        VkShaderModule mod;
        if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = g_dlss.tstPipeLayout;
        VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_dlss.tstPipeline);
        d->DestroyShaderModule(d->device, mod, nullptr);
        if (r != VK_SUCCESS) return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kTstSets},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kTstSets}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = kTstSets;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = sizes;
        if (CreatePool(d, &pi, &g_dlss.tstPool) != VK_SUCCESS) return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_LINEAR;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d->CreateSampler(d->device, &smp, nullptr, &g_dlss.tstSampler) != VK_SUCCESS) return false;
        g_dlss.tstFailed = false;
        Log("[test] test upscaler ready (TF3_DLSS_TEST_UPSCALER=1)");
    }
    if (g_dlss.tstBoundOut != g_dlss.outView) {  // output image recreated: the sets point at the old one
        RenewPool(d, g_dlss.tstPool);
        g_dlss.tstSets.clear();
        g_dlss.tstSetUsed = false;
        g_dlss.tstBoundOut = g_dlss.outView;
    }
    return true;
}

// Input colour in SHADER_READ_ONLY_OPTIMAL, outImage in GENERAL. Caller holds g_t.
bool RecordTestUpscale(DeviceData* d, VkCommandBuffer cb, const CmdState& cs) {
    if (!EnsureTestUpscale(d)) return false;
    bool isNew = false;
    VkDescriptorSet set = CachedSetRaw(d, g_dlss.tstSets, cs.colorView, g_dlss.tstPool, g_dlss.tstSetLayout,
                                       g_dlss.tstSetUsed, isNew);
    if (!set) return false;
    if (isNew) {
        VkDescriptorImageInfo src{g_dlss.tstSampler, cs.colorView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dst{VK_NULL_HANDLE, g_dlss.outView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2] = {};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                &src, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dst,
                nullptr, nullptr};
        d->UpdateDescriptorSets(d->device, 2, w, 0, nullptr);
    }
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.image = g_dlss.outImage;
    b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                          0, nullptr, 1, &b);
    int32_t size[2] = {(int32_t)g_dlss.outW, (int32_t)g_dlss.outH};
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.tstPipeline);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.tstPipeLayout, 0, 1, &set, 0, nullptr);
    d->CmdPushConstants(cb, g_dlss.tstPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof size, size);
    d->CmdDispatch(cb, (g_dlss.outW + 7) / 8, (g_dlss.outH + 7) / 8, 1);
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                          0, nullptr, 1, &b);
    g_dlss.tstSetUsed = true;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Which upscaler runs
// ---------------------------------------------------------------------------------------------
UpscalerPref ActivePref() {
    if (g_cfg.upscaler == UpscalerPref::Off) return UpscalerPref::Off;  // Ctrl+Shift+U can't override "off"
    if (g_dlss.override_ == (int)Backend::Dlss) return UpscalerPref::Dlss;
    if (g_dlss.override_ == (int)Backend::Fsr) return UpscalerPref::Fsr;
    return g_cfg.upscaler;
}

// Why nothing runs, for the log and TF3-DLSS-DID-NOT-START.txt.
std::string NoUpscalerReason() {
    UpscalerPref p = ActivePref();
    if (p == UpscalerPref::Off) return "upscaler=off in tf3_dlss.cfg";
    if (p == UpscalerPref::Dlss) return "upscaler=dlss, but " + g_dlss.why;
    if (p == UpscalerPref::Fsr) return "upscaler=fsr, but " + g_fsr.why;
    return "DLSS: " + g_dlss.why + "; FSR: " + g_fsr.why;
}

// Picks the upscaler for this frame from the setting and what works. Caller holds g_t.
Backend ChooseBackend() {
    UpscalerPref p = ActivePref();
    bool dlssOk = g_dlss.ngxReady && !g_dlss.failed;
    auto fsrOk = [] { return !g_fsr.failed && FsrLoad(); };
    Backend b = Backend::None;
    if (TestUpscaler()) p = p == UpscalerPref::Off ? p : UpscalerPref::Auto;
    switch (p) {
        case UpscalerPref::Auto: b = TestUpscaler() ? Backend::Test : dlssOk ? Backend::Dlss : fsrOk() ? Backend::Fsr : Backend::None; break;
        case UpscalerPref::Dlss: b = dlssOk ? Backend::Dlss : Backend::None; break;
        case UpscalerPref::Fsr: b = fsrOk() ? Backend::Fsr : Backend::None; break;
        case UpscalerPref::Off: break;
    }
    if (b != g_dlss.backend) {
        if (b == Backend::None) Log("[upscale] no upscaler running: %s", NoUpscalerReason().c_str());
        else Log("[upscale] using %s (upscaler=%s%s)", BackendName(b), PrefName(g_cfg.upscaler),
                 g_dlss.override_ >= 0 ? ", switched with Ctrl+Shift+U" : "");
        g_dlss.backend = b;
        g_dlss.resetNext = true;
    }
    return b;
}

// True if an upscaler is expected to run (decides the texture LOD bias at sampler creation).
bool UpscalerExpected() {
    if (!g_cfg.enabled) return false;
    UpscalerPref p = g_cfg.upscaler;
    if (p == UpscalerPref::Off) return false;
    if (p != UpscalerPref::Fsr && g_dlss.ngxReady && !g_dlss.failed) return true;
    return p != UpscalerPref::Dlss && !g_fsr.failed && FsrLoad();
}

void RestoreGameState(DeviceData* d, VkCommandBuffer cb, CmdState& cs) {
    cs.contourBound = false;  // the game's own sets are bound again below
    if (cs.pipeline) d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, cs.pipeline);
    for (uint32_t i = 0; i < 16; ++i)
        if (cs.vb[i].first) d->CmdBindVertexBuffers(cb, i, 1, &cs.vb[i].first, &cs.vb[i].second);
    if (cs.ib) d->CmdBindIndexBuffer(cb, cs.ib, cs.ibOff, cs.ibType);
    if (cs.hasCurVp) d->CmdSetViewport(cb, 0, 1, &cs.curVp);
    if (cs.hasScissor) d->CmdSetScissor(cb, 0, 1, &cs.scissor);
    for (uint32_t i = 0; i < cs.sets.size(); ++i) {
        const BoundSet& bs = cs.sets[i];
        if (!bs.set || !bs.layout) continue;
        d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bs.layout, i, 1, &bs.set,
                                 (uint32_t)bs.dynOffsets.size(), bs.dynOffsets.data());
    }
}

// Record the upscaler (DLSS or FSR) into the game's command buffer, outside any render pass.
// Caller holds g_t.
bool CopyIntoGameOutput(DeviceData* d, VkCommandBuffer cb, CmdState& cs);
void RecordUpscale(DeviceData* d, VkCommandBuffer cb, CmdState& cs) {
    if (!g_dlss.enabled) return;
    // A camera window (vehicle, station view) runs the same tonemap -> EASU -> RCAS chain at its own size. It
    // keeps the game's FSR: the DLSS feature, its history and the motion vectors belong to the main view.
    if (g_dlss.sceneDepth && cs.colorImage && cs.depthImage && cs.depthImage != g_dlss.sceneDepth) {
        static std::set<VkImage> seen;
        if (seen.size() < 32 && seen.insert(cs.depthImage).second) {
            const ImageInfo& wc = g_images[cs.colorImage];
            const ImageInfo& wd = g_images[cs.depthImage];
            Log("[window] frame %llu: camera window %ux%u (depth %s %ux%u%s) keeps the game's upscaler",
                (unsigned long long)g_frame, wc.w, wc.h, H(cs.depthImage).c_str(), wd.w, wd.h,
                wd.samples > 1 ? ", multisampled" : "");
        }
        return;
    }
    if (cs.dlssDone) return;
    Backend backend = ChooseBackend();
    if (backend == Backend::None) return;
    bool verbose = LogFrame(g_frame);
    if (!cs.colorImage || !cs.depthImage || !g_swapExtent.width) {
        if (verbose)
            Log("[dlss] frame %llu: missing input (color=%s depth=%s swap=%ux%u)", (unsigned long long)g_frame,
                H(cs.colorImage).c_str(), H(cs.depthImage).c_str(), g_swapExtent.width, g_swapExtent.height);
        return;
    }
    const ImageInfo& ci = g_images[cs.colorImage];
    const ImageInfo& di = g_images[cs.depthImage];
    if (!(di.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
        if (verbose) Log("[dlss] depth image lacks SAMPLED usage; skipping");
        return;
    }
    // This frame's copy of the scene depth (DepthSnapshot), else the game's depth buffer as it is now.
    const bool snap = g_cfg.depthSnapshot && g_dlss.snapView && g_dlss.snapSrc == g_dlss.sceneDepth &&
                      g_dlss.snapFrame != UINT64_MAX && g_dlss.snapFrame + 1 >= g_frame && g_dlss.snapW == ci.w &&
                      g_dlss.snapH == ci.h;
    if (!snap && di.samples > VK_SAMPLE_COUNT_1_BIT) {  // only the depth copy can read a multisampled depth buffer
        static int logged = 0;
        if (logged++ < 3)
            Log("[depth] frame %llu: the game's depth buffer is multisampled (%dx MSAA) and there is no copy of it this "
                "frame; not upscaling", (unsigned long long)g_frame, (int)di.samples);
        return;
    }
    if (g_cfg.depthSnapshot && !snap && verbose)
        Log("[depth] frame %llu: no depth copy this frame (copy of %s on frame %lld); reading the game's depth",
            (unsigned long long)g_frame, H(g_dlss.snapSrc).c_str(),
            g_dlss.snapFrame == UINT64_MAX ? -1LL : (long long)g_dlss.snapFrame);
    if (snap && !g_dlss.snapUsedLogged) {
        g_dlss.snapUsedLogged = true;
        Log("[depth] frame %llu: motion vectors and DLSS use the depth copy", (unsigned long long)g_frame);
    }
    VkImageLayout colorLayout = CurrentLayout(cs, cs.colorImage);
    // with the copy, the game's depth isn't touched here: treat it as already read-only
    VkImageLayout depthLayout =
        snap ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : CurrentLayout(cs, cs.depthImage);
    if (colorLayout == VK_IMAGE_LAYOUT_MAX_ENUM || depthLayout == VK_IMAGE_LAYOUT_MAX_ENUM) {
        if (verbose) Log("[dlss] frame %llu: unknown input layout (color %d, depth %d); skipping",
                         (unsigned long long)g_frame, (int)colorLayout, (int)depthLayout);
        return;
    }
    if (!EnsureImages(d, ci.w, ci.h, g_swapExtent.width, g_swapExtent.height)) return;
    if (backend == Backend::Dlss && !EnsureDlssFeature(d, cb)) return;  // auto mode moves on to FSR next frame
    if (backend == Backend::Fsr && (!g_dlss.mvReady || !FsrEnsure(d))) {
        if (!g_dlss.mvReady && verbose) Log("[fsr] the motion-vector pass isn't available; FSR needs it");
        return;
    }
    VkImageView depthView = snap ? g_dlss.snapView : DepthView(d, cs.depthImage);
    if (!depthView) return;

    VkImageAspectFlags depthAspects =
        VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(di.fmt) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    GpuPerfEnsure(d, cb);  // perf=1: GPU timings
    GpuMark(d, cb, kGmStart);

    // inputs -> read-only, output -> general
    if (colorLayout != RO) Barrier(d, cb, cs.colorImage, VK_IMAGE_ASPECT_COLOR_BIT, colorLayout, RO);
    if (depthLayout != RO) Barrier(d, cb, cs.depthImage, depthAspects, depthLayout, RO);
    // Motion vectors: compute into a buffer, then copy into the R16G16 image DLSS reads.
    if (g_dlss.mvReady && UpdateMvDepth(d, depthView)) {
        uint32_t slot = (uint32_t)(g_dlss.mvCounter++ % kMvSlots);  // own counter: frames can overlap
        uint32_t dyn = slot * kMvStride;
        {   // the previous frame's copy may still be reading mvBuffer: wait before overwriting it
            VkBufferMemoryBarrier war{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            war.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            war.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            war.srcQueueFamilyIndex = war.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            war.buffer = g_dlss.mvBuffer;
            war.size = VK_WHOLE_SIZE;
            d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                  nullptr, 1, &war, 0, nullptr);
        }
        // the depth copy (old contents not needed) -> writable
        Barrier(d, cb, g_dlss.depth32Image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        // the un-jittered copy: last frame's terrain draws are done with it (Barrier waits for everything)
        Barrier(d, cb, g_dlss.contourImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkImageView contourSrc = ContourSourceView(cs, ci.w, ci.h);
        VkDescriptorSet srcSet = ContourSrcSet(d, contourSrc ? contourSrc : depthView);
        if (!srcSet) srcSet = ContourSrcSet(d, depthView);
        d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.mvPipeline);
        d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.mvPipeLayout, 0, 1, &g_dlss.mvSet, 1, &dyn);
        d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.mvPipeLayout, 1, 1, &srcSet, 0, nullptr);
        d->CmdDispatch(cb, (ci.w + 7) / 8, (ci.h + 7) / 8, 1);
        Barrier(d, cb, g_dlss.depth32Image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, RO);
        Barrier(d, cb, g_dlss.contourImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, RO);
        g_contourWritten = true;
        ContourDebugCopies(d, cb, cs, ci.w, ci.h);
        VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = g_dlss.mvBuffer;
        bb.size = VK_WHOLE_SIZE;
        d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                              &bb, 0, nullptr);
        Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, g_dlss.mvLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {ci.w, ci.h, 1};
        d->CmdCopyBufferToImage(cb, g_dlss.mvBuffer, g_dlss.mvImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        GpuMark(d, cb, kGmCameraMv);
        if (g_cfg.motionVectors && RecordObjectPass(d, cb, cs, depthView, dyn))
            Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, RO);
        else
            Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, RO);
        g_dlss.mvLayout = RO;
        g_dlss.mvSetUsed = true;
        cs.mvSlot = slot;
        cs.mvPending = true;
        if (g_cap.requested > 0 && !((ci.usage & (snap ? ~0u : di.usage)) & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            Log("[record] the game's colour/depth images can't be copied (set debug_keys=1 and restart the game)");
            g_cap.requested = 0;
        }
        if (g_cap.requested > 0 && EnsureCaptureBuffers(d, ci.w, ci.h)) {
            RecordCaptureCopies(d, cb, cs, depthAspects, snap);
            --g_cap.requested;
        }
    } else if (backend == Backend::Fsr) {  // FSR needs the depth copy from the motion pass
        if (depthLayout != RO) Barrier(d, cb, cs.depthImage, depthAspects, RO, depthLayout);
        if (colorLayout != RO) Barrier(d, cb, cs.colorImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, colorLayout);
        GpuFrameEnd(d, cb);
        Checkpoint(d, cb, kGmEnd);
        RestoreGameState(d, cb, cs);
        return;
    } else if (g_dlss.mvLayout != RO) {  // no motion pass: zero motion vectors
        Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, g_dlss.mvLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue zero{};
        VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        d->CmdClearColorImage(cb, g_dlss.mvImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);
        Barrier(d, cb, g_dlss.mvImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, RO);
        g_dlss.mvLayout = RO;
    }
    GpuMark(d, cb, kGmCameraMv);  // no-op after the camera pass; otherwise both parts are 0
    GpuMark(d, cb, kGmMotion);
    Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, g_dlss.outLayout, VK_IMAGE_LAYOUT_GENERAL);

    if (g_cfg.jitter) {
        FrameJitter(cs.jx, cs.jy, &cs.jitterIdx, &cs.jitterPhases);
        cs.jitterSet = true;
    }
    bool ok = false;
    bool resetWas = g_dlss.resetNext;
    unsigned dlssResult = 0;
    if (backend == Backend::Dlss) {
        VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        NVSDK_NGX_Resource_VK color = NVSDK_NGX_Create_ImageView_Resource_VK(cs.colorView, cs.colorImage, colorRange,
                                                                              ci.fmt, ci.w, ci.h, false);
        NVSDK_NGX_Resource_VK depth =
            snap ? NVSDK_NGX_Create_ImageView_Resource_VK(g_dlss.snapView, g_dlss.snapImage, colorRange,
                                                          VK_FORMAT_R32_SFLOAT, g_dlss.snapW, g_dlss.snapH, false)
                 : NVSDK_NGX_Create_ImageView_Resource_VK(depthView, cs.depthImage, depthRange, di.fmt, di.w, di.h,
                                                          false);
        NVSDK_NGX_Resource_VK mv = NVSDK_NGX_Create_ImageView_Resource_VK(g_dlss.mvView, g_dlss.mvImage, colorRange,
                                                                           VK_FORMAT_R16G16_SFLOAT, ci.w, ci.h, false);
        NVSDK_NGX_Resource_VK out = NVSDK_NGX_Create_ImageView_Resource_VK(
            g_dlss.outView, g_dlss.outImage, colorRange, VK_FORMAT_R8G8B8A8_UNORM, g_dlss.outW, g_dlss.outH, true);

        NVSDK_NGX_VK_DLSS_Eval_Params ep{};
        ep.Feature.pInColor = &color;
        ep.Feature.pInOutput = &out;
        ep.pInDepth = &depth;
        ep.pInMotionVectors = &mv;
        ep.InJitterOffsetX = cs.jitterSet ? cs.jx * g_cfg.jitterSignX : 0.f;
        ep.InJitterOffsetY = cs.jitterSet ? cs.jy * g_cfg.jitterSignY : 0.f;
        ep.InRenderSubrectDimensions = {ci.w, ci.h};
        ep.InReset = g_dlss.resetNext ? 1 : 0;
        ep.InMVScaleX = g_cfg.mvScaleX;
        ep.InMVScaleY = g_cfg.mvScaleY;
        NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(cb, g_dlss.handle, g_dlss.params, &ep);
        ok = NVSDK_NGX_SUCCEED(r);
        dlssResult = (unsigned)r;
    } else if (backend == Backend::Fsr) {
        ok = RecordFsr(cb, cs, ci);
    } else {
        ok = RecordTestUpscale(d, cb, cs);
    }
    GpuMark(d, cb, kGmUpscaler);

    if (g_cap.outPending && g_cap.out && ok) {  // recording: the upscaler's output itself
        Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy oc{};
        oc.imageExtent = {g_cap.outW, g_cap.outH, 1};
        oc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        d->CmdCopyImageToBuffer(cb, g_dlss.outImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_cap.out, 1, &oc);
        Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL);
    }
    g_cap.outPending = false;
    if (ok && backend != Backend::Fsr) RecordSharpen(d, cb);  // FSR sharpens itself (RCAS)
    GpuMark(d, cb, kGmSharpen);
    if (g_cfg.debugView && ok && (g_cfg.debugView == 2 || cs.mvPending)) RecordDebugView(d, cb, cs);
    if (ok) RecordOverlay(d, cb, backend, cs, ci.w, ci.h);

    // back to the game's layouts; our output becomes sampleable for the blit
    Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, RO);
    g_dlss.outLayout = RO;
    if (ok && g_cfg.blitCopy && CopyIntoGameOutput(d, cb, cs)) {
        cs.blitCopied = true;
        g_lastSwapFrame = g_frame;  // the game shows the upscaled image ("swapped")
    }
    if (depthLayout != RO) Barrier(d, cb, cs.depthImage, depthAspects, RO, depthLayout);
    if (colorLayout != RO) Barrier(d, cb, cs.colorImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, colorLayout);
    GpuMark(d, cb, kGmEnd);
    GpuFrameEnd(d, cb);
    RestoreGameState(d, cb, cs);

    if (!ok) {
        if (backend == Backend::Dlss)
            Log("[dlss] Evaluate failed: 0x%08x (frame %llu)", dlssResult, (unsigned long long)g_frame);
        return;
    }
    cs.dlssDone = true;
    g_dlss.resetNext = false;
    g_lastDlssFrame = g_frame;
    if (cs.mvPending) {  // frame generation's inputs, all read-only from here to the next frame's upscale
        const VkImageLayout RO_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        g_fgRec.frame = g_frame;
        g_fgRec.depth = {g_dlss.depth32Image, g_dlss.depth32View, VK_FORMAT_R32_SFLOAT, RO_,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         ci.w, ci.h};
        g_fgRec.mvec = {g_dlss.mvImage, g_dlss.mvView, VK_FORMAT_R16G16_SFLOAT, RO_,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        ci.w, ci.h};
        g_fgRec.hudless = {g_dlss.outImage, g_dlss.outView, VK_FORMAT_R8G8B8A8_UNORM, RO_,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           g_dlss.outW, g_dlss.outH};
        g_fgRec.jitter[0] = cs.jitterSet ? cs.jx : 0.f;
        g_fgRec.jitter[1] = cs.jitterSet ? cs.jy : 0.f;
        g_fgRec.reset = resetWas;
    }
    if (verbose)
        Log("[upscale] frame %llu: %s %ux%u -> %ux%u (color %s layout %d, depth layout %d, motion %s)",
            (unsigned long long)g_frame, BackendName(backend), ci.w, ci.h, g_dlss.outW, g_dlss.outH,
            FormatName(ci.fmt) ? FormatName(ci.fmt) : "?", (int)colorLayout, (int)depthLayout,
            cs.mvPending ? (g_cfg.motionVectors ? (g_cfg.objectMotion ? "camera + objects" : "camera") : "off by cfg")
                         : "zero");
}

// blit_copy=1: copy the upscaled image into the image the game's FSR 1 wrote (RCAS's output), so the
// game's blit - and anything else that reads that image, such as the pause menu's background - samples
// the upscaled picture through its own descriptor set. Replaces swapping the blit's input set for one of
// ours (BlitSet), which the GPU crash reports placed at the moment of a crash on opening the menu (Esc).
// Same format and size only (R8G8B8A8, the output size); otherwise the swap is used. Caller holds g_t;
// outImage is in SHADER_READ_ONLY_OPTIMAL.
bool CopyIntoGameOutput(DeviceData* d, VkCommandBuffer cb, CmdState& cs) {
    static bool loggedNo = false, loggedYes = false;
    if (!cs.rcasOut) return false;
    auto it = g_images.find(cs.rcasOut);
    if (it == g_images.end()) return false;
    const ImageInfo& ri = it->second;
    VkImageLayout l = CurrentLayout(cs, cs.rcasOut);
    if (ri.fmt != VK_FORMAT_R8G8B8A8_UNORM || ri.w != g_dlss.outW || ri.h != g_dlss.outH ||
        !(ri.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || l == VK_IMAGE_LAYOUT_MAX_ENUM) {
        if (!loggedNo) {
            loggedNo = true;
            Log("[blit] can't copy into the game's FSR output %s (%ux%u format %d usage 0x%x layout %d); swapping the "
                "blit's input instead", H(cs.rcasOut).c_str(), ri.w, ri.h, (int)ri.fmt, (unsigned)ri.usage, (int)l);
        }
        return false;
    }
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, RO, SRC);
    Barrier(d, cb, cs.rcasOut, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, DST);  // contents replaced
    VkImageCopy c{};
    c.srcSubresource = c.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.extent = {g_dlss.outW, g_dlss.outH, 1};
    d->CmdCopyImage(cb, g_dlss.outImage, SRC, cs.rcasOut, DST, 1, &c);
    VkImageLayout back = l == VK_IMAGE_LAYOUT_UNDEFINED ? RO : l;
    Barrier(d, cb, cs.rcasOut, VK_IMAGE_ASPECT_COLOR_BIT, DST, back);
    if (back != l) SetLayout(cs, cs.rcasOut, back);
    Barrier(d, cb, g_dlss.outImage, VK_IMAGE_ASPECT_COLOR_BIT, SRC, RO);
    if (!loggedYes) {
        loggedYes = true;
        Log("[blit] frame %llu: copying the upscaled image into the game's FSR output %s (layout %d); the game's "
            "blit is left as it is", (unsigned long long)g_frame, H(cs.rcasOut).c_str(), (int)l);
    }
    return true;
}

// Our copy of the blit's descriptor set, with binding `binding` pointing at the DLSS output.
VkDescriptorSet BlitSet(DeviceData* d, VkDescriptorSet gameSet, uint32_t binding) {
    auto lo = g_setLayoutOf.find(gameSet);
    if (lo == g_setLayoutOf.end()) return VK_NULL_HANDLE;
    auto cached = g_dlss.blitSets.find(lo->second);
    if (cached != g_dlss.blitSets.end()) return cached->second;

    auto lb = g_setLayouts.find(lo->second);
    if (lb == g_setLayouts.end()) return VK_NULL_HANDLE;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    std::string layoutDesc;
    for (const auto& b : lb->second) {
        layoutDesc += " b" + std::to_string(b.binding) + ":t" + std::to_string((int)b.type) + "x" +
                      std::to_string(b.count);
        if (b.binding == binding) type = b.type;
    }
    if (type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
        Log("[blit] unexpected descriptor type %d at binding %u (layout:%s)", (int)type, binding, layoutDesc.c_str());
        return VK_NULL_HANDLE;
    }
    if (!g_dlss.pool) {
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
                                        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
                                        {VK_DESCRIPTOR_TYPE_SAMPLER, 64},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 64},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 16;
        pi.poolSizeCount = (uint32_t)(sizeof sizes / sizeof sizes[0]);
        pi.pPoolSizes = sizes;
        // The game's blit layout may be update-after-bind; such sets must come from a pool with that flag
        // (a pool with it also serves ordinary layouts).
        if (g_updateAfterBindLayouts.count(lo->second)) pi.flags |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        if (d->CreateDescriptorPool(d->device, &pi, nullptr, &g_dlss.pool) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.maxLod = 0.f;
        if (d->CreateSampler(d->device, &si, nullptr, &g_dlss.sampler) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    VkDescriptorSetLayout layout = lo->second;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = g_dlss.pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet ours = VK_NULL_HANDLE;
    if (d->AllocateDescriptorSets(d->device, &ai, &ours) != VK_SUCCESS) return VK_NULL_HANDLE;

    // Copy every binding from the game's set (keeps samplers/buffers), then replace ours.
    std::vector<VkCopyDescriptorSet> copies;
    for (const auto& b : lb->second) {
        if (b.binding == binding) continue;
        VkCopyDescriptorSet c{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
        c.srcSet = gameSet;
        c.srcBinding = b.binding;
        c.dstSet = ours;
        c.dstBinding = b.binding;
        c.descriptorCount = b.count;
        copies.push_back(c);
    }
    VkDescriptorImageInfo ii{g_dlss.sampler, g_dlss.outView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ours;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &ii;
    d->UpdateDescriptorSets(d->device, 1, &w, (uint32_t)copies.size(), copies.data());
    g_dlss.blitSets[layout] = ours;
    Log("[blit] created replacement set %s for layout %s (binding %u type %d; layout:%s)", H(ours).c_str(),
        H(layout).c_str(), binding, (int)type, layoutDesc.c_str());
    return ours;
}

// ---------------------------------------------------------------------------------------------
// Terrain contour lines (contour_fix=1)
// ---------------------------------------------------------------------------------------------
// The terrain tool's contour lines are drawn by the terrain shader itself (getColor in
// shaders/util/color_map.fs). With useDepthTextureForContours it rebuilds each pixel's height from
// a depth image (colorMapDepthTex: a copy of last frame's scene depth) with the game's camera,
// which is never jittered (jitter goes through the viewport). With jitter on, that depth was drawn
// shifted by last frame's jitter, so the rebuilt height is off by the jitter times how fast height
// changes across the screen - many pixels of line movement on gentle slopes - and the lines jump
// every frame. For those draws only, the layer binds a copy of the set with colorMapDepthTex
// pointing at its own un-jittered depth (camera_mv.comp, binding 4), made from last frame's depth
// too. Everything else that reads the game's depth copy is unchanged.
// Guards g_contour and our pools. Not g_t: the swaps happen while the game records on several threads.
std::mutex g_contourLock;
struct ContourState {
    static constexpr int kPools = 8;  // one per frame, reset when it comes round again
    VkDescriptorPool pools[kPools] = {};
    uint64_t poolFrame[kPools] = {};
    bool poolUab = false;
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t setsFrame = UINT64_MAX;
    std::unordered_map<VkDescriptorSet, VkDescriptorSet> sets;  // this frame's copies of the game's sets
    bool failed = false;
    uint64_t swaps = 0;  // draws swapped since the last log
    bool loggedFirst = false;
    bool loggedSkip = false;
    VkDescriptorSet lastGameSet = VK_NULL_HANDLE;  // the game's set we last replaced (contour_debug)
    uint32_t lastBinding = 0;
} g_contour;

bool ContourOn() {  // caller holds g_t
    std::lock_guard<std::mutex> cl(g_contourLock);
    return g_cfg.contourFix && ViewportJitterOn() && g_contourWritten && !g_contour.failed;
}

// Pools sized for `layout` x 8 sets. Caller holds g_contourLock and g_descLock (shared).
bool EnsureContourPools(DeviceData* d, VkDescriptorSetLayout layout) {
    if (g_contour.pools[0]) return true;
    auto lb = g_setLayouts.find(layout);
    if (lb == g_setLayouts.end()) return false;
    std::unordered_map<VkDescriptorType, uint32_t> count;
    for (const auto& b : lb->second) count[b.type] += b.count;
    count[VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER] += 1;
    std::vector<VkDescriptorPoolSize> sizes;
    for (const auto& [type, n] : count) sizes.push_back({type, std::max<uint32_t>(n * 8, 8)});
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 8;
    pi.poolSizeCount = (uint32_t)sizes.size();
    pi.pPoolSizes = sizes.data();
    g_contour.poolUab = g_updateAfterBindLayouts.count(layout) != 0;
    if (g_contour.poolUab) pi.flags |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    for (auto& pool : g_contour.pools)
        if (d->CreateDescriptorPool(d->device, &pi, nullptr, &pool) != VK_SUCCESS) return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.f;
    return d->CreateSampler(d->device, &si, nullptr, &g_contour.sampler) == VK_SUCCESS;
}

// This frame's copy of the game's set with `binding` pointing at our un-jittered depth. A fresh copy
// each frame (the game may change its set between frames; a set a pending frame still uses can't be
// rewritten), from a pool that is reset 8 frames later. Caller holds g_contourLock.
VkDescriptorSet ContourSet(DeviceData* d, VkDescriptorSet gameSet, uint32_t binding) {
    const uint64_t frame = g_hot.frame.load(std::memory_order_acquire);
    if (g_contour.setsFrame == frame) {
        auto it = g_contour.sets.find(gameSet);
        if (it != g_contour.sets.end()) return it->second;
    }
    std::shared_lock<std::shared_mutex> dl(g_descLock);
    auto lo = g_setLayoutOf.find(gameSet);
    if (lo == g_setLayoutOf.end()) return VK_NULL_HANDLE;
    auto lb = g_setLayouts.find(lo->second);
    if (lb == g_setLayouts.end()) return VK_NULL_HANDLE;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    for (const auto& b : lb->second)
        if (b.binding == binding) type = b.type;
    auto giveUp = [](const char* why) {
        Log("[contour] %s; contour lines keep the game's depth", why);
        g_contour.failed = true;
        return VK_NULL_HANDLE;
    };
    if (type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
        // Usually the set still bound from the previous pipeline (the game rebinds it right after
        // binding the terrain pipeline): skip it this time instead of giving up for good.
        if (!g_contour.loggedSkip) {
            g_contour.loggedSkip = true;
            Log("[contour] frame %llu: set %s bound at the terrain set has %s at binding %u; skipping it until "
                "the game binds the terrain's own set", (unsigned long long)frame, H(gameSet).c_str(),
                type == VK_DESCRIPTOR_TYPE_MAX_ENUM ? "nothing" : ("type " + std::to_string((int)type)).c_str(),
                binding);
        }
        return VK_NULL_HANDLE;
    }
    if (!EnsureContourPools(d, lo->second)) return giveUp("couldn't create descriptor pools");
    if (g_contour.poolUab != (g_updateAfterBindLayouts.count(lo->second) != 0))
        return giveUp("the game's set layouts differ in update-after-bind");
    int slot = (int)(frame % ContourState::kPools);
    if (g_contour.setsFrame != frame) {
        g_contour.setsFrame = frame;
        g_contour.sets.clear();
        if (g_contour.poolFrame[slot] != frame) {  // sets from 8 frames ago: long finished
            d->ResetDescriptorPool(d->device, g_contour.pools[slot], 0);
            g_contour.poolFrame[slot] = frame;
        }
    }
    VkDescriptorSetLayout layout = lo->second;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = g_contour.pools[slot];
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet ours = VK_NULL_HANDLE;
    if (d->AllocateDescriptorSets(d->device, &ai, &ours) != VK_SUCCESS) {
        Log("[contour] frame %llu: no descriptor set left this frame; these terrain draws keep the game's depth",
            (unsigned long long)frame);
        return VK_NULL_HANDLE;
    }
    std::vector<VkCopyDescriptorSet> copies;
    for (const auto& b : lb->second) {
        if (b.binding == binding) continue;
        VkCopyDescriptorSet c{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
        c.srcSet = gameSet;
        c.srcBinding = b.binding;
        c.dstSet = ours;
        c.dstBinding = b.binding;
        c.descriptorCount = b.count;
        copies.push_back(c);
    }
    VkDescriptorImageInfo ii{g_contour.sampler, g_dlss.contourView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ours;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &ii;
    d->UpdateDescriptorSets(d->device, 1, &w, (uint32_t)copies.size(), copies.data());
    g_contour.sets[gameSet] = ours;
    return ours;
}

// While a terrain pipeline that reads colorMapDepthTex is bound in the scene pass, keep our copy of its
// set bound in place of the game's; put the game's back when another pipeline is bound. Called after
// the game binds a pipeline or descriptor sets and when a render pass begins, so the per-draw path
// stays free of it (the game rebinds per-object sets between draws, not this one). Only
// g_contourLock, and only when there is something to do.
bool ContourWanted(const CmdState& cs) {
    return cs.pipe && cs.pipe->contourSet >= 0 && cs.fbIsScene && g_hot.contour.load(std::memory_order_relaxed);
}
void ContourSync(DeviceData* d, VkCommandBuffer cb, CmdState& cs) {
    bool want = ContourWanted(cs);
    if (!want && !cs.contourBound) return;
    if (want && !cs.contourBound) {  // nothing to swap yet: the game hasn't bound that set in this buffer
        uint32_t si = (uint32_t)cs.pipe->contourSet;
        if (si >= cs.sets.size() || !cs.sets[si].set) return;
    }
    std::lock_guard<std::mutex> cl(g_contourLock);
    auto restore = [&] {
        if (cs.contourIdx < cs.sets.size() && cs.sets[cs.contourIdx].set && cs.sets[cs.contourIdx].layout) {
            const BoundSet& bs = cs.sets[cs.contourIdx];
            d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bs.layout, cs.contourIdx, 1, &bs.set,
                                     (uint32_t)bs.dynOffsets.size(), bs.dynOffsets.data());
        }
        cs.contourBound = false;
    };
    if (!want || !g_contourWritten) {
        if (cs.contourBound) restore();
        return;
    }
    uint32_t si = (uint32_t)cs.pipe->contourSet;
    if (si >= cs.sets.size() || !cs.sets[si].set || !cs.sets[si].layout) return;
    VkDescriptorSet ours = ContourSet(d, cs.sets[si].set, cs.pipe->contourBinding);
    if (!ours) {
        if (cs.contourBound) restore();
        return;
    }
    if (cs.contourBound && cs.contourIdx == si && cs.contourOurs == ours) return;
    if (cs.contourBound && cs.contourIdx != si) restore();
    const BoundSet& bs = cs.sets[si];
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bs.layout, si, 1, &ours,
                             (uint32_t)bs.dynOffsets.size(), bs.dynOffsets.data());
    cs.contourBound = true;
    cs.contourIdx = si;
    cs.contourOurs = ours;
    g_contour.lastGameSet = bs.set;
    g_contour.lastBinding = cs.pipe->contourBinding;
    ++g_contour.swaps;
    if (!g_contour.loggedFirst) {
        g_contour.loggedFirst = true;
        Log("[contour] frame %llu: terrain pipeline %s reads colorMapDepthTex (set %u binding %u); giving it the "
            "un-jittered depth", (unsigned long long)g_hot.frame.load(), H(cs.pipeline).c_str(), si,
            cs.pipe->contourBinding);
    }
}

// The game's colorMapDepthTex as the terrain last saw it: the view behind that binding of the game's
// set we last replaced. It is a copy of the scene depth made mid-frame, before much is drawn over the
// ground, so it (not the final depth) is what the un-jittered depth has to be made from. Null if
// unknown or unusable (other size, not readable now). Caller holds g_t.
VkImage ContourSourceImage(VkImageView* viewOut) {
    VkDescriptorSet gameSet;
    uint32_t binding;
    {
        std::lock_guard<std::mutex> cl(g_contourLock);
        gameSet = g_contour.lastGameSet;
        binding = g_contour.lastBinding;
    }
    auto sc = g_setContents.find(gameSet);
    if (sc == g_setContents.end()) return VK_NULL_HANDLE;
    auto b = sc->second.find(binding);
    if (b == sc->second.end() || b->second.empty()) return VK_NULL_HANDLE;
    VkImage img = ViewImage(b->second[0].view);
    if (!img || !g_images.count(img)) return VK_NULL_HANDLE;  // destroyed since
    if (viewOut) *viewOut = b->second[0].view;
    return img;
}
VkImageView ContourSourceView(const CmdState& cs, uint32_t w, uint32_t h) {
    VkImageView view = VK_NULL_HANDLE;
    VkImage img = ContourSourceImage(&view);
    if (!img) return VK_NULL_HANDLE;
    const ImageInfo& ii = g_images[img];
    if (ii.w != w || ii.h != h || !IsDepthFormat(ii.fmt)) return VK_NULL_HANDLE;
    if (CurrentLayout(cs, img) != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) return VK_NULL_HANDLE;
    return view;
}

// ---- contour_debug=1 (or Ctrl+Shift+C with debug_keys=1): what the contour lines are drawn from ------
// Copies, for a few frames in a row right after the motion pass, the game's colorMapDepthTex (as it is at
// that moment), our un-jittered depth and this frame's jittered depth to disk (contourcap\ next to the
// log, raw float32 at render size) and logs how far apart they are. Also counts how often the game
// rewrites a set we already copied that frame (our copy would then hold its old descriptors).
// Off by default; the game's depth copy can only be read back if debug_keys=1 when the game starts.
struct ContourDebug {
    int requested = 0;     // frames still to capture
    VkBuffer buf[3] = {};  // the game's copy, our un-jittered depth, this frame's jittered depth
    char* ptr[3] = {};
    uint32_t w = 0, h = 0;
    bool failed = false;
    struct Frame {
        uint64_t frame = 0;
        float jx = 0, jy = 0;
        bool gameCopied = false;
        VkFormat gameFmt = VK_FORMAT_UNDEFINED;
        std::string gameDesc;  // the game's image, or why it couldn't be copied
        int gameLayout = -1;
        bool fromGame = false;  // our un-jittered depth was made from the game's copy
    };
    std::vector<Frame> pending;  // copied, written after the GPU finished (at submit)
    int counter = 0;
    std::vector<float> prevDepth;  // the last captured frame's jittered depth
    uint64_t prevFrame = 0;
    uint64_t rewrites = 0;  // game set rewrites after we copied it, since the last report
} g_cdbg;  // guarded by g_t

void ContourDebugNoteJitter(uint64_t frame, float jx, float jy) {  // caller holds g_t
    for (auto& f : g_cdbg.pending)
        if (f.frame == frame) {
            f.jx = jx;
            f.jy = jy;
        }
}

void NoteContourRewrite(VkDescriptorSet set) {  // caller holds g_t
    std::lock_guard<std::mutex> cl(g_contourLock);
    if (g_contour.setsFrame == g_hot.frame.load(std::memory_order_relaxed) && g_contour.sets.count(set))
        ++g_cdbg.rewrites;
}

// Called in RecordUpscale right after the motion pass wrote our un-jittered depth. Caller holds g_t.
void ContourDebugCopies(DeviceData* d, VkCommandBuffer cb, CmdState& cs, uint32_t w, uint32_t h) {
    if (g_cdbg.requested <= 0 || g_cdbg.failed || !g_cfg.contourFix) return;
    --g_cdbg.requested;
    if (g_cdbg.w != w || g_cdbg.h != h || !g_cdbg.buf[0]) {
        for (int i = 0; i < 3; ++i)
            if (!CreateBuffer(d, (VkDeviceSize)w * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &g_cdbg.buf[i],
                              &g_cdbg.ptr[i])) {
                Log("[contour-debug] could not create readback buffers");
                g_cdbg.failed = true;
                return;
            }
        g_cdbg.w = w;
        g_cdbg.h = h;
    }
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ContourDebug::Frame f;
    f.frame = g_frame;  // jitter: filled in when the motion pass's camera data is written (at submit)
    VkBufferImageCopy ic{};
    ic.imageExtent = {w, h, 1};
    ic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    for (int i = 1; i < 3; ++i) {
        VkImage img = i == 1 ? g_dlss.contourImage : g_dlss.depth32Image;
        Barrier(d, cb, img, VK_IMAGE_ASPECT_COLOR_BIT, RO, SRC);
        d->CmdCopyImageToBuffer(cb, img, SRC, g_cdbg.buf[i], 1, &ic);
        Barrier(d, cb, img, VK_IMAGE_ASPECT_COLOR_BIT, SRC, RO);
    }
    // the game's colorMapDepthTex
    VkImage gimg = ContourSourceImage(nullptr);
    f.fromGame = ContourSourceView(cs, w, h) != VK_NULL_HANDLE;
    auto gi = g_images.find(gimg);
    if (!gimg || gi == g_images.end()) {
        f.gameDesc = "not found (no terrain draw seen yet, or its set wasn't tracked)";
    } else {
        f.gameDesc = ImageDesc(gimg);
        f.gameFmt = gi->second.fmt;
        VkImageLayout gl = CurrentLayout(cs, gimg);
        f.gameLayout = (int)gl;
        if (!(gi->second.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            f.gameDesc += " (can't be read back: set debug_keys=1 and restart the game)";
        else if (gi->second.w != w || gi->second.h != h)
            f.gameDesc += " (not the render size: not copied)";
        else if (gl == VK_IMAGE_LAYOUT_UNDEFINED || gl == VK_IMAGE_LAYOUT_MAX_ENUM)
            f.gameDesc += " (layout unknown: not copied)";
        else if (f.gameFmt != VK_FORMAT_D24_UNORM_S8_UINT && f.gameFmt != VK_FORMAT_X8_D24_UNORM_PACK32 &&
                 f.gameFmt != VK_FORMAT_D32_SFLOAT && f.gameFmt != VK_FORMAT_D32_SFLOAT_S8_UINT &&
                 f.gameFmt != VK_FORMAT_D16_UNORM)
            f.gameDesc += " (depth format not handled: not copied)";
        else {
            VkImageAspectFlags asp = VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(f.gameFmt) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
            Barrier(d, cb, gimg, asp, gl, SRC);
            ic.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            d->CmdCopyImageToBuffer(cb, gimg, SRC, g_cdbg.buf[0], 1, &ic);
            Barrier(d, cb, gimg, asp, SRC, gl);
            f.gameCopied = true;
        }
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                          nullptr);
    g_cdbg.pending.push_back(f);
}

// How far apart two depth images are, over pixels where both are geometry (not sky).
std::string DepthDiff(const float* a, const float* b, size_t n) {
    size_t both = 0, differ = 0, skyMismatch = 0;
    double sum = 0, maxd = 0;
    for (size_t i = 0; i < n; ++i) {
        bool sa = a[i] >= 1.f, sb = b[i] >= 1.f;
        if (sa != sb) ++skyMismatch;
        if (sa || sb) continue;
        ++both;
        double dd = std::fabs((double)a[i] - b[i]);
        sum += dd;
        maxd = std::max(maxd, dd);
        if (dd > 1e-6) ++differ;  // D24 steps are 6e-8
    }
    char t[200];
    std::snprintf(t, sizeof t, "mean %.3g, max %.3g, %.2f%% of pixels differ, %.2f%% sky in one only",
                  both ? sum / both : 0.0, maxd, both ? 100.0 * differ / both : 0.0, n ? 100.0 * skyMismatch / n : 0.0);
    return t;
}

// Caller holds g_t; the GPU has finished the frame's copies.
void ContourDebugWrite(const ContourDebug::Frame& f) {
    const size_t n = (size_t)g_cdbg.w * g_cdbg.h;
    const float* ours = reinterpret_cast<const float*>(g_cdbg.ptr[1]);
    const float* depth = reinterpret_cast<const float*>(g_cdbg.ptr[2]);
    std::vector<float> game;
    if (f.gameCopied) {
        game.resize(n);
        if (f.gameFmt == VK_FORMAT_D16_UNORM) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(g_cdbg.ptr[0]);
            for (size_t i = 0; i < n; ++i) game[i] = s[i] / 65535.f;
        } else if (f.gameFmt == VK_FORMAT_D32_SFLOAT || f.gameFmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            std::memcpy(game.data(), g_cdbg.ptr[0], n * 4);
        } else {  // D24: the low 24 bits
            const uint32_t* s = reinterpret_cast<const uint32_t*>(g_cdbg.ptr[0]);
            for (size_t i = 0; i < n; ++i) game[i] = (s[i] & 0xFFFFFFu) / 16777215.f;
        }
    }
    std::error_code ec;
    std::filesystem::path dir = CaptureDir().parent_path() / "contourcap";
    std::filesystem::create_directories(dir, ec);
    char base[96];
    std::snprintf(base, sizeof base, "contour%03d_f%llu", g_cdbg.counter++, (unsigned long long)f.frame);
    auto dump = [&](const float* v, const char* ext) {
        std::ofstream o(dir / (std::string(base) + ext), std::ios::binary);
        o.write(reinterpret_cast<const char*>(v), (std::streamsize)(n * 4));
    };
    dump(ours, ".ours.f32");
    dump(depth, ".depth.f32");
    if (f.gameCopied) dump(game.data(), ".game.f32");
    bool prev = g_cdbg.prevFrame + 1 == f.frame && g_cdbg.prevDepth.size() == n;
    {
        std::ofstream j(dir / (std::string(base) + ".json"));
        j << "{\n  \"frame\": " << f.frame << ",\n  \"w\": " << g_cdbg.w << ",\n  \"h\": " << g_cdbg.h
          << ",\n  \"jitter_px\": [" << f.jx << ", " << f.jy << "],\n  \"game_copied\": " << (f.gameCopied ? "true" : "false")
          << ",\n  \"game_layout\": " << f.gameLayout << ",\n  \"files\": \"float32, row-major, top row first\"\n}\n";
    }
    Log("[contour-debug] frame %llu: wrote %s; jitter (%.3f, %.3f) px; game's colorMapDepthTex: %s, layout %d; "
        "ours made from %s", (unsigned long long)f.frame, base, f.jx, f.jy, f.gameDesc.c_str(), f.gameLayout,
        f.fromGame ? "the game's copy" : "the scene depth");
    if (f.gameCopied) {
        Log("[contour-debug]   game copy vs this frame's jittered depth: %s", DepthDiff(game.data(), depth, n).c_str());
        if (prev)
            Log("[contour-debug]   game copy vs last frame's jittered depth: %s",
                DepthDiff(game.data(), g_cdbg.prevDepth.data(), n).c_str());
        Log("[contour-debug]   game copy vs our un-jittered depth: %s", DepthDiff(game.data(), ours, n).c_str());
    }
    Log("[contour-debug]   our un-jittered depth vs this frame's jittered depth: %s", DepthDiff(ours, depth, n).c_str());
    g_cdbg.prevDepth.assign(depth, depth + n);
    g_cdbg.prevFrame = f.frame;
}
void ContourDebugStart(const char* why) {  // caller holds g_t
    if (!g_cfg.contourFix || !g_contourWritten) {
        Log("[contour-debug] %s: nothing to capture (contour_fix=0, or no upscaled frame with jitter yet)", why);
        return;
    }
    g_cdbg.requested = 3;
    Log("[contour-debug] %s: capturing the next 3 frames", why);
}

// =============================================================================================
// Per-draw logic. Returns a set to bind temporarily (blit swap), or VK_NULL_HANDLE.
// =============================================================================================
struct SwapPlan {
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint32_t index = 0;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<uint32_t> dyn;  // dynamic offsets for the replacement set
};

// Caller holds g_t.
SwapPlan OnDraw(DeviceData* d, CmdState& cs) {
    SwapPlan plan;
    if (cs.kind == Kind::FsrEasu && !g_firstFsrFrame) {
        g_firstFsrFrame = g_frame + 1;
        Log("[layer] FSR pass first seen on frame %llu", (unsigned long long)g_frame);
    }
    CheckForView(cs);

    switch (cs.kind) {
        case Kind::Compose:  // the tonemap pass's framebuffer contains the main depth buffer
            for (VkImage img : FbImages(cs.fb)) {
                auto it = g_images.find(img);
                if (it != g_images.end() && IsDepthFormat(it->second.fmt)) cs.depthImage = img;
            }
            // The game tonemaps every camera window too (vehicle and station views: own render pass, own depth
            // buffer), right after the main view. Only the main camera's tonemap pass is "the" tonemap pass;
            // otherwise composeRp flips twice per frame and the depth copy before the main one is missed.
            if (g_dlss.sceneDepth && cs.depthImage != g_dlss.sceneDepth) return plan;
            g_dlss.composeFrame = g_frame;  // scene passes after this one (overlays) aren't copied
            if (g_dlss.composeRp != cs.rp) {
                g_dlss.composeRp = cs.rp;
                Log("[depth] tonemap pass: render pass %s, its depth %s", H(cs.rp).c_str(), H(cs.depthImage).c_str());
            }
            return plan;
        case Kind::FsrEasu: {  // EASU's set 0 binding 0 is the post-tonemap colour = DLSS input
            if (!cs.sets.empty()) {
                auto c = g_setContents.find(cs.sets[0].set);
                if (c != g_setContents.end()) {
                    auto b = c->second.find(0);
                    if (b != c->second.end() && !b->second.empty() && b->second[0].view) {
                        cs.colorView = b->second[0].view;
                        cs.colorImage = ViewImage(cs.colorView);
                    }
                }
            }
            return plan;
        }
        case Kind::FsrRcas: {
            cs.rcasInThisPass = true;  // RecordUpscale after the pass (a camera window's is only logged there)
            // a camera window's RCAS (its chain started at its own tonemap pass) leaves the main view's alone:
            // the blit that shows the main view still samples the main RCAS output
            if (g_dlss.sceneDepth && cs.depthImage && cs.depthImage != g_dlss.sceneDepth) return plan;
            auto imgs = FbImages(cs.fb);
            if (!imgs.empty()) cs.rcasOut = imgs[0];
            cs.rcasInThisPass = true;
            cs.blitGen = UINT32_MAX;
            return plan;
        }
        default: break;
    }

    // The blit: first draw after RCAS that samples RCAS's output.
    if (!cs.rcasOut) return plan;
    // Every draw after RCAS (the whole UI) gets here; search the bound sets again only if they changed.
    if (cs.blitGen != cs.setsGen) {
        cs.blitHit = FindSampled(cs, cs.rcasOut);
        cs.blitGen = cs.setsGen;
    }
    auto [si, binding] = cs.blitHit;
    if (si < 0) return plan;
    if (LogFrame(g_frame) && g_lastBlitLogFrame != g_frame) {
        g_lastBlitLogFrame = g_frame;
        Log("[blit] frame %llu: pipeline %s samples RCAS output via set %d binding %d (dlss %s)",
            (unsigned long long)g_frame, H(cs.pipeline).c_str(), si, binding, cs.dlssDone ? "ready" : "not run");
    }
    if (!cs.dlssDone || cs.blitCopied || !g_cfg.blitSwap) return plan;
    // Only a draw whose pipeline actually reads that set: its pipeline layout must be the one the game bound
    // the set with. Later draws (the UI, the pause menu) still have the blit's set bound at that index
    // without using it, under pipeline layouts of their own; binding our set there with the blit's layout
    // disturbs the sets below it that those draws do use (Vulkan's layout compatibility rules), and the
    // GPU then reads garbage descriptors: the crash on opening the menu.
    VkPipelineLayout pl = cs.pipe ? cs.pipe->layout : VK_NULL_HANDLE;
    if (!pl || pl != cs.sets[si].layout) {
        static int skipped = 0;
        if (skipped < 20) {
            ++skipped;
            Log("[blit] frame %llu: pipeline %s (layout %s) has the RCAS output bound at set %d by layout %s; not its "
                "own, left alone", (unsigned long long)g_frame, H(cs.pipeline).c_str(), H(pl).c_str(), si,
                H(cs.sets[si].layout).c_str());
        }
        return plan;
    }
    VkDescriptorSet ours = BlitSet(d, cs.sets[si].set, (uint32_t)binding);
    if (!ours) return plan;
    plan.set = ours;
    plan.index = (uint32_t)si;
    plan.layout = pl;
    ++cs.swaps;
    if (cs.swaps == 2) {
        static int multi = 0;
        if (multi++ < 10)
            Log("[blit] frame %llu: a second draw in this command buffer gets the upscaled image (pipeline %s)",
                (unsigned long long)g_frame, H(cs.pipeline).c_str());
    }
    g_lastSwapFrame = g_frame;
    return plan;
}

}  // namespace

// =============================================================================================
// Instance
// =============================================================================================
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                                                         const VkAllocationCallbacks* pAllocator,
                                                         VkInstance* pInstance) {
    auto* chain = (VkLayerInstanceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerInstanceCreateInfo*)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    VkLayerInstanceLink* nextLink = chain->u.pLayerInfo;  // layers below advance it again; restored for a retry
    auto createFn = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");

    // Add the instance extensions NGX needs (harmless on other GPUs: the loader just enables them).
    std::vector<const char*> exts(pCreateInfo->ppEnabledExtensionNames,
                                  pCreateInfo->ppEnabledExtensionNames + pCreateInfo->enabledExtensionCount);
    unsigned int ni = 0, nd = 0;
    const char** iexts = nullptr;
    const char** dexts = nullptr;
    bool wantDlss = g_cfg.upscaler != UpscalerPref::Fsr && g_cfg.upscaler != UpscalerPref::Off;
    if (wantDlss && NVSDK_NGX_SUCCEED(NVSDK_NGX_VULKAN_RequiredExtensions(&ni, &iexts, &nd, &dexts)))
        for (unsigned i = 0; i < ni; ++i)
            if (std::none_of(exts.begin(), exts.end(), [&](const char* e) { return !std::strcmp(e, iexts[i]); })) {
                exts.push_back(iexts[i]);
                Log("[instance] + %s (for DLSS)", iexts[i]);
            }
    VkInstanceCreateInfo ci = *pCreateInfo;
    ci.enabledExtensionCount = (uint32_t)exts.size();
    ci.ppEnabledExtensionNames = exts.data();
    VkResult r = createFn(&ci, pAllocator, pInstance);
    bool extrasOk = true;
    if (r != VK_SUCCESS) {
        Log("[instance] creation with DLSS extensions failed (%d); retrying without", (int)r);
        chain->u.pLayerInfo = nextLink;
        r = createFn(pCreateInfo, pAllocator, pInstance);
        extrasOk = false;
    }
    if (r != VK_SUCCESS) return r;
    if (!extrasOk) exts.assign(pCreateInfo->ppEnabledExtensionNames,
                               pCreateInfo->ppEnabledExtensionNames + pCreateInfo->enabledExtensionCount);

    InstanceData d;
    d.instance = *pInstance;
    d.GetInstanceProcAddr = gipa;
    d.DestroyInstance = (PFN_vkDestroyInstance)gipa(*pInstance, "vkDestroyInstance");
    d.GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa(*pInstance, "vkGetPhysicalDeviceProperties");
    d.GetPhysicalDeviceMemoryProperties =
        (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
    d.EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)gipa(*pInstance, "vkEnumerateDeviceExtensionProperties");
    const VkApplicationInfo* appInfo = pCreateInfo->pApplicationInfo;
    d.apiVersion = appInfo && appInfo->apiVersion ? appInfo->apiVersion : VK_API_VERSION_1_0;
    if (d.apiVersion >= VK_API_VERSION_1_1)
        d.GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2");
    if (!d.GetPhysicalDeviceFeatures2)  // Vulkan 1.0 instance: only via the extension, if the game enabled it
        for (const char* e : exts)
            if (!std::strcmp(e, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
                d.GetPhysicalDeviceFeatures2 =
                    (PFN_vkGetPhysicalDeviceFeatures2)gipa(*pInstance, "vkGetPhysicalDeviceFeatures2KHR");
    {
        std::lock_guard<std::mutex> lk(g_lock);
        g_instances[Key(*pInstance)] = d;
    }
    const VkApplicationInfo* app = pCreateInfo->pApplicationInfo;
    Log("[instance] created. app='%s' apiVersion=%u.%u",
        app && app->pApplicationName ? app->pApplicationName : "?", app ? VK_API_VERSION_MAJOR(app->apiVersion) : 0,
        app ? VK_API_VERSION_MINOR(app->apiVersion) : 0);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL tf3_DestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    InstanceData* d = GetInstance(Key(instance));
    if (!d) return;
    PFN_vkDestroyInstance fn = d->DestroyInstance;
    {
        std::lock_guard<std::mutex> lk(g_lock);
        g_instances.erase(Key(instance));
    }
    fn(instance, pAllocator);
}

// =============================================================================================
// Device
// =============================================================================================
static void InitNgx(DeviceData* d) {
    std::wstring dir = ModuleDir();
    std::wstring dllDir = g_cfg.dlssDev ? dir + L"\\dev" : dir;  // dev build has debug overlays/hotkeys
    const wchar_t* paths[] = {dllDir.c_str()};
    Log("[dlss] loading %s DLSS runtime", g_cfg.dlssDev ? "developer" : "release");
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo.Path = paths;
    info.PathListInfo.Length = 1;
    info.LoggingInfo.LoggingCallback = &NGX_LogCallback;
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
    info.LoggingInfo.DisableOtherLoggingSinks = false;

    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        "a0f57b54-1daf-4934-90ae-c4035c19df04", NVSDK_NGX_ENGINE_TYPE_CUSTOM, TF3_DLSS_VERSION, dir.c_str(),
        d->instance->instance, d->physicalDevice, d->device, d->instance->GetInstanceProcAddr, d->GetDeviceProcAddr,
        &info);
    if (NVSDK_NGX_FAILED(r)) {
        char b[96];
        std::snprintf(b, sizeof b, "NVIDIA NGX could not start (0x%08x; is the driver up to date?)", (unsigned)r);
        g_dlss.why = b;
        Log("[dlss] NGX init failed: 0x%08x", (unsigned)r);
        return;
    }
    g_dlss.ngxInited = true;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_dlss.params))) {
        g_dlss.why = "NVIDIA NGX didn't report DLSS capabilities";
        Log("[dlss] GetCapabilityParameters failed");
        return;
    }
    int available = 0, needsDriver = 0;
    NVSDK_NGX_Parameter_GetI(g_dlss.params, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
    NVSDK_NGX_Parameter_GetI(g_dlss.params, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needsDriver);
    Log("[dlss] NGX initialised. DLSS available=%d needsUpdatedDriver=%d", available, needsDriver);
    g_dlss.ngxReady = available != 0;
    if (!available)
        g_dlss.why = needsDriver ? "DLSS needs a newer NVIDIA driver" : "DLSS isn't supported on this GPU (needs RTX)";
}

// FSR 3.1's Vulkan shaders use these optional device features when the GPU has them; switch them
// on at device creation (the game doesn't). Game structures changed in place are put back after.
struct FeaturePatch {
    VkPhysicalDeviceFeatures core{};
    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures ssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    std::vector<std::pair<VkBool32*, VkBool32>> undo;
    std::string summary;
    void Set(VkBool32* p) {
        if (*p) return;
        undo.push_back({p, *p});
        *p = VK_TRUE;
    }
    void Restore() {
        for (auto it = undo.rbegin(); it != undo.rend(); ++it) *it->first = it->second;
        undo.clear();
    }
};

VkBaseOutStructure* FindInChain(const void* pNext, VkStructureType t) {
    for (auto* p = (VkBaseOutStructure*)const_cast<void*>(pNext); p; p = p->pNext)
        if (p->sType == t) return p;
    return nullptr;
}

// Returns false if the features couldn't be set up (FSR is then not offered: its runtime picks shader
// variants from what the GPU supports, which must also be enabled on the device).
bool AddFsrFeatures(InstanceData* inst, VkPhysicalDevice pd, VkDeviceCreateInfo& ci, std::vector<const char*>& exts,
                    const std::set<std::string>& supported, FeaturePatch& fp) {
    if (!inst->GetPhysicalDeviceFeatures2 || !inst->GetPhysicalDeviceProperties) {
        Log("[device] can't query device features (the game's Vulkan instance is 1.0); FSR not available");
        return false;
    }
    VkPhysicalDeviceProperties props{};
    inst->GetPhysicalDeviceProperties(pd, &props);
    uint32_t api = std::min(inst->apiVersion, props.apiVersion);
    auto has = [&](const char* e) { return supported.count(e) != 0; };
    auto enabled = [&](const char* e) {
        return std::any_of(exts.begin(), exts.end(), [&](const char* x) { return !std::strcmp(x, e); });
    };
    bool f16Avail = api >= VK_API_VERSION_1_2 || has(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    bool sscAvail = api >= VK_API_VERSION_1_3 || has(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

    // what the GPU supports
    VkPhysicalDeviceShaderFloat16Int8Features qf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures qs16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures qssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    q.pNext = &qs16;
    void** tail = &qs16.pNext;
    if (f16Avail) { *tail = &qf16; tail = &qf16.pNext; }
    if (sscAvail) { *tail = &qssc; tail = &qssc.pNext; }
    inst->GetPhysicalDeviceFeatures2(pd, &q);

    // 1. image load/store without a format qualifier (core features)
    if (q.features.shaderStorageImageReadWithoutFormat || q.features.shaderStorageImageWriteWithoutFormat) {
        VkPhysicalDeviceFeatures* core = nullptr;
        if (ci.pEnabledFeatures) {
            fp.core = *ci.pEnabledFeatures;
            ci.pEnabledFeatures = &fp.core;
            core = &fp.core;
        } else if (auto* f2 = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)) {
            core = &reinterpret_cast<VkPhysicalDeviceFeatures2*>(f2)->features;
        } else {
            ci.pEnabledFeatures = &fp.core;
            core = &fp.core;
        }
        if (q.features.shaderStorageImageReadWithoutFormat) fp.Set(&core->shaderStorageImageReadWithoutFormat);
        if (q.features.shaderStorageImageWriteWithoutFormat) fp.Set(&core->shaderStorageImageWriteWithoutFormat);
        fp.summary += " imageWithoutFormat";
    }
    // 2. 16-bit storage buffers (core in Vulkan 1.1)
    if (qs16.storageBuffer16BitAccess && api < VK_API_VERSION_1_1) {
        Log("[device] the game's Vulkan version is 1.0; FSR not available");
        return false;
    }
    if (qs16.storageBuffer16BitAccess) {
        if (auto* v11 = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES))
            fp.Set(&reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(v11)->storageBuffer16BitAccess);
        else if (auto* s = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES))
            fp.Set(&reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(s)->storageBuffer16BitAccess);
        else {
            fp.s16.storageBuffer16BitAccess = VK_TRUE;
            fp.s16.pNext = const_cast<void*>(ci.pNext);
            ci.pNext = &fp.s16;
        }
        fp.summary += " storageBuffer16Bit";
    }
    // 3. half-precision maths (core in Vulkan 1.2, else VK_KHR_shader_float16_int8)
    if (f16Avail && qf16.shaderFloat16) {
        if (auto* v12 = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
            fp.Set(&reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(v12)->shaderFloat16);
        else if (auto* s = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES))
            fp.Set(&reinterpret_cast<VkPhysicalDeviceShaderFloat16Int8Features*>(s)->shaderFloat16);
        else {
            fp.f16.shaderFloat16 = VK_TRUE;
            fp.f16.pNext = const_cast<void*>(ci.pNext);
            ci.pNext = &fp.f16;
        }
        if (api < VK_API_VERSION_1_2 && !enabled(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME))
            exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        fp.summary += " shaderFloat16";
    }
    // 4. subgroup size control (core in Vulkan 1.3, else VK_EXT_subgroup_size_control); used on AMD
    if (sscAvail && qssc.subgroupSizeControl) {
        auto* v13 = api >= VK_API_VERSION_1_3 ? FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
                                              : nullptr;
        if (v13) {
            auto* f = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(v13);
            fp.Set(&f->subgroupSizeControl);
            if (qssc.computeFullSubgroups) fp.Set(&f->computeFullSubgroups);
        } else if (auto* s = FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES)) {
            auto* f = reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(s);
            fp.Set(&f->subgroupSizeControl);
            if (qssc.computeFullSubgroups) fp.Set(&f->computeFullSubgroups);
        } else {
            fp.ssc.subgroupSizeControl = VK_TRUE;
            fp.ssc.computeFullSubgroups = qssc.computeFullSubgroups;
            fp.ssc.pNext = const_cast<void*>(ci.pNext);
            ci.pNext = &fp.ssc;
        }
        if (api < VK_API_VERSION_1_3 && !enabled(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME))
            exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        fp.summary += " subgroupSizeControl";
    }
    return true;
}

std::string DriverVersion(const VkPhysicalDeviceProperties& p) {
    char b[48];
    uint32_t v = p.driverVersion;
    if (p.vendorID == 0x10DE)  // NVIDIA: 10.8.8.6 bits
        std::snprintf(b, sizeof b, "%u.%02u", (v >> 22) & 0x3ff, (v >> 14) & 0xff);
    else
        std::snprintf(b, sizeof b, "%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    return b;
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateDevice(VkPhysicalDevice physicalDevice,
                                                       const VkDeviceCreateInfo* pCreateInfo,
                                                       const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    auto* chain = (VkLayerDeviceCreateInfo*)pCreateInfo->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerDeviceCreateInfo*)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    VkLayerDeviceLink* nextLink = chain->u.pLayerInfo;  // layers below advance it again; restored for a retry

    InstanceData* inst = GetInstance(Key(physicalDevice));
    auto createFn = (PFN_vkCreateDevice)gipa(inst ? inst->instance : VK_NULL_HANDLE, "vkCreateDevice");

    VkPhysicalDeviceProperties props{};
    if (inst && inst->GetPhysicalDeviceProperties) inst->GetPhysicalDeviceProperties(physicalDevice, &props);
    bool nvidia = props.vendorID == 0x10DE;
    UpscalerPref pref = g_cfg.upscaler;
    bool wantDlss = nvidia && pref != UpscalerPref::Fsr && pref != UpscalerPref::Off;
    bool wantFsr = pref != UpscalerPref::Dlss && pref != UpscalerPref::Off;
    Log("[device] GPU '%s' (vendor 0x%04x, driver %s, Vulkan %u.%u)", props.deviceName, props.vendorID,
        DriverVersion(props).c_str(), VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));

    std::vector<const char*> exts(pCreateInfo->ppEnabledExtensionNames,
                                  pCreateInfo->ppEnabledExtensionNames + pCreateInfo->enabledExtensionCount);
    std::set<std::string> supported;
    if (inst && inst->EnumerateDeviceExtensionProperties) {
        uint32_t n = 0;
        inst->EnumerateDeviceExtensionProperties(physicalDevice, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> eprops(n);
        inst->EnumerateDeviceExtensionProperties(physicalDevice, nullptr, &n, eprops.data());
        for (auto& p : eprops) supported.insert(p.extensionName);
    }
    VkDeviceCreateInfo ci = *pCreateInfo;
    // Add the device extensions NGX needs (only those the GPU supports).
    bool addedBda = false, addedBdaExt = false;
    unsigned int ni = 0, nd = 0;
    const char** iexts = nullptr;
    const char** dexts = nullptr;
    if (wantDlss && NVSDK_NGX_SUCCEED(NVSDK_NGX_VULKAN_RequiredExtensions(&ni, &iexts, &nd, &dexts)))
        for (unsigned i = 0; i < nd; ++i) {
            if (std::any_of(exts.begin(), exts.end(), [&](const char* e) { return !std::strcmp(e, dexts[i]); }))
                continue;
            if (!supported.count(dexts[i])) {
                Log("[device] DLSS wants %s but the GPU doesn't offer it", dexts[i]);
                continue;
            }
            exts.push_back(dexts[i]);
            if (!std::strcmp(dexts[i], VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) addedBda = true;
            if (!std::strcmp(dexts[i], VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)) addedBdaExt = true;
            Log("[device] + %s (for DLSS)", dexts[i]);
        }
    // DLSS 5 neural rendering (NGX feature 18), which add-ons such as RenoDX's run on this device through
    // ReShade on top of the layer's DLSS, also needs VK_KHR_push_descriptor; without it the feature
    // fails to create (NGX "platform error"). Harmless otherwise: nothing has to use it.
    if (wantDlss && g_cfg.nrExtensions)
        for (const char* e : {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME}) {
            if (std::any_of(exts.begin(), exts.end(), [&](const char* x) { return !std::strcmp(x, e); })) continue;
            if (!supported.count(e)) continue;
            exts.push_back(e);
            Log("[device] + %s (for DLSS 5 neural rendering add-ons)", e);
        }
    // buffer_device_address needs its feature switched on as well
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    if (addedBda) {
        bool present = false;
        for (auto* p = (const VkBaseInStructure*)pCreateInfo->pNext; p; p = p->pNext)
            if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES ||
                p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
                present = true;
        if (!present) {
            bda.bufferDeviceAddress = VK_TRUE;
            bda.pNext = const_cast<void*>(ci.pNext);
            ci.pNext = &bda;
        }
    }
    // NGX asks for the EXT version on a Vulkan 1.1 game; it has its own feature structure (another sType),
    // and NGX calls vkGetBufferDeviceAddressEXT, which needs the feature on (validation error otherwise).
    VkPhysicalDeviceBufferDeviceAddressFeaturesEXT bdaExt{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT};
    if (addedBdaExt && !addedBda &&
        !FindInChain(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT) &&
        !FindInChain(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) &&
        !FindInChain(pCreateInfo->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)) {
        bdaExt.bufferDeviceAddress = VK_TRUE;
        bdaExt.pNext = const_cast<void*>(ci.pNext);
        ci.pNext = &bdaExt;
        Log("[device] bufferDeviceAddress feature switched on (for DLSS)");
    }
    // gpu_crash_info: checkpoints (NVIDIA) and the fault report (VK_EXT_device_fault), where offered
    auto hasExt = [&](const char* n) {
        return std::any_of(exts.begin(), exts.end(), [&](const char* e) { return !std::strcmp(e, n); });
    };
    bool addCheckpoints = false, addFault = false;
    VkPhysicalDeviceFaultFeaturesEXT faultFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    bool crashInfo = g_cfg.gpuCrashInfo != 0;
    if (crashInfo) {
        addCheckpoints = supported.count(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME) &&
                         !hasExt(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        if (addCheckpoints) exts.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        if (supported.count(VK_EXT_DEVICE_FAULT_EXTENSION_NAME) && !hasExt(VK_EXT_DEVICE_FAULT_EXTENSION_NAME) &&
            inst && inst->GetPhysicalDeviceFeatures2 &&
            !FindInChain(ci.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT)) {
            VkPhysicalDeviceFaultFeaturesEXT q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &q;
            inst->GetPhysicalDeviceFeatures2(physicalDevice, &f2);
            if (q.deviceFault) {
                addFault = true;
                exts.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
                faultFeat.deviceFault = VK_TRUE;
                faultFeat.pNext = const_cast<void*>(ci.pNext);
                ci.pNext = &faultFeat;
            }
        }
    }
    FeaturePatch fp;
    size_t extsBeforeFsr = exts.size();
    bool fsrFeatures = wantFsr && inst && AddFsrFeatures(inst, physicalDevice, ci, exts, supported, fp);
    for (size_t i = extsBeforeFsr; i < exts.size(); ++i) Log("[device] + %s (for FSR)", exts[i]);
    if (!fp.summary.empty()) Log("[device] features for FSR:%s", fp.summary.c_str());
    ci.enabledExtensionCount = (uint32_t)exts.size();
    ci.ppEnabledExtensionNames = exts.data();

    VkResult r = createFn(physicalDevice, &ci, pAllocator, pDevice);
    fp.Restore();
    bool extrasOk = true;
    if (r != VK_SUCCESS) {
        Log("[device] creation with the upscalers' extensions/features failed (%d); retrying without", (int)r);
        chain->u.pLayerInfo = nextLink;
        r = createFn(physicalDevice, pCreateInfo, pAllocator, pDevice);
        extrasOk = false;
    }
    if (r != VK_SUCCESS) return r;

    DeviceData* d;
    {
        std::lock_guard<std::mutex> lk(g_lock);
        d = &g_devices[Key(*pDevice)];
        g_deviceGen.fetch_add(1, std::memory_order_release);
    }
    d->device = *pDevice;
    d->physicalDevice = physicalDevice;
    d->instance = inst;
    d->GetDeviceProcAddr = gdpa;
#define X(name) d->name = (PFN_vk##name)gdpa(*pDevice, "vk" #name);
    DEVICE_HOOKS(X)
    DEVICE_CALLS(X)
#undef X
    d->checkpoints = extrasOk && addCheckpoints && d->CmdSetCheckpointNV && d->GetQueueCheckpointDataNV;
    d->deviceFault = extrasOk && addFault && d->GetDeviceFaultInfoEXT;
    if (crashInfo)
        Log("[device] GPU crash info: checkpoints %s, fault report %s", d->checkpoints ? "on" : "not offered",
            d->deviceFault ? "on" : "not offered");
    {
        TLock lk(g_t);
        if (!g_dlss.dev) {
            g_dlss.dev = d;
            const char* off = std::getenv("TF3_DLSS_OFF");
            g_dlss.enabled = g_cfg.enabled != 0 && !(off && *off == '1');
            if (!nvidia) g_dlss.why = "not an NVIDIA GPU";
            else if (pref == UpscalerPref::Fsr || pref == UpscalerPref::Off) g_dlss.why = "not used (upscaler setting)";
            else if (!extrasOk || !inst) g_dlss.why = "the Vulkan extensions DLSS needs couldn't be enabled";
            else InitNgx(d);
            // FSR only on a device created with its features (see AddFsrFeatures)
            g_fsr.deviceReady = fsrFeatures && extrasOk;
            if (!wantFsr) g_fsr.why = "not set up: the game was started with upscaler=dlss or off";
            else if (!g_fsr.deviceReady) g_fsr.why = "the device features FSR needs couldn't be enabled";
            Backend b = ChooseBackend();
            Log("[upscale] upscaler setting '%s' -> %s; upscaling is %s (Ctrl+Shift+D toggles with debug_keys=1)", PrefName(pref),
                BackendName(b), g_dlss.enabled ? "ON" : "OFF");
            if (b == Backend::None) WriteStatus(NoUpscalerReason());
        }
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL tf3_DestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    DeviceData* d = GetDevice(Key(device));
    if (!d) return;
    PFN_vkDestroyDevice fn = d->DestroyDevice;
    {
        TLock lk(g_t);
        if (g_dlss.dev == d) {
            WaitIdle(d, "device destroyed");
            RunRetired(d, true);
            DestroyFsr(d);
            DestroyGpuPerf(d);
            // With frame generation, Streamline has already shut down and taken NGX (process-wide, shared
            // with it) down too: our feature was released before that (tf3dlss_FgBeforeShutdown), and NGX
            // must not be called any more.
            if (!g_ngxGone) {
                if (g_dlss.handle) NVSDK_NGX_VULKAN_ReleaseFeature(g_dlss.handle);
                if (g_dlss.params) NVSDK_NGX_VULKAN_DestroyParameters(g_dlss.params);
                if (g_dlss.ngxInited) NVSDK_NGX_VULKAN_Shutdown1(device);
            }
            g_dlss = Dlss{};
            g_top = TopFns{};
        }
    }
    Log("[device] destroyed after %llu frames (last upscaled frame %lld, FSR dispatches %llu)",
        (unsigned long long)g_frame, g_lastDlssFrame == UINT64_MAX ? -1LL : (long long)g_lastDlssFrame,
        (unsigned long long)g_fsr.dispatches);
    {
        std::lock_guard<std::mutex> lk(g_lock);
        g_devices.erase(Key(device));
        g_deviceGen.fetch_add(1, std::memory_order_release);
    }
    fn(device, pAllocator);
}

// =============================================================================================
// Shaders and pipelines
// =============================================================================================
// Which vertex inputs (Location-decorated Input variables) the value written to gl_Position depends
// on. A conservative backward data-flow walk over the SPIR-V: loads, stores, access chains (with
// their indices), function calls (arguments, parameters, return values) and all value operands.
// Used to find the position attribute when the shader doesn't name it attrPosition, or to check the
// name. Returns false if the shader doesn't write gl_Position.
bool TracePositionInputs(const uint32_t* w, size_t words, const std::unordered_map<uint32_t, std::string>& names,
                         const std::unordered_map<uint32_t, int>& locs, std::vector<std::pair<int, std::string>>& out) {
    const uint32_t kPos = 0xffffffffu;  // pseudo node: gl_Position
    std::unordered_map<uint32_t, uint32_t> varStorage;          // OpVariable -> storage class
    std::unordered_map<uint32_t, uint32_t> varType;             // OpVariable -> its pointer type
    std::unordered_map<uint32_t, uint32_t> ptrPointee;          // OpTypePointer -> pointee type
    std::unordered_map<uint32_t, uint32_t> constVal;            // 32-bit OpConstant values
    std::unordered_map<uint32_t, uint32_t> root;                // pointer -> the variable it points into
    std::unordered_map<uint32_t, uint32_t> firstIndex;          // access chain -> its first index id
    std::unordered_map<uint32_t, std::vector<uint32_t>> acIdx;  // access chain -> all index ids on the way
    std::unordered_map<uint32_t, std::vector<uint32_t>> deps;   // node -> nodes its value comes from
    std::unordered_map<uint32_t, std::vector<uint32_t>> params, rets;
    struct Call { uint32_t result, func; std::vector<uint32_t> args; };
    std::vector<Call> calls;
    uint32_t posVar = 0;                   // variable decorated BuiltIn Position (old style)
    uint32_t perVertexType = 0, posMember = 0;  // gl_PerVertex block and its Position member
    uint32_t curFunc = 0;
    bool inBody = false;
    auto rootOf = [&](uint32_t id) {
        auto it = root.find(id);
        return it == root.end() ? id : it->second;
    };
    static const std::unordered_set<uint32_t> kNoResult = {0,   8,   62,  63,  64,  99,  218, 219, 220, 221, 224,
                                                           225, 228, 246, 247, 249, 250, 251, 252, 253, 254, 255,
                                                           256, 257, 317, 4416, 5380};
    for (size_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > words) return false;
        const uint32_t* a = w + i;
        switch (op) {
            case 71:  // OpDecorate id BuiltIn Position
                if (n >= 4 && a[2] == 11 && a[3] == 0) posVar = a[1];
                break;
            case 72:  // OpMemberDecorate struct member BuiltIn Position
                if (n >= 5 && a[3] == 11 && a[4] == 0) { perVertexType = a[1]; posMember = a[2]; }
                break;
            case 32:  // OpTypePointer id storage type
                if (n >= 4) ptrPointee[a[1]] = a[3];
                break;
            case 43:  // OpConstant type id value
                if (n == 4) constVal[a[2]] = a[3];
                break;
            case 54:  // OpFunction
                inBody = true;
                curFunc = a[2];
                break;
            case 56:  // OpFunctionEnd
                inBody = false;
                break;
            default: break;
        }
        if (op == 59 && n >= 4) {  // OpVariable type id storage
            varStorage[a[2]] = a[3];
            varType[a[2]] = a[1];
            root[a[2]] = a[2];
        }
        if (!inBody || op == 54 || op == 56 || op == 59) { i += n; continue; }
        switch (op) {
            case 55: params[curFunc].push_back(a[2]); root[a[2]] = a[2]; break;  // OpFunctionParameter
            case 65: case 66: case 67: case 70: {  // access chains: type id base indices...
                uint32_t base = a[3];
                root[a[2]] = rootOf(base);
                std::vector<uint32_t> idx = acIdx.count(base) ? acIdx[base] : std::vector<uint32_t>{};
                uint32_t firstAt = (op == 67 || op == 70) ? 5 : 4;  // Ptr chains have an element operand first
                for (uint32_t k = 4; k < n; ++k) idx.push_back(a[k]);
                acIdx[a[2]] = idx;
                if (firstIndex.count(base)) firstIndex[a[2]] = firstIndex[base];
                else if (n > firstAt) firstIndex[a[2]] = a[firstAt];
                break;
            }
            case 61: {  // OpLoad type id ptr
                auto& dv = deps[a[2]];
                dv.push_back(rootOf(a[3]));
                if (acIdx.count(a[3])) dv.insert(dv.end(), acIdx[a[3]].begin(), acIdx[a[3]].end());
                break;
            }
            case 62: {  // OpStore ptr obj
                uint32_t r = rootOf(a[1]), node = r;
                if (r == posVar) node = kPos;
                else if (perVertexType && varStorage.count(r) && varStorage[r] == 3 &&
                         ptrPointee[varType[r]] == perVertexType) {  // the gl_PerVertex output block
                    auto fi = firstIndex.find(a[1]);
                    if (fi != firstIndex.end()) {
                        auto c = constVal.find(fi->second);
                        if (c != constVal.end() && c->second == posMember) node = kPos;
                    } else if (a[1] == r) node = kPos;  // whole block stored
                }
                auto& dv = deps[node];
                dv.push_back(a[2]);
                if (acIdx.count(a[1])) dv.insert(dv.end(), acIdx[a[1]].begin(), acIdx[a[1]].end());
                break;
            }
            case 63: deps[rootOf(a[1])].push_back(rootOf(a[2])); break;  // OpCopyMemory target source
            case 57: {  // OpFunctionCall type id func args...
                Call c{a[2], a[3], {}};
                for (uint32_t k = 4; k < n; ++k) c.args.push_back(a[k]);
                calls.push_back(c);
                break;
            }
            case 254: rets[curFunc].push_back(a[1]); break;  // OpReturnValue
            case 81: deps[a[2]].push_back(a[3]); break;     // OpCompositeExtract (rest are literals)
            case 82: deps[a[2]].push_back(a[3]); deps[a[2]].push_back(a[4]); break;  // OpCompositeInsert
            case 79: deps[a[2]].push_back(a[3]); deps[a[2]].push_back(a[4]); break;  // OpVectorShuffle
            case 12: for (uint32_t k = 5; k < n; ++k) deps[a[2]].push_back(a[k]); break;  // OpExtInst
            case 245: for (uint32_t k = 3; k + 1 < n; k += 2) deps[a[2]].push_back(a[k]); break;  // OpPhi
            case 248: break;  // OpLabel
            default:
                if (!kNoResult.count(op) && n >= 3)  // type id operands...: every operand may carry data
                    for (uint32_t k = 3; k < n; ++k) deps[a[2]].push_back(a[k]);
                break;
        }
        i += n;
    }
    for (const auto& c : calls) {
        auto& dv = deps[c.result];
        auto r = rets.find(c.func);
        if (r != rets.end()) dv.insert(dv.end(), r->second.begin(), r->second.end());
        auto p = params.find(c.func);
        if (p == params.end()) continue;
        for (size_t k = 0; k < c.args.size() && k < p->second.size(); ++k) {
            uint32_t arg = rootOf(c.args[k]), par = p->second[k];
            deps[par].push_back(arg);
            deps[arg].push_back(par);  // out/inout parameters write back into the argument
            if (acIdx.count(c.args[k])) deps[par].insert(deps[par].end(), acIdx[c.args[k]].begin(), acIdx[c.args[k]].end());
        }
    }
    if (!deps.count(kPos)) return false;
    std::unordered_set<uint32_t> seen{kPos};
    std::vector<uint32_t> todo{kPos};
    while (!todo.empty()) {
        uint32_t id = todo.back();
        todo.pop_back();
        auto vs = varStorage.find(id);
        if (vs != varStorage.end() && vs->second == 1) {  // Input variable
            auto l = locs.find(id);
            if (l != locs.end()) {
                auto nm = names.find(id);
                out.push_back({l->second, nm == names.end() ? std::string() : nm->second});
            }
        }
        auto d = deps.find(id);
        if (d == deps.end()) continue;
        for (uint32_t x : d->second)
            if (seen.insert(x).second) todo.push_back(x);
    }
    std::sort(out.begin(), out.end());
    return true;
}

// Finds the input locations of instAttrModel / attrPosition in a vertex shader (debug names are kept).
VsInfo ParseVertexShader(const uint32_t* w, size_t words) {
    VsInfo vi;
    if (words < 5 || w[0] != 0x07230203u) return vi;
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint32_t, int> locs;
    bool vertex = false;
    for (size_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffffu, n = w[i] >> 16;
        if (!n || i + n > words) break;
        if (op == 15 && n >= 2 && w[i + 1] == 0) vertex = true;  // OpEntryPoint Vertex
        else if (op == 5 && n >= 3) {                              // OpName
            const char* str = reinterpret_cast<const char*>(&w[i + 2]);
            names[w[i + 1]] = std::string(str, strnlen(str, (n - 2) * 4));
        } else if (op == 71 && n >= 4 && w[i + 2] == 30)  // OpDecorate Location
            locs[w[i + 1]] = (int)w[i + 3];
        i += n;
    }
    if (!vertex) return vi;
    {   // a short tag: the "interesting" input/output names, to tell shaders apart in the draw log
        std::string tag;
        for (auto& [id, nm] : names) {
            if (locs.find(id) == locs.end()) continue;
            if (nm.rfind("attr", 0) == 0 || nm.rfind("instAttr", 0) == 0) {
                if (tag.size() < 120) tag += (tag.empty() ? "" : ",") + nm;
            }
        }
        vi.tag = tag;
    }
    static int namesLogged = 0;
    bool hasModel = false;
    for (auto& [id, nm] : names) if (nm == "instAttrModel") hasModel = true;
    if (hasModel && namesLogged < 2) {
        ++namesLogged;
        std::string list;
        for (auto& [id, nm] : names) {
            auto l = locs.find(id);
            if (l != locs.end()) list += " " + nm + "@" + std::to_string(l->second);
        }
        Log("[obj] vertex inputs/outputs with locations:%s", list.c_str());
    }
    for (auto& [id, nm] : names) {
        if (nm == "u_skinned" || nm == "Skinned") vi.skinned = true;
        auto l = locs.find(id);
        if (l == locs.end()) continue;
        if (nm == "instAttrModel") vi.mdlLoc = l->second;
        else if (nm == "attrPosition") vi.posLoc = l->second;
        else if (nm == "attrInfluence") vi.inflLoc = l->second;
    }
    if (vi.mdlLoc >= 0 || vi.skinned) vi.traced = TracePositionInputs(w, words, names, locs, vi.posInputs);
    return vi;
}


// Names of a shader's textures, uniform blocks and push constants (from the SPIR-V debug names), to
// recognise fragment shaders in the draw log, e.g. "colorTex,waterDepthTex,u_water,...". Empty if
// the module has no names.
std::string ShaderResourceNames(const uint32_t* w, size_t words) {
    if (words < 5 || w[0] != 0x07230203) return {};
    std::unordered_map<uint32_t, std::string> names;
    std::vector<uint32_t> vars;
    for (size_t i = 5; i < words;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (n == 0 || i + n > words) break;
        if (op == 5 && n >= 3)  // OpName id "name"
            names[w[i + 1]] = std::string(reinterpret_cast<const char*>(&w[i + 2]),
                                          strnlen(reinterpret_cast<const char*>(&w[i + 2]), (n - 2) * 4));
        else if (op == 59 && n >= 4) {  // OpVariable type id storage
            uint32_t sc = w[i + 3];
            if (sc == 0 || sc == 2 || sc == 9 || sc == 12) vars.push_back(w[i + 2]);  // uniform/push/storage
        }
        i += n;
    }
    std::string out;
    int count = 0;
    for (uint32_t id : vars) {
        auto it = names.find(id);
        if (it == names.end() || it->second.empty()) continue;
        if (count++ == 8) { out += ",..."; break; }
        out += (out.empty() ? "" : ",") + it->second;
    }
    return out;
}

// {set, binding} of the resource variable called `name`, if the module has one.
bool FindResourceBinding(const uint32_t* w, size_t words, const char* name, uint32_t& set, uint32_t& binding) {
    if (words < 5 || w[0] != 0x07230203) return false;
    uint32_t id = 0;
    std::unordered_map<uint32_t, uint32_t> sets, bindings;
    for (size_t i = 5; i < words;) {
        uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (n == 0 || i + n > words) break;
        if (op == 5 && n >= 3 &&  // OpName id "name"
            !std::strncmp(reinterpret_cast<const char*>(&w[i + 2]), name, (n - 2) * 4) &&
            strnlen(reinterpret_cast<const char*>(&w[i + 2]), (n - 2) * 4) == std::strlen(name))
            id = w[i + 1];
        else if (op == 71 && n >= 4) {  // OpDecorate target DescriptorSet (34) / Binding (33) value
            if (w[i + 2] == 34) sets[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == 33) bindings[w[i + 1]] = w[i + 3];
        }
        i += n;
    }
    if (!id || !bindings.count(id)) return false;
    set = sets.count(id) ? sets[id] : 0;
    binding = bindings[id];
    return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pInfo,
                                                             const VkAllocationCallbacks* pAllocator,
                                                             VkShaderModule* pModule) {
    VkResult r = GetDevice(Key(device))->CreateShaderModule(device, pInfo, pAllocator, pModule);
    if (r == VK_SUCCESS) {
        PerfScope ps(kPerfCreate);
        VsInfo vi = ParseVertexShader(pInfo->pCode, pInfo->codeSize / 4);
        if (!vi.tag.empty()) {
            TLock lk(g_t);
            g_moduleTag[*pModule] = vi.tag;
        }
        std::string res = ShaderResourceNames(pInfo->pCode, pInfo->codeSize / 4);
        if (!res.empty()) {
            TLock lk(g_t);
            g_moduleRes[*pModule] = res;
        }
        if (vi.mdlLoc >= 0 || vi.skinned) {
            TLock lk(g_t);
            g_vsInfo[*pModule] = vi;
            static int logged = 0;
            if (logged++ < 4)
                Log("[probe] vertex shader %s: instAttrModel at location %d, attrPosition at location %d%s",
                    H(*pModule).c_str(), vi.mdlLoc, vi.posLoc, vi.skinned ? ", skinned" : "");
        }
        uint32_t cSet = 0, cBinding = 0;
        if (FindResourceBinding(pInfo->pCode, pInfo->codeSize / 4, "colorMapDepthTex", cSet, cBinding)) {
            TLock lk(g_t);
            g_moduleContour[*pModule] = {cSet, cBinding};
            static int logged = 0;
            if (logged++ < 4)
                Log("[contour] shader %s reads colorMapDepthTex at set %u binding %u", H(*pModule).c_str(), cSet,
                    cBinding);
        }
        Kind k = Classify(pInfo->pCode, pInfo->codeSize);
        if (k != Kind::Other) {
            TLock lk(g_t);
            g_moduleKind[*pModule] = k;
            Log("[shader] module %s = %s", H(*pModule).c_str(), KindName(k));
        }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL tf3_DestroyShaderModule(VkDevice device, VkShaderModule module,
                                                          const VkAllocationCallbacks* pAllocator) {
    {
        TLock lk(g_t);
        g_moduleKind.erase(module);
        g_moduleContour.erase(module);
    }
    GetDevice(Key(device))->DestroyShaderModule(device, module, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                  const VkGraphicsPipelineCreateInfo* pInfos,
                                                                  const VkAllocationCallbacks* pAllocator,
                                                                  VkPipeline* pPipelines) {
    // Viewport jitter needs the viewport to be dynamic state; make it so where the game baked it in.
    std::optional<PerfScope> ps(std::in_place, kPerfCreate);
    std::vector<VkGraphicsPipelineCreateInfo> infos(pInfos, pInfos + count);
    std::vector<VkPipelineDynamicStateCreateInfo> dyn(count);
    std::vector<std::vector<VkDynamicState>> dynList(count);
    std::vector<PipeViewport> pvp(count);
    std::vector<VkPipelineDepthStencilStateCreateInfo> dss(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto& ci = infos[i];
        // The hover highlight (fill + outline lines) is plain coloured geometry that writes stencil and
        // also depth, stamping its shape into the depth buffer the motion vectors are computed from:
        // the ground around a highlighted object then gets the wrong motion and DLSS smears it.
        // Such overlays don't need depth writes, so turn them off.
        if (g_cfg.fixHighlightDepth && ci.pDepthStencilState && ci.pDepthStencilState->depthWriteEnable &&
            ci.pDepthStencilState->stencilTestEnable &&
            (ci.pDepthStencilState->front.passOp != VK_STENCIL_OP_KEEP ||
             ci.pDepthStencilState->back.passOp != VK_STENCIL_OP_KEEP)) {
            std::string tag;
            {
                TLock lk(g_t);
                for (uint32_t k = 0; k < ci.stageCount; ++k)
                    if (ci.pStages[k].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                        auto t = g_moduleTag.find(ci.pStages[k].module);
                        if (t != g_moduleTag.end()) tag = t->second;
                    }
            }
            if (tag.find("attrColor") != std::string::npos && tag.find("instAttrModel") == std::string::npos) {
                dss[i] = *ci.pDepthStencilState;
                dss[i].depthWriteEnable = VK_FALSE;
                ci.pDepthStencilState = &dss[i];
                Log("[highlight] overlay pipeline (vs %s): depth writes turned off", tag.c_str());
            }
        }
        bool dynVp = false;
        if (ci.pDynamicState)
            for (uint32_t k = 0; k < ci.pDynamicState->dynamicStateCount; ++k)
                if (ci.pDynamicState->pDynamicStates[k] == VK_DYNAMIC_STATE_VIEWPORT) dynVp = true;
        pvp[i].dynamic = dynVp;
        bool discard = ci.pRasterizationState && ci.pRasterizationState->rasterizerDiscardEnable;
        if (!dynVp && !discard && ci.pViewportState && ci.pViewportState->viewportCount == 1 &&
            ci.pViewportState->pViewports) {
            if (ci.pDynamicState) {
                dyn[i] = *ci.pDynamicState;
                dynList[i].assign(ci.pDynamicState->pDynamicStates,
                                  ci.pDynamicState->pDynamicStates + ci.pDynamicState->dynamicStateCount);
            } else
                dyn[i] = VkPipelineDynamicStateCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dynList[i].push_back(VK_DYNAMIC_STATE_VIEWPORT);
            dyn[i].dynamicStateCount = (uint32_t)dynList[i].size();
            dyn[i].pDynamicStates = dynList[i].data();
            ci.pDynamicState = &dyn[i];
            pvp[i].dynamic = pvp[i].patched = true;
            pvp[i].staticVp = ci.pViewportState->pViewports[0];
        }
    }
    ps.reset();  // the driver's time isn't ours
    VkResult r = GetDevice(Key(device))->CreateGraphicsPipelines(device, cache, count, infos.data(), pAllocator, pPipelines);
    if (r != VK_SUCCESS) return r;
    ps.emplace(kPerfCreate);
    TLock lk(g_t);
    for (uint32_t i = 0; i < count; ++i)
        if (pPipelines[i]) g_pipeVp[pPipelines[i]] = pvp[i];
    for (uint32_t i = 0; i < count; ++i) {
        if (!pPipelines[i]) continue;
        const auto& ci = pInfos[i];
        PipeState st;
        if (ci.pColorBlendState)
            for (uint32_t a = 0; a < ci.pColorBlendState->attachmentCount; ++a) {
                st.colorMask |= ci.pColorBlendState->pAttachments[a].colorWriteMask;
                st.blend |= ci.pColorBlendState->pAttachments[a].blendEnable != 0;
                ++st.attachments;
            }
        if (ci.pDepthStencilState) {
            st.depthTest = ci.pDepthStencilState->depthTestEnable;
            st.depthWrite = ci.pDepthStencilState->depthWriteEnable;
            st.depthOp = ci.pDepthStencilState->depthCompareOp;
            st.stencil = ci.pDepthStencilState->stencilTestEnable;
            st.stencilPass = ci.pDepthStencilState->front.passOp;
        }
        if (ci.pRasterizationState) st.cull = ci.pRasterizationState->cullMode;
        if (ci.pInputAssemblyState) st.topology = ci.pInputAssemblyState->topology;
        for (uint32_t k = 0; k < ci.stageCount; ++k)
            if (ci.pStages[k].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                auto t = g_moduleTag.find(ci.pStages[k].module);
                if (t != g_moduleTag.end()) st.vsNames = t->second;
            } else if (ci.pStages[k].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                auto t = g_moduleRes.find(ci.pStages[k].module);
                if (t != g_moduleRes.end()) st.fsNames = t->second;
            }
        g_pipeState[pPipelines[i]] = st;
    }
    static int vtxLogged = 0;
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t s = 0; s < pInfos[i].stageCount; ++s) {
            const auto& st = pInfos[i].pStages[s];
            if (st.stage == VK_SHADER_STAGE_VERTEX_BIT) {
                auto vi = g_vsInfo.find(st.module);
                const VkPipelineVertexInputStateCreateInfo* vis = pInfos[i].pVertexInputState;
                if (vi == g_vsInfo.end() || !vis) continue;
                PipeVtx pv;
                pv.skinned = vi->second.skinned;
                if (pInfos[i].pInputAssemblyState) {
                    pv.topology = pInfos[i].pInputAssemblyState->topology;
                    pv.primitiveRestart = pInfos[i].pInputAssemblyState->primitiveRestartEnable;
                }
                // Position: an input the shader's gl_Position actually depends on (SPIR-V trace) that is a
                // per-vertex float3/float4 attribute outside the model matrix. attrPosition if it's one of
                // them, else the only one named *pos*, else the only one. Ambiguous -> no object motion
                // for this pipeline (a wrong guess draws stray triangles into the motion vectors).
                int posLoc = vi->second.posLoc;
                auto perVertexFloat = [&](int loc) {
                    if (vi->second.mdlLoc >= 0 && loc >= vi->second.mdlLoc && loc <= vi->second.mdlLoc + 3) return false;
                    for (uint32_t a = 0; a < vis->vertexAttributeDescriptionCount; ++a) {
                        const auto& ad = vis->pVertexAttributeDescriptions[a];
                        if ((int)ad.location != loc || FormatComps(ad.format) < 3) continue;
                        for (uint32_t b = 0; b < vis->vertexBindingDescriptionCount; ++b)
                            if (vis->pVertexBindingDescriptions[b].binding == ad.binding)
                                return vis->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_VERTEX;
                    }
                    return false;
                };
                if (vi->second.traced) {
                    std::vector<std::pair<int, std::string>> cands;
                    for (const auto& c : vi->second.posInputs)
                        if (perVertexFloat(c.first)) cands.push_back(c);
                    int byName = -1, posNamed = -1, posNamedCount = 0;
                    for (const auto& c : cands) {
                        if (c.second == "attrPosition") byName = c.first;
                        std::string lower = c.second;
                        for (auto& ch : lower) ch = (char)std::tolower((unsigned char)ch);
                        if (lower.find("pos") != std::string::npos) { posNamed = c.first; ++posNamedCount; }
                    }
                    int chosen = byName >= 0 ? byName : posNamedCount == 1 ? posNamed
                                                      : cands.size() == 1 ? cands[0].first : -1;
                    static int traceLogged = 0;
                    if ((chosen != posLoc || chosen < 0) && traceLogged < 12) {
                        ++traceLogged;
                        std::string list;
                        for (const auto& c : vi->second.posInputs)
                            list += " " + (c.second.empty() ? std::string("?") : c.second) + "@" + std::to_string(c.first);
                        Log("[obj] pipeline %s: gl_Position reads%s; position %s (by name: %d)", H(pPipelines[i]).c_str(),
                            list.empty() ? " nothing from vertex inputs" : list.c_str(),
                            chosen >= 0 ? ("at location " + std::to_string(chosen)).c_str() : "unclear, no object motion",
                            posLoc);
                    }
                    posLoc = chosen;
                } else if (posLoc < 0) {
                    for (uint32_t a = 0; a < vis->vertexAttributeDescriptionCount; ++a) {
                        const auto& ad = vis->pVertexAttributeDescriptions[a];
                        int col = (int)ad.location - vi->second.mdlLoc;
                        if (vi->second.mdlLoc >= 0 && col >= 0 && col <= 3) continue;
                        if (!FormatComps(ad.format)) continue;
                        bool perVertex = false;
                        for (uint32_t b = 0; b < vis->vertexBindingDescriptionCount; ++b)
                            if (vis->pVertexBindingDescriptions[b].binding == ad.binding)
                                perVertex = vis->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_VERTEX;
                        if (perVertex && (posLoc < 0 || (int)ad.location < posLoc)) posLoc = (int)ad.location;
                    }
                }
                for (uint32_t a = 0; a < vis->vertexAttributeDescriptionCount; ++a) {
                    const auto& ad = vis->pVertexAttributeDescriptions[a];
                    if ((int)ad.location == posLoc) {
                        pv.posBinding = ad.binding;
                        pv.posFormat = ad.format;
                        pv.posOffset = ad.offset;
                    }
                    int col = (int)ad.location - vi->second.mdlLoc;
                    if (vi->second.mdlLoc < 0 || col < 0 || col > 3) continue;
                    if (col == 0) {
                        pv.hasMdl = true;
                        pv.mdlBinding = ad.binding;
                        pv.fmt = ad.format;
                        pv.comps = FormatComps(ad.format);
                    }
                    pv.colOffset[col] = ad.offset;
                    pv.cols = std::max(pv.cols, (uint32_t)col + 1);
                }
                for (uint32_t b = 0; b < vis->vertexBindingDescriptionCount; ++b) {
                    const auto& bd = vis->pVertexBindingDescriptions[b];
                    if (bd.binding == pv.posBinding) {
                        pv.posStride = bd.stride;
                        pv.posInstanceRate = bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
                    }
                    if (pv.hasMdl && bd.binding == pv.mdlBinding) {
                        pv.stride = bd.stride;
                        pv.instanceRate = bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
                    }
                }
                if (pv.skinned && vi->second.inflLoc >= 0) {  // where attrInfluence comes from
                    for (uint32_t a = 0; a < vis->vertexAttributeDescriptionCount; ++a) {
                        const auto& ad = vis->pVertexAttributeDescriptions[a];
                        if ((int)ad.location != vi->second.inflLoc) continue;
                        pv.inflBinding = ad.binding;
                        pv.inflFormat = ad.format;
                        pv.inflOffset = ad.offset;
                    }
                    for (uint32_t b = 0; b < vis->vertexBindingDescriptionCount; ++b) {
                        const auto& bd = vis->pVertexBindingDescriptions[b];
                        if (bd.binding == pv.inflBinding) {
                            pv.inflStride = bd.stride;
                            pv.inflInstanceRate = bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
                        }
                    }
                    static int skinLogged = 0;
                    if (skinLogged < 4) {
                        ++skinLogged;
                        Log("[skin] pipeline %s: position binding %d format %d, influences binding %d format %d "
                            "offset %u stride %u",
                            H(pPipelines[i]).c_str(), pv.posBinding == UINT32_MAX ? -1 : (int)pv.posBinding,
                            (int)pv.posFormat, pv.inflBinding == UINT32_MAX ? -1 : (int)pv.inflBinding,
                            (int)pv.inflFormat, pv.inflOffset, pv.inflStride);
                    }
                }
                g_pipeVtx[pPipelines[i]] = pv;
                if (vtxLogged < 8 && (pv.hasMdl || pv.skinned)) {
                    ++vtxLogged;
                    Log("[probe] pipeline %s: model matrix %s (binding %u, %s, stride %u, %u cols, format %d, "
                        "col offsets %u/%u/%u/%u), position binding %d%s",
                        H(pPipelines[i]).c_str(), pv.hasMdl ? "found" : "none", pv.mdlBinding,
                        pv.instanceRate ? "per instance" : "per vertex", pv.stride, pv.cols, (int)pv.fmt,
                        pv.colOffset[0], pv.colOffset[1], pv.colOffset[2], pv.colOffset[3],
                        pv.posBinding == UINT32_MAX ? -1 : (int)pv.posBinding, pv.skinned ? ", skinned" : "");
                }
                continue;
            }
            if (st.stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
            auto it = g_moduleKind.find(st.module);
            if (it == g_moduleKind.end()) continue;
            g_pipelineKind[pPipelines[i]] = it->second;
            Log("[pipeline] %s uses %s", H(pPipelines[i]).c_str(), KindName(it->second));
        }
    std::unique_lock<std::shared_mutex> pl(g_pipeInfoLock);
    for (uint32_t i = 0; i < count; ++i) {
        if (!pPipelines[i]) continue;
        auto info = std::make_unique<PipeInfo>();
        auto k = g_pipelineKind.find(pPipelines[i]);
        if (k != g_pipelineKind.end()) info->kind = k->second;
        info->vp = pvp[i];
        auto v = g_pipeVtx.find(pPipelines[i]);
        if (v != g_pipeVtx.end()) info->hasVtx = true, info->vtx = v->second;
        auto st = g_pipeState.find(pPipelines[i]);
        info->screenPass = st != g_pipeState.end() && !st->second.depthTest;
        info->layout = pInfos[i].layout;
        for (uint32_t k = 0; k < pInfos[i].stageCount; ++k)
            if (pInfos[i].pStages[k].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                auto c = g_moduleContour.find(pInfos[i].pStages[k].module);
                if (c != g_moduleContour.end() && c->second.first < 8) {
                    info->contourSet = (int)c->second.first;
                    info->contourBinding = c->second.second;
                }
            }
        g_pipeInfo[pPipelines[i]] = std::move(info);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL tf3_DestroyPipeline(VkDevice device, VkPipeline pipeline,
                                                     const VkAllocationCallbacks* pAllocator) {
    {
        TLock lk(g_t);
        g_pipelineKind.erase(pipeline);
        g_pipeVtx.erase(pipeline);
        g_pipeVp.erase(pipeline);
        g_pipeState.erase(pipeline);
        std::unique_lock<std::shared_mutex> pl(g_pipeInfoLock);
        g_pipeInfo.erase(pipeline);
        g_pipeInfoGen.fetch_add(1, std::memory_order_release);
    }
    GetDevice(Key(device))->DestroyPipeline(device, pipeline, pAllocator);
}

// =============================================================================================
// Texture LOD bias
// =============================================================================================
// DLSS renders at a lower resolution, so the GPU picks blurrier mip levels than the 4K output
// needs. "auto" uses log2(render width / display width) (-1 at 50%): NVIDIA's recommendation has an
// extra -1, but in TF3 that made cut-out textures (fences) shimmer under jitter. Applied to the game's
// material samplers when they are created: mipmapped, filtering, repeating texture coordinates
// (UI, shadow and post-processing samplers clamp or don't use mips, and are left alone).
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateSampler(VkDevice device, const VkSamplerCreateInfo* pInfo,
                                                       const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    VkSamplerCreateInfo info = *pInfo;
    float bias = 0.f;
    {
        TLock lk(g_t);
        // Only with an upscaler: the game's own FSR 1 doesn't recover the detail, it would just shimmer.
        if (!UpscalerExpected()) bias = 0.f;
        else if (g_cfg.mipBiasAuto) {
            if (g_sceneRenderW && g_swapExtent.width && g_sceneRenderW < g_swapExtent.width)
                bias = std::log2((float)g_sceneRenderW / (float)g_swapExtent.width);
        } else bias = g_cfg.mipBias;
        auto repeats = [](VkSamplerAddressMode m) {
            return m == VK_SAMPLER_ADDRESS_MODE_REPEAT || m == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        };
        bool material = info.maxLod > 0.5f && !info.compareEnable && info.minFilter == VK_FILTER_LINEAR &&
                        (repeats(info.addressModeU) || repeats(info.addressModeV) || info.anisotropyEnable);
        static uint64_t biased = 0, skipped = 0;
        if (bias != 0.f && material) {
            info.mipLodBias += bias;
            if (biased++ < 3 || biased % 100 == 0)
                Log("[lod] texture sampler %llu: LOD bias %+.2f (render %u / display %u)", (unsigned long long)biased,
                    bias, g_sceneRenderW, g_swapExtent.width);
        } else if (++skipped <= 3 && bias != 0.f)
            Log("[lod] sampler left alone (maxLod %.1f, address %d/%d, aniso %d)", info.maxLod, (int)info.addressModeU,
                (int)info.addressModeV, (int)info.anisotropyEnable);
    }
    return GetDevice(Key(device))->CreateSampler(device, &info, pAllocator, pSampler);
}

// =============================================================================================
// Images, views, framebuffers, render passes, swapchain
// =============================================================================================
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateImage(VkDevice device, const VkImageCreateInfo* pInfo,
                                                      const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    VkImageCreateInfo info = *pInfo;
    bool addedSampled = false;
    // DLSS reads depth in a shader, so large depth buffers need the SAMPLED usage bit.
    if (IsDepthFormat(info.format) && info.imageType == VK_IMAGE_TYPE_2D && info.extent.width >= 1000 &&
        (info.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) && !(info.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        addedSampled = true;
    }
    // Recordings (Ctrl+Shift+T, TF3_DLSS_CAPTURE) copy the depth and the upscaler's input colour out, which
    // needs TRANSFER_SRC. Only added when recordings are possible: players' images stay as the game made them.
    // contour_debug copies the game's depth copy for the contour lines (sampled, not an attachment) too.
    if (RecordingPossible() && info.imageType == VK_IMAGE_TYPE_2D && info.extent.width >= 1000 &&
        ((info.usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ||
         IsDepthFormat(info.format)) &&
        (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    DeviceData* d = GetDevice(Key(device));
    VkResult r = d->CreateImage(device, &info, pAllocator, pImage);
    if (r != VK_SUCCESS && addedSampled) {
        addedSampled = false;
        info = *pInfo;
        r = d->CreateImage(device, &info, pAllocator, pImage);
    }
    if (r == VK_SUCCESS && info.imageType == VK_IMAGE_TYPE_2D) {
        TLock lk(g_t);
        if (IsDepthFormat(info.format) && info.extent.width >= 1000 && info.extent.width != info.extent.height)
            g_sceneRenderW = info.extent.width;  // the game's render width (for the texture LOD bias)
        g_images[*pImage] = ImageInfo{info.extent.width, info.extent.height, info.format, info.usage, info.samples};
        g_layout[*pImage] = info.initialLayout;
        if (info.extent.width >= 1800 && info.arrayLayers == 1 && (info.usage & 0x30))  // render targets only
            Log("[image] %s%s%s", ImageDesc(*pImage).c_str(), addedSampled ? "  (+SAMPLED)" : "",
                info.samples > 1 ? ("  " + std::to_string((int)info.samples) + "x MSAA").c_str() : "");
    }
    return r;
}

// The game destroys its render targets when the resolution changes. Our views of them and every
// descriptor set using those views must go first: the driver may hand the same handle to the new
// image, and a stale view would then point at freed memory.
static VKAPI_ATTR void VKAPI_CALL tf3_DestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator) {
    DeviceData* d = GetDevice(Key(device));
    {
        TLock lk(g_t);
        auto ii = g_images.find(image);
        bool renderTarget = ii != g_images.end() && ii->second.w >= 1000 && ii->second.w != ii->second.h;
        auto dv = g_dlss.depthViews.find(image);
        if (dv != g_dlss.depthViews.end() || (renderTarget && !g_dlss.mvSets.empty())) {
            static int logged = 0;
            if (logged++ < 4) Log("[dlss] game destroyed render target %s; dropping our views of it", H(image).c_str());
            InvalidateViewCaches(d);
            if (dv != g_dlss.depthViews.end()) {
                d->DestroyImageView(d->device, dv->second, nullptr);
                g_dlss.depthViews.erase(dv);
            }
        }
        if (ii != g_images.end()) g_images.erase(ii);
        g_layout.erase(image);
        g_dlss.sceneDepthDraws.erase(image);
        if (g_dlss.sceneDepth == image) g_dlss.sceneDepth = VK_NULL_HANDLE;  // learned again next frame
        if (g_dlss.snapSrc == image) g_dlss.snapSrc = VK_NULL_HANDLE;
    }
    d->DestroyImage(device, image, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateImageView(VkDevice device, const VkImageViewCreateInfo* pInfo,
                                                          const VkAllocationCallbacks* pAllocator, VkImageView* pView) {
    VkResult r = GetDevice(Key(device))->CreateImageView(device, pInfo, pAllocator, pView);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_viewImage[*pView] = pInfo->image;
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* pInfo,
                                                            const VkAllocationCallbacks* pAllocator,
                                                            VkFramebuffer* pFb) {
    VkResult r = GetDevice(Key(device))->CreateFramebuffer(device, pInfo, pAllocator, pFb);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_fbViews[*pFb].assign(pInfo->pAttachments, pInfo->pAttachments + pInfo->attachmentCount);
    }
    return r;
}

// DLSS and the motion-vector pass read depth after the game's last depth render pass. If that pass
// ends with storeOp DONT_CARE the contents are undefined afterwards, so keep depth/stencil stored.
template <typename Desc>
std::vector<Desc> KeepDepth(const Desc* att, uint32_t count, int* changed) {
    std::vector<Desc> v(att, att + count);
    for (auto& a : v)
        if (IsDepthFormat(a.format) &&
            (a.storeOp != VK_ATTACHMENT_STORE_OP_STORE || (HasStencil(a.format) && a.stencilStoreOp != VK_ATTACHMENT_STORE_OP_STORE))) {
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            if (HasStencil(a.format)) a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
            ++*changed;
        }
    return v;
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* pInfo,
                                                           const VkAllocationCallbacks* pAllocator, VkRenderPass* pRp) {
    int changed = 0;
    auto atts = KeepDepth(pInfo->pAttachments, pInfo->attachmentCount, &changed);
    VkRenderPassCreateInfo info = *pInfo;
    info.pAttachments = atts.data();
    VkResult r = GetDevice(Key(device))->CreateRenderPass(device, &info, pAllocator, pRp);
    if (changed && r == VK_SUCCESS) Log("[renderpass] %s: depth storeOp forced to STORE", H(*pRp).c_str());
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        auto& rp = g_renderPasses[*pRp];
        rp.finalLayouts.clear();
        for (uint32_t i = 0; i < pInfo->attachmentCount; ++i) rp.finalLayouts.push_back(pInfo->pAttachments[i].finalLayout);
    }
    return r;
}
static void RecordRp2(const VkRenderPassCreateInfo2* pInfo, VkRenderPass rpH) {
    TLock lk(g_t);
    auto& rp = g_renderPasses[rpH];
    rp.finalLayouts.clear();
    for (uint32_t i = 0; i < pInfo->attachmentCount; ++i) rp.finalLayouts.push_back(pInfo->pAttachments[i].finalLayout);
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2* pInfo,
                                                            const VkAllocationCallbacks* pAllocator, VkRenderPass* pRp) {
    int changed = 0;
    auto atts = KeepDepth(pInfo->pAttachments, pInfo->attachmentCount, &changed);
    VkRenderPassCreateInfo2 info = *pInfo;
    info.pAttachments = atts.data();
    VkResult r = GetDevice(Key(device))->CreateRenderPass2(device, &info, pAllocator, pRp);
    if (r == VK_SUCCESS) RecordRp2(pInfo, *pRp);
    if (changed && r == VK_SUCCESS) Log("[renderpass] %s: depth storeOp forced to STORE", H(*pRp).c_str());
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateRenderPass2KHR(VkDevice device, const VkRenderPassCreateInfo2* pInfo,
                                                               const VkAllocationCallbacks* pAllocator,
                                                               VkRenderPass* pRp) {
    int changed = 0;
    auto atts = KeepDepth(pInfo->pAttachments, pInfo->attachmentCount, &changed);
    VkRenderPassCreateInfo2 info = *pInfo;
    info.pAttachments = atts.data();
    VkResult r = GetDevice(Key(device))->CreateRenderPass2KHR(device, &info, pAllocator, pRp);
    if (r == VK_SUCCESS) RecordRp2(pInfo, *pRp);
    if (changed && r == VK_SUCCESS) Log("[renderpass] %s: depth storeOp forced to STORE", H(*pRp).c_str());
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* pInfo,
                                                             const VkAllocationCallbacks* pAllocator,
                                                             VkSwapchainKHR* pSwapchain) {
    VkResult r = GetDevice(Key(device))->CreateSwapchainKHR(device, pInfo, pAllocator, pSwapchain);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_swapExtent = pInfo->imageExtent;
        Log("[swapchain] %ux%u format %d", pInfo->imageExtent.width, pInfo->imageExtent.height, (int)pInfo->imageFormat);
    }
    return r;
}

// =============================================================================================
// Buffers and mapped memory
// =============================================================================================
// The layer reads some of the game's buffers on the CPU (camera, instance data), through the pointers
// the game mapped. Handles are reused after they are destroyed or freed, so their entries must go with
// them: else a later buffer or allocation with the same handle would be read through a stale pointer.
static VKAPI_ATTR VkResult VKAPI_CALL tf3_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pInfo,
                                                         const VkAllocationCallbacks* pAllocator,
                                                         VkDeviceMemory* pMemory) {
    VkResult r = GetDevice(Key(device))->AllocateMemory(device, pInfo, pAllocator, pMemory);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_memSize[*pMemory] = pInfo->allocationSize;
        g_mapped.erase(*pMemory);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL tf3_FreeMemory(VkDevice device, VkDeviceMemory memory,
                                                 const VkAllocationCallbacks* pAllocator) {
    if (memory) {
        TLock lk(g_t);
        g_mapped.erase(memory);  // freeing unmaps it too
        g_memSize.erase(memory);
    }
    GetDevice(Key(device))->FreeMemory(device, memory, pAllocator);
}
static VKAPI_ATTR void VKAPI_CALL tf3_DestroyBuffer(VkDevice device, VkBuffer buffer,
                                                    const VkAllocationCallbacks* pAllocator) {
    if (buffer) {
        TLock lk(g_t);
        g_buffers.erase(buffer);
    }
    GetDevice(Key(device))->DestroyBuffer(device, buffer, pAllocator);
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_BindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                                           VkDeviceSize offset) {
    VkResult r = GetDevice(Key(device))->BindBufferMemory(device, buffer, memory, offset);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_buffers[buffer] = BufferInfo{memory, offset};
    }
    return r;
}
static void RecordBinds2(uint32_t count, const VkBindBufferMemoryInfo* p) {
    TLock lk(g_t);
    for (uint32_t i = 0; i < count; ++i) g_buffers[p[i].buffer] = BufferInfo{p[i].memory, p[i].memoryOffset};
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_BindBufferMemory2(VkDevice device, uint32_t count,
                                                            const VkBindBufferMemoryInfo* p) {
    VkResult r = GetDevice(Key(device))->BindBufferMemory2(device, count, p);
    if (r == VK_SUCCESS) RecordBinds2(count, p);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_BindBufferMemory2KHR(VkDevice device, uint32_t count,
                                                               const VkBindBufferMemoryInfo* p) {
    VkResult r = GetDevice(Key(device))->BindBufferMemory2KHR(device, count, p);
    if (r == VK_SUCCESS) RecordBinds2(count, p);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                                                    VkDeviceSize size, VkMemoryMapFlags flags, void** ppData) {
    VkResult r = GetDevice(Key(device))->MapMemory(device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        auto ms = g_memSize.find(memory);
        VkDeviceSize end = size != VK_WHOLE_SIZE ? offset + size : ms != g_memSize.end() ? ms->second : offset;
        g_mapped[memory] = Mapping{static_cast<char*>(*ppData), offset, size, end};
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL tf3_UnmapMemory(VkDevice device, VkDeviceMemory memory) {
    {
        TLock lk(g_t);
        g_mapped.erase(memory);
    }
    GetDevice(Key(device))->UnmapMemory(device, memory);
}

// =============================================================================================
// Descriptor sets
// =============================================================================================
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateDescriptorSetLayout(VkDevice device,
                                                                    const VkDescriptorSetLayoutCreateInfo* pInfo,
                                                                    const VkAllocationCallbacks* pAllocator,
                                                                    VkDescriptorSetLayout* pLayout) {
    VkResult r = GetDevice(Key(device))->CreateDescriptorSetLayout(device, pInfo, pAllocator, pLayout);
    if (r == VK_SUCCESS) {
        std::vector<LayoutBinding> b;
        for (uint32_t i = 0; i < pInfo->bindingCount; ++i)
            b.push_back({pInfo->pBindings[i].binding, pInfo->pBindings[i].descriptorType,
                         pInfo->pBindings[i].descriptorCount});
        std::sort(b.begin(), b.end(), [](const LayoutBinding& x, const LayoutBinding& y) { return x.binding < y.binding; });
        TLock lk(g_t);
        std::unique_lock<std::shared_mutex> dl(g_descLock);
        g_setLayouts[*pLayout] = std::move(b);
        if (pInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)
            g_updateAfterBindLayouts.insert(*pLayout);
    }
    return r;
}

// The game destroys and recreates layouts now and then; a new layout can get the handle of a destroyed one.
// Our replacement blit sets are keyed by layout, so they must go with it.
static VKAPI_ATTR void VKAPI_CALL tf3_DestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout layout,
                                                                 const VkAllocationCallbacks* pAllocator) {
    DeviceData* d = GetDevice(Key(device));
    if (layout) {
        TLock lk(g_t);
        std::unique_lock<std::shared_mutex> dl(g_descLock);
        g_setLayouts.erase(layout);
        g_updateAfterBindLayouts.erase(layout);
        auto b = g_dlss.blitSets.find(layout);
        if (b != g_dlss.blitSets.end()) {
            Log("[blit] frame %llu: the game destroyed set layout %s; dropping our replacement set %s",
                (unsigned long long)g_frame, H(layout).c_str(), H(b->second).c_str());
            g_dlss.blitSets.erase(b);  // the set stays in the pool (frames in flight may use it)
        }
    }
    d->DestroyDescriptorSetLayout(device, layout, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo* pInfo,
                                                               const VkAllocationCallbacks* pAllocator,
                                                               VkPipelineLayout* pLayout) {
    VkResult r = GetDevice(Key(device))->CreatePipelineLayout(device, pInfo, pAllocator, pLayout);
    if (r == VK_SUCCESS) {
        TLock lk(g_t);
        g_pipeLayoutSets[*pLayout] =
            std::vector<VkDescriptorSetLayout>(pInfo->pSetLayouts, pInfo->pSetLayouts + pInfo->setLayoutCount);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL tf3_DestroyPipelineLayout(VkDevice device, VkPipelineLayout layout,
                                                            const VkAllocationCallbacks* pAllocator) {
    DeviceData* d = GetDevice(Key(device));
    {
        TLock lk(g_t);
        g_pipeLayoutSets.erase(layout);
    }
    d->DestroyPipelineLayout(device, layout, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_AllocateDescriptorSets(VkDevice device,
                                                                 const VkDescriptorSetAllocateInfo* pInfo,
                                                                 VkDescriptorSet* pSets) {
    VkResult r = GetDevice(Key(device))->AllocateDescriptorSets(device, pInfo, pSets);
    if (r == VK_SUCCESS) {
        PerfScope ps(kPerfDesc);
        TLock lk(g_t);
        std::unique_lock<std::shared_mutex> dl(g_descLock);
        for (uint32_t i = 0; i < pInfo->descriptorSetCount; ++i) {
            g_setLayoutOf[pSets[i]] = pInfo->pSetLayouts[i];
            g_setContents.erase(pSets[i]);
        }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL tf3_UpdateDescriptorSets(VkDevice device, uint32_t writeCount,
                                                           const VkWriteDescriptorSet* pWrites, uint32_t copyCount,
                                                           const VkCopyDescriptorSet* pCopies) {
    {
        PerfScope ps(kPerfDesc);
        TLock lk(g_t);
        for (uint32_t i = 0; i < writeCount; ++i) {
            const auto& w = pWrites[i];
            for (uint32_t e = 0; e < w.descriptorCount; ++e) {
                DescItem d;
                d.type = w.descriptorType;
                if (IsImageType(w.descriptorType) && w.pImageInfo) d.view = w.pImageInfo[e].imageView;
                else if (IsBufferType(w.descriptorType) && w.pBufferInfo) {
                    d.buffer = w.pBufferInfo[e].buffer;
                    d.offset = w.pBufferInfo[e].offset;
                    d.range = w.pBufferInfo[e].range;
                } else continue;
                StoreDesc(w.dstSet, w.dstBinding, w.dstArrayElement + e, d);
            }
        }
        for (uint32_t i = 0; i < copyCount; ++i) {
            const auto& c = pCopies[i];
            auto src = g_setContents.find(c.srcSet);
            if (src == g_setContents.end()) continue;
            auto b = src->second.find(c.srcBinding);
            if (b == src->second.end()) continue;
            for (uint32_t e = 0; e < c.descriptorCount && c.srcArrayElement + e < b->second.size(); ++e)
                StoreDesc(c.dstSet, c.dstBinding, c.dstArrayElement + e, b->second[c.srcArrayElement + e]);
        }
    }
    GetDevice(Key(device))->UpdateDescriptorSets(device, writeCount, pWrites, copyCount, pCopies);
}

static void RecordTemplate(const VkDescriptorUpdateTemplateCreateInfo* pInfo, VkDescriptorUpdateTemplate t) {
    std::vector<TemplateEntry> v;
    for (uint32_t i = 0; i < pInfo->descriptorUpdateEntryCount; ++i) {
        const auto& e = pInfo->pDescriptorUpdateEntries[i];
        v.push_back({e.dstBinding, e.dstArrayElement, e.descriptorCount, e.descriptorType, e.offset, e.stride});
    }
    TLock lk(g_t);
    g_templates[t] = std::move(v);
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateDescriptorUpdateTemplate(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pInfo, const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pT) {
    VkResult r = GetDevice(Key(device))->CreateDescriptorUpdateTemplate(device, pInfo, pAllocator, pT);
    if (r == VK_SUCCESS) RecordTemplate(pInfo, *pT);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL tf3_CreateDescriptorUpdateTemplateKHR(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pInfo, const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pT) {
    VkResult r = GetDevice(Key(device))->CreateDescriptorUpdateTemplateKHR(device, pInfo, pAllocator, pT);
    if (r == VK_SUCCESS) RecordTemplate(pInfo, *pT);
    return r;
}
static void ApplyTemplate(VkDescriptorSet set, VkDescriptorUpdateTemplate t, const void* pData) {
    PerfScope ps(kPerfDesc);
    TLock lk(g_t);
    auto it = g_templates.find(t);
    if (it == g_templates.end()) return;
    const char* base = static_cast<const char*>(pData);
    for (const auto& e : it->second)
        for (uint32_t i = 0; i < e.count; ++i) {
            const char* p = base + e.offset + i * e.stride;
            DescItem d;
            d.type = e.type;
            if (IsImageType(e.type)) d.view = reinterpret_cast<const VkDescriptorImageInfo*>(p)->imageView;
            else if (IsBufferType(e.type)) {
                const auto* bi = reinterpret_cast<const VkDescriptorBufferInfo*>(p);
                d.buffer = bi->buffer;
                d.offset = bi->offset;
                d.range = bi->range;
            } else continue;
            StoreDesc(set, e.binding, e.arrayElement + i, d);
        }
}
static VKAPI_ATTR void VKAPI_CALL tf3_UpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet set,
                                                                      VkDescriptorUpdateTemplate t, const void* pData) {
    ApplyTemplate(set, t, pData);
    GetDevice(Key(device))->UpdateDescriptorSetWithTemplate(device, set, t, pData);
}
static VKAPI_ATTR void VKAPI_CALL tf3_UpdateDescriptorSetWithTemplateKHR(VkDevice device, VkDescriptorSet set,
                                                                         VkDescriptorUpdateTemplate t,
                                                                         const void* pData) {
    ApplyTemplate(set, t, pData);
    GetDevice(Key(device))->UpdateDescriptorSetWithTemplateKHR(device, set, t, pData);
}

// =============================================================================================
// Command recording
// =============================================================================================
static VKAPI_ATTR VkResult VKAPI_CALL tf3_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* pInfo) {
    {
        PerfScope ps(kPerfState);
        CmdFor(cb) = CmdState{};
    }
    DeviceData* d = GetDevice(Key(cb));
    VkResult r = d->BeginCommandBuffer(cb, pInfo);
    if (r == VK_SUCCESS) Checkpoint(d, cb, kCpGameCb);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline pipeline) {
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        PerfScope ps(kPerfState);
        auto& cs = CmdFor(cb);
        cs.pipe = FindPipeInfo(pipeline);
        cs.kind = cs.pipe ? cs.pipe->kind : Kind::Other;
        cs.pipeline = pipeline;
        if (!cs.pipe || !cs.pipe->vp.dynamic) cs.hasCurVp = false;  // static viewport replaces ours
    }
    DeviceData* d = GetDevice(Key(cb));
    d->CmdBindPipeline(cb, bp, pipeline);
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        auto& cs = CmdFor(cb);
        if (ContourWanted(cs) || cs.contourBound) {
            PerfScope ps(kPerfState);
            ContourSync(d, cb, cs);
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp,
                                                            VkPipelineLayout layout, uint32_t firstSet, uint32_t count,
                                                            const VkDescriptorSet* sets, uint32_t dynCount,
                                                            const uint32_t* dynOffsets) {
    CmdState* csp = nullptr;
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        PerfScope ps(kPerfBind);
        auto& cs = CmdFor(cb);
        csp = &cs;
        if (cs.sets.size() < firstSet + count) cs.sets.resize(firstSet + count);
        ++cs.setsGen;
        uint32_t di = 0;  // dynamic offsets are consumed in set order, then binding order
        for (uint32_t i = 0; i < count; ++i) {
            BoundSet& bs = cs.sets[firstSet + i];  // filled in place: keeps the vectors' memory
            bs.set = sets[i];
            bs.layout = layout;
            bs.dyn.clear();
            bs.dynOffsets.clear();
            if (di >= dynCount) continue;  // no dynamic offsets left (most binds have none)
            std::shared_lock<std::shared_mutex> dl(g_descLock);
            auto lo = g_setLayoutOf.find(sets[i]);
            if (lo != g_setLayoutOf.end()) {
                auto lb = g_setLayouts.find(lo->second);
                if (lb != g_setLayouts.end())
                    for (const auto& b : lb->second)
                        if (IsDynamic(b.type))
                            for (uint32_t k = 0; k < b.count; ++k, ++di)
                                if (di < dynCount) {
                                    if (k == 0) bs.dyn.push_back({b.binding, dynOffsets[di]});
                                    bs.dynOffsets.push_back(dynOffsets[di]);
                                }
            }
        }
    }
    DeviceData* d = GetDevice(Key(cb));
    d->CmdBindDescriptorSets(cb, bp, layout, firstSet, count, sets, dynCount, dynOffsets);
    if (csp) {
        auto& cs = *csp;
        if (cs.contourBound && cs.contourIdx >= firstSet && cs.contourIdx < firstSet + count)
            cs.contourBound = false;  // the game's bind replaced ours
        if (cs.pipe && cs.pipe->contourSet >= (int)firstSet && cs.pipe->contourSet < (int)(firstSet + count)) {
            PerfScope ps(kPerfBind);
            ContourSync(d, cb, cs);
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags src,
                                                         VkPipelineStageFlags dst, VkDependencyFlags dep,
                                                         uint32_t memCount, const VkMemoryBarrier* mem,
                                                         uint32_t bufCount, const VkBufferMemoryBarrier* buf,
                                                         uint32_t imgCount, const VkImageMemoryBarrier* img) {
    if (imgCount) {
        PerfScope ps(kPerfState);
        TLock lk(g_t);
        auto& cs = CmdFor(cb);
        for (uint32_t i = 0; i < imgCount; ++i) SetLayout(cs, img[i].image, img[i].newLayout);
    }
    GetDevice(Key(cb))->CmdPipelineBarrier(cb, src, dst, dep, memCount, mem, bufCount, buf, imgCount, img);
}

// ---- Scene depth snapshot (depth_snapshot=1) ------------------------------------------------------
// The layer's passes run after the game's FSR 1 passes, late in the frame. By then the game's depth
// buffer can no longer be trusted: in game it was being drawn over by another pass (twice the viewport,
// half-way done when our motion pass read it), so motion vectors came from the wrong depth over most of
// the screen and surfaces "floated". So right before the tonemap pass begins - the pass whose framebuffer
// holds the scene depth (see OnDraw, Kind::Compose) - copy that depth into an image of ours. The motion
// passes, DLSS and frame generation read the copy; the game's depth isn't touched late in the frame.
const uint32_t kSnapSpirv[] = {
#include "depth_snap.spv.inc"
};
const uint32_t kSnapMsSpirv[] = {
#include "depth_snap_ms.spv.inc"
};

static bool EnsureDepthSnapshot(DeviceData* d, uint32_t w, uint32_t h) {
    if (g_dlss.snapFailed) return false;
    if (!g_dlss.snapPipeline) {
        g_dlss.snapFailed = true;  // cleared on success
        VkDescriptorSetLayoutBinding b[2] = {};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = b;
        if (d->CreateDescriptorSetLayout(d->device, &li, nullptr, &g_dlss.snapSetLayout) != VK_SUCCESS) return false;
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_dlss.snapSetLayout;
        if (d->CreatePipelineLayout(d->device, &pli, nullptr, &g_dlss.snapPipeLayout) != VK_SUCCESS) return false;
        auto make = [&](const uint32_t* code, size_t size, VkPipeline* out) {
            VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            si.codeSize = size;
            si.pCode = code;
            VkShaderModule mod;
            if (d->CreateShaderModule(d->device, &si, nullptr, &mod) != VK_SUCCESS) return false;
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = mod;
            ci.stage.pName = "main";
            ci.layout = g_dlss.snapPipeLayout;
            VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, nullptr, out);
            d->DestroyShaderModule(d->device, mod, nullptr);
            return r == VK_SUCCESS;
        };
        if (!make(kSnapSpirv, sizeof kSnapSpirv, &g_dlss.snapPipeline) ||
            !make(kSnapMsSpirv, sizeof kSnapMsSpirv, &g_dlss.snapMsPipeline))
            return false;
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 8;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = sizes;
        if (CreatePool(d, &pi, &g_dlss.snapPool) != VK_SUCCESS) return false;
        VkSamplerCreateInfo smp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smp.magFilter = smp.minFilter = VK_FILTER_NEAREST;
        smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d->CreateSampler(d->device, &smp, nullptr, &g_dlss.snapSampler) != VK_SUCCESS) return false;
        g_dlss.snapFailed = false;
    }
    if (!g_dlss.snapImage || g_dlss.snapW != w || g_dlss.snapH != h) {
        if (g_dlss.snapImage) {  // size changed: the old one may still be read by frames in flight
            VkImage oi = g_dlss.snapImage;
            VkImageView ov = g_dlss.snapView;
            Retire([oi, ov](DeviceData* dd) { DestroyOwnImage(dd, oi, ov); });
            g_dlss.snapImage = VK_NULL_HANDLE;
            g_dlss.snapView = VK_NULL_HANDLE;
            RenewPool(d, g_dlss.snapPool);  // the sets point at the old image
            g_dlss.snapSets.clear();
            g_dlss.snapSetUsed = false;
        }
        if (!CreateOwnImage(d, w, h, VK_FORMAT_R32_SFLOAT,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            &g_dlss.snapImage, &g_dlss.snapView)) {
            g_dlss.snapFailed = true;
            g_dlss.snapImage = VK_NULL_HANDLE;
            g_dlss.snapView = VK_NULL_HANDLE;
            Log("[depth] couldn't create the %ux%u depth copy; reading the game's depth late instead", w, h);
            return false;
        }
        g_dlss.snapW = w;
        g_dlss.snapH = h;
    }
    return true;
}

// Right after a scene render pass that drew into the scene depth buffer: copy it. Caller holds g_t; no
// render pass is active.
static void DepthSnapshot(DeviceData* d, VkCommandBuffer cb, CmdState& cs, VkImage depth) {
    if (!g_cfg.depthSnapshot || !g_dlss.enabled || !depth) return;
    const ImageInfo& di = g_images[depth];
    if (!(di.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) return;
    VkImageLayout layout = CurrentLayout(cs, depth);
    if (layout == VK_IMAGE_LAYOUT_MAX_ENUM || layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
    if (!EnsureDepthSnapshot(d, di.w, di.h)) return;
    VkImageView view = DepthView(d, depth);
    if (!view) return;
    bool isNew = false;
    VkDescriptorSet set = CachedSetRaw(d, g_dlss.snapSets, view, g_dlss.snapPool, g_dlss.snapSetLayout,
                                       g_dlss.snapSetUsed, isNew);
    if (!set) return;
    if (isNew) {
        VkDescriptorImageInfo src{g_dlss.snapSampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dst{VK_NULL_HANDLE, g_dlss.snapView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2] = {};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                &src, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dst,
                nullptr, nullptr};
        d->UpdateDescriptorSets(d->device, 2, w, 0, nullptr);
    }
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageAspectFlags aspects = VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(di.fmt) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    if (layout != RO) Barrier(d, cb, depth, aspects, layout, RO);
    // last frame's readers of the copy (motion pass, DLSS, frame generation) are done: Barrier waits for all
    Barrier(d, cb, g_dlss.snapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    const bool ms = di.samples > VK_SAMPLE_COUNT_1_BIT;
    d->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ms ? g_dlss.snapMsPipeline : g_dlss.snapPipeline);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_dlss.snapPipeLayout, 0, 1, &set, 0, nullptr);
    d->CmdDispatch(cb, (di.w + 7) / 8, (di.h + 7) / 8, 1);
    Barrier(d, cb, g_dlss.snapImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, RO);
    if (layout != RO) Barrier(d, cb, depth, aspects, RO, layout);
    g_dlss.snapSetUsed = true;
    g_dlss.snapSrc = depth;
    g_dlss.snapFrame = g_frame;
    if (!g_dlss.snapLogged) {
        g_dlss.snapLogged = true;
        Log("[depth] frame %llu: copying the scene depth (%s, %ux%u, %d sample%s) %s; the layer's passes read the copy", (unsigned long long)g_frame, H(depth).c_str(), di.w, di.h, (int)di.samples,
            di.samples > 1 ? "s: sample 0" : "",
            g_dlss.composeRp ? "before the tonemap pass" : "after the main camera's scene passes");
    }
}

static void BeginRp(VkCommandBuffer cb, const VkRenderPassBeginInfo* p) {
    PerfScope ps(kPerfPass);
    TLock lk(g_t);
    auto& cs = CmdFor(cb);
    cs.fb = p->framebuffer;
    cs.rp = p->renderPass;
    cs.rcasInThisPass = false;
    cs.fbIsScene = false;
    cs.fbW = cs.fbH = 0;
    cs.viewGen = UINT32_MAX;
    cs.moving = g_movingSnap;
    for (VkImage img : FbImages(p->framebuffer)) {
        auto it = g_images.find(img);
        if (it != g_images.end() && !cs.fbW) {
            cs.fbW = it->second.w;
            cs.fbH = it->second.h;
        }
        if (it != g_images.end() && IsDepthFormat(it->second.fmt) && it->second.w >= 1000 &&
            it->second.w != it->second.h) {
            cs.fbIsScene = true;
            cs.passDepth = img;
        }
    }
    if (!cs.fbIsScene) cs.passDepth = VK_NULL_HANDLE;
    cs.passDraws = cs.passFullDraws = cs.passOddDraws = 0;
    if (cs.passDepth && p->renderPass == g_dlss.composeRp && cs.passDepth == g_dlss.sceneDepth)
        DepthSnapshot(GetDevice(Key(cb)), cb, cs, cs.passDepth);  // not inside a render pass yet
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* p,
                                                         VkSubpassContents c) {
    BeginRp(cb, p);
    DeviceData* d = GetDevice(Key(cb));
    d->CmdBeginRenderPass(cb, p, c);
    ContourSync(d, cb, CmdFor(cb));  // the scene pass started, or ended for another pass
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* p,
                                                          const VkSubpassBeginInfo* s) {
    BeginRp(cb, p);
    DeviceData* d = GetDevice(Key(cb));
    d->CmdBeginRenderPass2(cb, p, s);
    ContourSync(d, cb, CmdFor(cb));  // the scene pass started, or ended for another pass
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo* p,
                                                             const VkSubpassBeginInfo* s) {
    BeginRp(cb, p);
    DeviceData* d = GetDevice(Key(cb));
    d->CmdBeginRenderPass2KHR(cb, p, s);
    ContourSync(d, cb, CmdFor(cb));  // the scene pass started, or ended for another pass
}

// After a render pass ends: apply its final layouts, and if it was RCAS's pass, run DLSS.
static void AfterEndRp(DeviceData* d, VkCommandBuffer cb) {
    TLock lk(g_t);
    auto& cs = CmdFor(cb);
    {
        PerfScope ps(kPerfPass);
        if (cs.hasSceneVp) {  // seen by ApplyViewport in this pass
            const VkViewport& v = cs.sceneVp;
            if (!g_dlss.sceneVpValid)
                Log("[obj] scene viewport: x=%g y=%g w=%g h=%g depth %g..%g", v.x, v.y, v.width, v.height,
                    v.minDepth, v.maxDepth);
            g_dlss.sceneVp = v;
            g_dlss.sceneVpValid = true;
            cs.hasSceneVp = false;
        }
        auto rp = g_renderPasses.find(cs.rp);
        if (rp != g_renderPasses.end()) {
            auto imgs = FbImages(cs.fb);
            for (size_t i = 0; i < imgs.size() && i < rp->second.finalLayouts.size(); ++i)
                if (imgs[i]) SetLayout(cs, imgs[i], rp->second.finalLayouts[i]);
        }
    }
    if (cs.passDepth && cs.passDraws) {
        // The game draws other views into the same depth buffer too (in game: strips of side views, and a
        // view at twice the viewport), before and after the main camera's passes. Only passes drawn with
        // the full viewport only are the main camera's; copy the depth right after those (DepthSnapshot).
        bool main = cs.passFullDraws > 0 && cs.passOddDraws == 0;
        g_dlss.sceneDepthDraws[cs.passDepth] += cs.passFullDraws;
        static int logged = 0;
        if (logged < 40 || (LogFrame(g_frame) && logged < 400)) {
            ++logged;
            const VkViewport& v = cs.passOddVp;
            Log("[depth] frame %llu: scene pass into %s: %u draws, %u with the full viewport, %u other%s%s",
                (unsigned long long)g_frame, H(cs.passDepth).c_str(), cs.passDraws, cs.passFullDraws, cs.passOddDraws,
                cs.passOddDraws ? (" (e.g. " + std::to_string((int)v.x) + "," + std::to_string((int)v.y) + " " +
                                   std::to_string((int)v.width) + "x" + std::to_string((int)v.height) + ")")
                                      .c_str()
                                : "",
                main ? "; main camera" : "");
        }
        // Until the tonemap pass is known, copy after every main-camera scene pass; after that, once,
        // right before the tonemap pass begins (BeginRp): the scene is complete there.
        if (main && cs.passDepth == g_dlss.sceneDepth && g_dlss.composeFrame != g_frame && !g_dlss.composeRp)
            DepthSnapshot(d, cb, cs, cs.passDepth);
    }
    cs.passDepth = VK_NULL_HANDLE;
    if (cs.rcasInThisPass) {
        cs.rcasInThisPass = false;
        PerfScope ps(kPerfUpscale);
        RecordUpscale(d, cb, cs);
    }
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdEndRenderPass(VkCommandBuffer cb) {
    DeviceData* d = GetDevice(Key(cb));
    d->CmdEndRenderPass(cb);
    AfterEndRp(d, cb);
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo* p) {
    DeviceData* d = GetDevice(Key(cb));
    d->CmdEndRenderPass2(cb, p);
    AfterEndRp(d, cb);
}
static VKAPI_ATTR void VKAPI_CALL tf3_CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo* p) {
    DeviceData* d = GetDevice(Key(cb));
    d->CmdEndRenderPass2KHR(cb, p);
    AfterEndRp(d, cb);
}

// Bind our replacement set (if any) for one draw, then put the game's set back.
static void SwapBind(DeviceData* d, VkCommandBuffer cb, const SwapPlan& plan) {
    Checkpoint(d, cb, kCpBlit);
    d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, plan.layout, plan.index, 1, &plan.set,
                             (uint32_t)plan.dyn.size(), plan.dyn.data());
}
static void SwapRestore(DeviceData* d, VkCommandBuffer cb, const SwapPlan& plan) {
    Checkpoint(d, cb, kCpAfterBlit);
    PerfScope ps(kPerfDraw);
    TLock lk(g_t);
    auto& cs = CmdFor(cb);
    if (plan.index < cs.sets.size()) {
        const BoundSet& bs = cs.sets[plan.index];
        d->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bs.layout, plan.index, 1, &bs.set,
                                 (uint32_t)bs.dynOffsets.size(), bs.dynOffsets.data());
    }
}

// ---- Viewport jitter ---------------------------------------------------------------------------
// Jitter by shifting the viewport of draws into the scene framebuffer by the sub-pixel offset.
// Only what DLSS upscales is jittered; the camera data stays untouched, so passes that aren't
// upscaled (the selection mask behind the hover outline, terrain tile caches, ...) are unaffected.
// No lock needed (the scene viewport goes to g_dlss when the render pass ends).
void ApplyViewport(DeviceData* d, VkCommandBuffer cb, CmdState& cs) {
    if (!cs.pipe || !cs.pipe->vp.dynamic) return;
    VkViewport want;
    if (cs.pipe->vp.patched) want = cs.pipe->vp.staticVp;
    else if (cs.hasGameVp) want = cs.gameVp;
    else return;
    if (cs.fbIsScene) {
        cs.sceneVp = want;
        cs.hasSceneVp = true;
    }
    if (cs.passDepth) {  // the main camera draws with a viewport covering the framebuffer (GL style: y flipped)
        bool full = std::fabs(want.x) < 0.5f && std::fabs(std::fabs(want.width) - (float)cs.fbW) < 0.5f &&
                    std::fabs(std::fabs(want.height) - (float)cs.fbH) < 0.5f &&
                    (std::fabs(want.y) < 0.5f || std::fabs(want.y - (float)cs.fbH) < 0.5f);
        if (full) ++cs.passFullDraws;
        else ++cs.passOddDraws, cs.passOddVp = want;
    }
    if (JitterThisDraw(cs)) {
        float jx, jy;
        HotFrameJitter(jx, jy);
        want.x += jx;  // jitter is in top-down pixels, like framebuffer coordinates
        want.y += jy;
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            Log("[jitter] viewport jitter active (frame %llu)", (unsigned long long)g_hot.frame.load());
    }
    if (cs.hasCurVp && std::memcmp(&want, &cs.curVp, sizeof want) == 0) return;
    d->CmdSetViewport(cb, 0, 1, &want);
    cs.curVp = want;
    cs.hasCurVp = true;
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t count,
                                                     const VkViewport* pViewports) {
    {
        PerfScope ps(kPerfState);
        CmdState& cs = CmdFor(cb);
        if (first == 0 && count >= 1) {
            cs.gameVp = cs.curVp = pViewports[0];
            cs.hasGameVp = cs.hasCurVp = true;
        }
    }
    GetDevice(Key(cb))->CmdSetViewport(cb, first, count, pViewports);
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t count,
                                                    const VkRect2D* pScissors) {
    {
        PerfScope ps(kPerfState);
        CmdState& cs = CmdFor(cb);
        if (first == 0 && count >= 1) {
            cs.scissor = pScissors[0];
            cs.hasScissor = true;
        }
    }
    GetDevice(Key(cb))->CmdSetScissor(cb, first, count, pScissors);
}

// ---- Draw log (Ctrl+Shift+L): every draw of one frame, with its pass and whether it is jittered -----
struct DrawLog {
    uint64_t frame = UINT64_MAX;  // frame being logged
    bool requested = false;
    int index = 0;
    VkRenderPass lastRp = VK_NULL_HANDLE;
    VkFramebuffer lastFb = VK_NULL_HANDLE;
} g_drawLog;

// Caller holds g_t.
void LogSceneDraw(VkCommandBuffer cb, CmdState& cs, bool indexed, uint32_t count, uint32_t instances,
                  uint32_t firstInstance) {
    if (g_drawLog.frame != g_frame) return;
    if (cs.fb != g_drawLog.lastFb || cs.rp != g_drawLog.lastRp) {
        g_drawLog.lastFb = cs.fb;
        g_drawLog.lastRp = cs.rp;
        std::string atts;
        for (VkImage img : FbImages(cs.fb)) {
            auto ii = g_images.find(img);
            if (ii != g_images.end()) atts += " " + std::to_string(ii->second.w) + "x" + std::to_string(ii->second.h) + ":" +
                                             std::to_string((int)ii->second.fmt);
        }
        Log("[draws] -- render pass %s, framebuffer %s, attachments (format ids):%s%s", H(cs.rp).c_str(),
            H(cs.fb).c_str(), atts.c_str(), cs.fbIsScene ? " (main 3D pass)" : "");
    }
    auto ps = g_pipeState.find(cs.pipeline);
    PipeState st = ps == g_pipeState.end() ? PipeState{} : ps->second;
    auto pv = g_pipeVtx.find(cs.pipeline);
    uint64_t mesh = pv != g_pipeVtx.end() ? MeshHash(cs, pv->second, indexed, count, 0, 0) : 0;
    Log("[draws] %4d %s pipe %s cmd %s: %s%u x%u inst | colour mask %x%s (%u att) | depth %s%s op %d | stencil %s pass %d | "
        "cull %u topo %d | mesh %016llx | vs %s | fs %s",
        g_drawLog.index++, JitterThisDraw(cs) ? "JIT" : "---", H(cs.pipeline).c_str(), H(cb).c_str(), indexed ? "idx " : "", count, instances, st.colorMask,
        st.blend ? " blend" : "", st.attachments, st.depthTest ? "test" : "-", st.depthWrite ? "+write" : "",
        (int)st.depthOp, st.stencil ? "on" : "off", (int)st.stencilPass, (unsigned)st.cull, (int)st.topology,
        (unsigned long long)mesh, st.vsNames.c_str(), st.fsNames.c_str());
}

// ---- Moving-mesh discovery ---------------------------------------------------------------------
// Every kProbeEvery frames, read the model matrix of every scene instance on two consecutive frames.
// A mesh with a copy that moved a little (and has no copy left exactly where it was) is "moving";
// the object motion pass then replays its draws for a while (kObjMeshKeep).
// Cheap by design: instances found at exactly the same position as last frame (almost all of
// them) are settled with one hash lookup.
constexpr uint64_t kProbeEvery = 30;
bool ProbeFrame(uint64_t f) {
    return g_cfg.objectMotion && g_firstFsrFrame && f > g_firstFsrFrame + 10 &&
           (f % kProbeEvery == 0 || f % kProbeEvery == 1);
}

struct ProbePos {
    uint64_t mesh;
    float x, y, z;
};
struct ProbeFrameData {
    uint64_t frame = UINT64_MAX;
    std::vector<ProbePos> inst;
    std::unordered_set<uint64_t> seen;  // instance slots already read (depth prepass + colour pass)
};
ProbeFrameData g_probeCur, g_probePrev;

// No lock needed: fills this command buffer's list, read at submit.
void ProbeDraw(CmdState& cs, bool indexed, uint32_t count, uint32_t instanceCount, uint32_t first,
               int32_t vertexOffset, uint32_t firstInstance) {
    if (!g_hot.probe.load(std::memory_order_relaxed)) return;
    if (!cs.fbIsScene || !cs.pipe || !cs.pipe->hasVtx) return;
    const PipeVtx& pv = cs.pipe->vtx;
    if (!pv.hasMdl || !pv.instanceRate || !IsTriangles(pv.topology) || pv.mdlBinding >= 16 || pv.cols < 4 ||
        pv.comps < 3)
        return;
    ObjProbe p;
    p.mesh = MeshHash(cs, pv, indexed, count, first, vertexOffset);
    p.buf = cs.vb[pv.mdlBinding].first;
    p.base = cs.vb[pv.mdlBinding].second;
    p.stride = pv.stride;
    p.first = firstInstance;
    p.count = instanceCount;
    p.cols = pv.cols;
    p.comps = pv.comps;
    std::memcpy(p.colOffset, pv.colOffset, sizeof p.colOffset);
    if (p.buf && cs.probes.size() < 20000) cs.probes.push_back(p);
}

// At submit, when the game has finished writing this frame's instance data: just the translations.
void ProbeCollect(CmdState& cs) {
    if (cs.probes.empty()) return;
    if (g_probeCur.frame != g_frame) {
        g_probeCur = ProbeFrameData{};
        g_probeCur.frame = g_frame;
    }
    for (const ObjProbe& p : cs.probes) {
        // read the instances in one go (see CopyFromMapped), as many whole ones as the mapping holds
        auto bi = g_buffers.find(p.buf);
        if (bi == g_buffers.end() || !p.stride) continue;
        auto mi = g_mapped.find(bi->second.memory);
        if (mi == g_mapped.end()) continue;
        const Mapping& mp = mi->second;
        VkDeviceSize at = bi->second.memOffset + p.base + (VkDeviceSize)p.first * p.stride;  // first instance
        VkDeviceSize need = (VkDeviceSize)p.colOffset[3] + 12;  // bytes of one instance up to its translation
        if (at < mp.offset || at > mp.end || mp.end - at < need) continue;
        uint32_t n = std::min<VkDeviceSize>({p.count, 4096u, (mp.end - at - need) / p.stride + 1});
        VkDeviceSize span = (VkDeviceSize)(n - 1) * p.stride + need;
        char* base = RefData(p.buf, p.base + (VkDeviceSize)p.first * p.stride, span);
        if (!base) continue;
        thread_local std::vector<char> copy;
        copy.resize((size_t)span);
        CopyFromMapped(copy.data(), base, copy.size());
        for (uint32_t i = 0; i < n; ++i) {
            VkDeviceSize off = (VkDeviceSize)(p.first + i) * p.stride;
            if (!g_probeCur.seen.insert(Mix((uint64_t)(uintptr_t)p.buf, p.base + off)).second) continue;
            float t[3];
            std::memcpy(t, copy.data() + (size_t)i * p.stride + p.colOffset[3], 12);  // translation = 4th column
            g_probeCur.inst.push_back({p.mesh, t[0], t[1], t[2]});
        }
    }
    cs.probes.clear();
}

uint64_t PosKey(const ProbePos& p) {
    uint32_t x, y, z;
    std::memcpy(&x, &p.x, 4);
    std::memcpy(&y, &p.y, 4);
    std::memcpy(&z, &p.z, 4);
    return Mix(Mix(Mix(p.mesh, x), y), z);
}

// At present: find meshes with a copy that moved between the two probed frames.
void ProbeReport() {
    if (g_probeCur.frame != g_frame) return;
    if (g_probePrev.frame + 1 == g_frame) {
        for (auto it = g_movingMeshes.begin(); it != g_movingMeshes.end();)
            if (it->second + kObjMeshKeep < g_frame) it = g_movingMeshes.erase(it);
            else ++it;
        std::unordered_set<uint64_t> prevExact;
        prevExact.reserve(g_probePrev.inst.size() * 2);
        for (const auto& p : g_probePrev.inst) prevExact.insert(PosKey(p));
        std::unordered_map<uint64_t, std::vector<const ProbePos*>> prevByMesh;  // built lazily
        bool byMeshBuilt = false;
        uint32_t still = 0, moved = 0;
        for (const auto& c : g_probeCur.inst) {
            if (prevExact.count(PosKey(c))) {
                ++still;
                continue;
            }
            if (!byMeshBuilt) {
                for (const auto& p : g_probePrev.inst) prevByMesh[p.mesh].push_back(&p);
                byMeshBuilt = true;
            }
            auto pm = prevByMesh.find(c.mesh);
            if (pm == prevByMesh.end()) continue;
            float best = 1e30f;
            for (const ProbePos* p : pm->second) {
                float dx = p->x - c.x, dy = p->y - c.y, dz = p->z - c.z;
                best = std::min(best, dx * dx + dy * dy + dz * dz);
            }
            if (best > 1e-8f && best < kObjMaxSearch * kObjMaxSearch) {
                g_movingMeshes[c.mesh] = g_frame;
                ++moved;
            }
        }
        if (g_frame % 600 < kProbeEvery)
            Log("[obj] frame %llu: %zu instances, %u in place, %u moved; %zu meshes tracked as moving",
                (unsigned long long)g_frame, g_probeCur.inst.size(), still, moved, g_movingMeshes.size());
    }
    g_probePrev = std::move(g_probeCur);
    g_probeCur = ProbeFrameData{};
}

// The per-frame values the draw hooks read without g_t. Caller holds g_t; at present, for the next frame.
void UpdateHot() {
    g_hot.frame.store(g_frame, std::memory_order_release);
    g_hot.drawLog.store(g_drawLog.frame == g_frame, std::memory_order_relaxed);
    g_hot.probe.store(ProbeFrame(g_frame), std::memory_order_relaxed);
    auto snap = std::make_shared<std::unordered_set<uint64_t>>();
    for (const auto& [mesh, last] : g_movingMeshes)
        if (last + kObjMeshKeep >= g_frame) snap->insert(mesh);
    if (!g_movingSnap || *g_movingSnap != *snap) g_movingSnap = std::move(snap);
    g_hot.objects.store(g_cfg.objectMotion && g_cfg.motionVectors && !g_movingSnap->empty(), std::memory_order_relaxed);
    g_hot.skin.store(g_cfg.objectMotion && g_cfg.motionVectors && g_cfg.skinMotion, std::memory_order_relaxed);
    g_hot.jitter.store(ViewportJitterOn(), std::memory_order_relaxed);
    g_hot.jitterScreen.store(g_cfg.jitterScreenPasses != 0, std::memory_order_relaxed);
    g_hot.jitterOther.store(g_cfg.jitterOtherTargets != 0, std::memory_order_relaxed);
    g_hot.contour.store(ContourOn(), std::memory_order_relaxed);
    if (LogFrame(g_frame)) {
        std::lock_guard<std::mutex> cl(g_contourLock);
        if (g_contour.swaps)
            Log("[contour] frame %llu: the un-jittered depth was bound for terrain draws %llu times since the last "
                "report", (unsigned long long)g_frame, (unsigned long long)g_contour.swaps);
        g_contour.swaps = 0;
        if (g_cfg.contourDebug)
            Log("[contour-debug] frame %llu: the game rewrote a set after we copied it this frame %llu times since the "
                "last report", (unsigned long long)g_frame, (unsigned long long)g_cdbg.rewrites);
        g_cdbg.rewrites = 0;
    }
    g_hot.inW.store(g_dlss.inW, std::memory_order_relaxed);
    g_hot.inH.store(g_dlss.inH, std::memory_order_relaxed);
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t firstBinding,
                                                           uint32_t bindingCount, const VkBuffer* pBuffers,
                                                           const VkDeviceSize* pOffsets) {
    {
        PerfScope ps(kPerfState);
        CmdState& cs = CmdFor(cb);
        for (uint32_t i = 0; i < bindingCount; ++i)
            if (firstBinding + i < 16) cs.vb[firstBinding + i] = {pBuffers[i], pOffsets[i]};
    }
    GetDevice(Key(cb))->CmdBindVertexBuffers(cb, firstBinding, bindingCount, pBuffers, pOffsets);
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset,
                                                         VkIndexType type) {
    {
        PerfScope ps(kPerfState);
        CmdState& cs = CmdFor(cb);
        cs.ib = buffer;
        cs.ibOff = offset;
        cs.ibType = type;
    }
    GetDevice(Key(cb))->CmdBindIndexBuffer(cb, buffer, offset, type);
}

// skip_game_fsr=1: the game's FSR 1 passes (EASU, RCAS) draw an image that nobody sees while DLSS or
// FSR 3.1 runs (the blit shows ours instead), so their draws can be left out. Only while the upscaler
// ran last frame; if it then fails, the screen shows a stale image for that frame. Caller holds g_t.
bool SkipGameFsrDraw(const CmdState& cs) {
    return g_cfg.skipGameFsr && (cs.kind == Kind::FsrEasu || cs.kind == Kind::FsrRcas) && g_dlss.enabled &&
           g_lastDlssFrame != UINT64_MAX && g_lastDlssFrame + 1 >= g_frame;
}

// Everything the layer does before a game draw. Fills `plan` with the descriptor set to swap in for this
// draw (the blit), and returns false if the draw is to be left out. Most draws need no lock; g_t only
// for the draws OnDraw has work for, moving objects and the draw log.
bool BeforeDraw(DeviceData* d, VkCommandBuffer cb, bool indexed, uint32_t count, uint32_t instances, uint32_t first,
                int32_t vertexOffset, uint32_t firstInstance, SwapPlan& plan) {
    PerfScope ps(kPerfDraw);
    CmdState& cs = CmdFor(cb);
    if (cs.passDepth) ++cs.passDraws;
    ProbeDraw(cs, indexed, count, instances, first, vertexOffset, firstInstance);
    uint64_t mesh = ObjCandidate(cs, indexed, count, instances, first, vertexOffset);
    bool skin = SkinCandidate(cs, instances);
    ApplyViewport(d, cb, cs);
    bool slow = mesh || skin || cs.kind != Kind::Other || g_hot.drawLog.load(std::memory_order_relaxed) ||
                // OnDraw: still looking for the camera buffer, and a set was bound since the last look
                (cs.fbIsScene && !cs.hasView && !cs.sets.empty() && cs.viewGen != cs.setsGen) ||
                // OnDraw: after RCAS, the blit search or the swap itself
                (cs.rcasOut && (cs.blitGen != cs.setsGen || cs.blitHit.first >= 0));
    if (!slow) return true;
    TLock lk(g_t);
    LogSceneDraw(cb, cs, indexed, count, instances, firstInstance);
    if (mesh) ObjRecordDraw(cs, mesh, indexed, count, instances, first, vertexOffset, firstInstance);
    if (skin) SkinRecordDraw(cs, indexed, count, first, vertexOffset);
    plan = OnDraw(d, cs);
    if (cs.kind == Kind::FsrEasu) GpuMark(d, cb, kGmGameFsr);
    return !SkipGameFsrDraw(cs);
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdDraw(VkCommandBuffer cb, uint32_t vertexCount, uint32_t instanceCount,
                                              uint32_t firstVertex, uint32_t firstInstance) {
    DeviceData* d = GetDevice(Key(cb));
    SwapPlan plan;
    if (!BeforeDraw(d, cb, false, vertexCount, instanceCount, firstVertex, 0, firstInstance, plan)) return;
    if (plan.set) SwapBind(d, cb, plan);
    d->CmdDraw(cb, vertexCount, instanceCount, firstVertex, firstInstance);
    if (plan.set) SwapRestore(d, cb, plan);
}

static VKAPI_ATTR void VKAPI_CALL tf3_CmdDrawIndexed(VkCommandBuffer cb, uint32_t indexCount, uint32_t instanceCount,
                                                     uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    DeviceData* d = GetDevice(Key(cb));
    SwapPlan plan;
    if (!BeforeDraw(d, cb, true, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, plan)) return;
    if (plan.set) SwapBind(d, cb, plan);
    d->CmdDrawIndexed(cb, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    if (plan.set) SwapRestore(d, cb, plan);
}

// =============================================================================================
// Submission and present
// =============================================================================================
static VKAPI_ATTR VkResult VKAPI_CALL tf3_QueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits,
                                                      VkFence fence) {
    {
        PerfScope ps(kPerfSubmit);
        TLock lk(g_t);
        for (uint32_t s = 0; s < submitCount; ++s)
            for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; ++c) {
                auto it = g_cmd.find(pSubmits[s].pCommandBuffers[c]);
                if (it == g_cmd.end()) continue;
                CmdState& cs = it->second;
                if (cs.mvPending && g_dlss.uboPtr) {
                    UploadMvMatrices(cs);
                    cs.mvPending = false;
                }
                ObjFillPrev(cs);
                SkinFillPrev(cs);
                ProbeCollect(cs);
            }
        if (LogFrame(g_frame) && g_lastViewLogFrame != g_frame)
            for (uint32_t s = 0; s < submitCount && g_lastViewLogFrame != g_frame; ++s)
                for (uint32_t c = 0; c < pSubmits[s].commandBufferCount; ++c) {
                    auto it = g_cmd.find(pSubmits[s].pCommandBuffers[c]);
                    if (it != g_cmd.end() && it->second.hasView) {
                        LogViewFromMemory(it->second);
                        g_lastViewLogFrame = g_frame;
                        break;
                    }
                }
    }
    DeviceData* d = GetDevice(Key(queue));
    if (d->checkpoints) NoteQueue(queue);
    g_frameSubmits.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t s = 0; s < submitCount; ++s)
        g_frameCbs.fetch_add(pSubmits[s].commandBufferCount, std::memory_order_relaxed);
    VkResult r;
    {
        QueueShared ql;
        r = d->QueueSubmit(queue, submitCount, pSubmits, fence);
    }
    CheckLost(d, r, "vkQueueSubmit");
    std::vector<CaptureFrame> toWrite;
    {
        TLock lk(g_t);
        toWrite.swap(g_cap.pending);
    }
    std::vector<ContourDebug::Frame> contourWrite;
    {
        TLock lk(g_t);
        contourWrite.swap(g_cdbg.pending);
    }
    if ((!toWrite.empty() || !contourWrite.empty()) && r == VK_SUCCESS) {
        {
            QueueShared ql;
            d->QueueWaitIdle(queue);  // recording frames only: wait so the copies are complete
        }
        TLock lk(g_t);
        for (const auto& f : toWrite) WriteCapture(f);
        for (const auto& f : contourWrite) ContourDebugWrite(f);
    }
    return r;
}

// Once per game frame, at its present: hotkeys, cfg reload, statistics, the frame counter. Called from
// the present hook, or by version.dll's frame generation host (tf3dlss_FgGamePresent), which presents
// generated frames through the layer as well.
// For the hang watchdog (hang_watch.h): reads only atomics and plain words, takes no lock.
std::string HangState() {
    char b[320];
    std::snprintf(b, sizeof b,
                  "frame %llu; frame generation %s; layer lock held by thread %u; %d driver queue call(s) in "
                  "flight; GPU wait (WaitIdle) in thread %u; %zu objects waiting for deferred destruction",
                  (unsigned long long)g_frame, g_fgAttached.load() ? "attached" : "off", g_tOwner.load(),
                  g_queueShared.load(), g_queueExclusive.load(), g_retired.size());
    return b;
}

static void PresentBookkeeping() {
#ifdef _WIN32
    static const bool watching = (hangwatch::Start(RootDir(), HangState), true);
    (void)watching;
    hangwatch::Beat();
#endif
    {
        PerfScope ps(kPerfPresent);
        TLock lk(g_t);
        RunRetired(g_dlss.dev, false);
        // the scene depth buffer: the one most scene draws went to this frame
        if (!g_dlss.sceneDepthDraws.empty()) {
            VkImage best = VK_NULL_HANDLE;
            uint64_t most = 0;
            for (auto& [img, n] : g_dlss.sceneDepthDraws)
                if (n > most) most = n, best = img;
            if (best != g_dlss.sceneDepth) {
                static int changes = 0;
                if (changes++ < 20)
                    Log("[depth] frame %llu: scene depth buffer %s (%llu draws this frame; %zu depth buffers drawn to)",
                        (unsigned long long)g_frame, H(best).c_str(), (unsigned long long)most,
                        g_dlss.sceneDepthDraws.size());
                g_dlss.sceneDepth = best;
            }
            g_dlss.sceneDepthDraws.clear();
        }
        {   // contour_debug: capture when it is switched on (at start or in the cfg while playing)
            static int contourDebugWas = 0;
            if (g_cfg.contourDebug && !contourDebugWas) ContourDebugStart("contour_debug=1");
            contourDebugWas = g_cfg.contourDebug;
        }
#ifdef _WIN32
        // Hotkeys, only while the game window has focus and only with debug_keys=1 in tf3_dlss.cfg (players
        // choose with the cfg, so a stray key press can't switch the upscaler off):
        //   Ctrl+Shift+D  upscaler on/off (compare with the game's own FSR 1)
        //   Ctrl+Shift+U  switch between DLSS and FSR 3.1 (when both work)
        //   Ctrl+Shift+M  motion vectors: camera + objects -> camera only -> off (until the cfg file changes)
        //   Ctrl+Shift+V  cycle debug views: off -> motion vectors -> jitter
        //   Ctrl+Shift+T  automated camera test with a per-frame trace; press again to cancel
        //   Ctrl+Shift+Y  automated small-tilt wobble test, records 8 frames in a row
        //   Ctrl+Shift+L  log every draw of one frame (pass, jitter, pipeline state, shader names)
        //   Ctrl+Shift+J  jitter on/off
        //   Ctrl+Shift+C  save what the terrain contour lines are drawn from (see contour_debug)
        //   Ctrl+Shift+O  on-screen info box on/off
        //   Ctrl+Shift+Up/Down  sharpness of the running upscaler +/- 0.1 (sharpness / fsr_sharpness)
        //   Ctrl+Shift+K  jitter sign of the running upscaler: X+Y+ -> X-Y+ -> X+Y- -> X-Y-
        // Changes made with keys last until tf3_dlss.cfg is saved again.
        DWORD fgPid = 0;
        GetWindowThreadProcessId(GetForegroundWindow(), &fgPid);
        bool focused = fgPid == GetCurrentProcessId();
        bool ctrlShift = focused && (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_SHIFT) & 0x8000);
        bool dev = g_cfg.debugKeys != 0;
        auto pressed = [&](int vk, bool& wasDown) {  // true once per key press
            bool down = ctrlShift && (GetAsyncKeyState(vk) & 0x8000);
            bool edge = down && !wasDown;
            wasDown = down;
            return edge;
        };
        auto devPressed = [&](int vk, bool& wasDown) { return pressed(vk, wasDown) && dev; };
        static bool dWasDown = false, mWasDown = false, vWasDown = false, tWasDown = false, jWasDown = false,
                    uWasDown = false;
        if (devPressed('U', uWasDown)) {
            // the last choice, not the running backend: that one doesn't change while the upscaler is off
            Backend now = g_dlss.override_ >= 0 ? (Backend)g_dlss.override_ : g_dlss.backend;
            Backend want = now == Backend::Fsr ? Backend::Dlss : Backend::Fsr;
            bool possible = want == Backend::Dlss ? (g_dlss.ngxReady && !g_dlss.failed) : (!g_fsr.failed && FsrLoad());
            if (possible) {
                g_dlss.override_ = (int)want;
                Log("[upscale] Ctrl+Shift+U: switching to %s (frame %llu)", BackendName(want), (unsigned long long)g_frame);
            } else
                Log("[upscale] Ctrl+Shift+U: %s isn't available (%s)", BackendName(want),
                    want == Backend::Dlss ? g_dlss.why.c_str() : g_fsr.why.c_str());
        }
        static bool cWasDown = false;
        if (devPressed('C', cWasDown)) ContourDebugStart("Ctrl+Shift+C");
        if (devPressed('J', jWasDown)) {
            g_cfg.jitter = g_cfg.jitter ? 0 : 1;
            g_dlss.resetNext = true;
            Log("[jitter] Ctrl+Shift+J: jitter %s (frame %llu)", g_cfg.jitter ? "ON" : "OFF", (unsigned long long)g_frame);
        }
        static bool oWasDown = false, upWasDown = false, downWasDown = false, kWasDown = false;
        if (devPressed('O', oWasDown)) {
            g_cfg.overlay = g_cfg.overlay ? 0 : 1;
            Log("[overlay] Ctrl+Shift+O: info box %s (frame %llu)", g_cfg.overlay ? "ON" : "OFF",
                (unsigned long long)g_frame);
        }
        bool up = devPressed(VK_UP, upWasDown), down = devPressed(VK_DOWN, downWasDown);
        if (up || down) {
            bool fsr = g_dlss.backend == Backend::Fsr;
            float& sh = fsr ? g_cfg.fsrSharpness : g_cfg.sharpness;
            float s = std::lround((sh + (up ? 0.1f : -0.1f)) * 10.f) / 10.f;
            sh = std::min(std::max(s, 0.f), 1.f);
            Log("[sharpen] Ctrl+Shift+%s: %s sharpness %.1f (frame %llu)", up ? "Up" : "Down", fsr ? "FSR" : "DLSS", sh,
                (unsigned long long)g_frame);
        }
        if (devPressed('K', kWasDown)) {  // cycle the sign pair of the upscaler that is running
            bool fsr = g_dlss.backend == Backend::Fsr;
            float& sx = fsr ? g_cfg.fsrJitterSignX : g_cfg.jitterSignX;
            float& sy = fsr ? g_cfg.fsrJitterSignY : g_cfg.jitterSignY;
            int i = (sx < 0 ? 1 : 0) + (sy < 0 ? 2 : 0);  // 0: ++, 1: -+, 2: +-, 3: --
            i = (i + 1) % 4;
            sx = (i & 1) ? -1.f : 1.f;
            sy = (i & 2) ? -1.f : 1.f;
            g_dlss.resetNext = true;
            Log("[jitter] Ctrl+Shift+K: %s jitter sign x=%g y=%g (frame %llu)", fsr ? "FSR" : "DLSS", sx, sy,
                (unsigned long long)g_frame);
        }
        static bool lWasDown = false;
        if (devPressed('L', lWasDown)) {
            g_drawLog = DrawLog{};
            g_drawLog.frame = g_frame + 2;  // a whole frame from its start
            Log("[draws] Ctrl+Shift+L: logging every draw of frame %llu", (unsigned long long)g_drawLog.frame);
        }
        static bool yWasDown = false;
        bool tHit = devPressed('T', tWasDown), yHit = devPressed('Y', yWasDown);
        if (tHit || yHit) {
            if (g_test.running || g_test.armed) StopTest("cancelled");
            else {
                g_test = AutoTest{};
                g_test.phases = tHit ? kTest : kWobbleTest;
                g_test.count = tHit ? (int)(sizeof kTest / sizeof kTest[0]) : (int)(sizeof kWobbleTest / sizeof kWobbleTest[0]);
                g_test.captureFrames = tHit ? 2 : kWobbleFrames;
                g_test.armed = true;
                Log("[test] Ctrl+Shift+%c: %s armed; starts when Ctrl/Shift are released", tHit ? 'T' : 'Y',
                    tHit ? "camera test" : "tilt wobble test");
            }
        }
        AutoTestStep(focused, (GetAsyncKeyState(VK_CONTROL) & 0x8000) || (GetAsyncKeyState(VK_SHIFT) & 0x8000));
        if (devPressed('D', dWasDown)) {
            g_dlss.enabled = !g_dlss.enabled;
            g_dlss.resetNext = true;
            Log("[upscale] Ctrl+Shift+D: upscaler %s (frame %llu)", g_dlss.enabled ? "ON" : "OFF",
                (unsigned long long)g_frame);
        }
        if (devPressed('V', vWasDown)) {
            g_cfg.debugView = (g_cfg.debugView + 1) % 3;
            static const char* names[] = {"off", "motion vectors", "jitter"};
            Log("[debug] Ctrl+Shift+V: debug view %s (frame %llu)", names[g_cfg.debugView], (unsigned long long)g_frame);
        }
        if (devPressed('M', mWasDown)) {  // cycle: camera + objects -> camera only -> off
            if (g_cfg.motionVectors && g_cfg.objectMotion) g_cfg.objectMotion = 0;
            else if (g_cfg.motionVectors) g_cfg.motionVectors = 0;
            else g_cfg.motionVectors = g_cfg.objectMotion = 1;
            Log("[mv] Ctrl+Shift+M: motion vectors %s (frame %llu)",
                !g_cfg.motionVectors ? "OFF" : g_cfg.objectMotion ? "camera + objects" : "camera only",
                (unsigned long long)g_frame);
        }
#endif
        if (CaptureRequestedAt(g_frame)) {
            g_cap.requested = 2;
            g_cap.phase = "frame " + std::to_string(g_frame);
        }
        if (g_cfg.cfgLive && g_frame % 60 == 0 && ConfigChanged()) {
            int wasEnabled = g_cfg.enabled;
            UpscalerPref wasPref = g_cfg.upscaler;
            if (LoadConfig()) {
                if (g_cfg.enabled != wasEnabled) {
                    g_dlss.enabled = g_cfg.enabled != 0;
                    g_dlss.resetNext = true;
                    Log("[cfg] upscaler %s", g_dlss.enabled ? "ON" : "OFF");
                }
                if (g_cfg.upscaler != wasPref) g_dlss.override_ = -1;  // the cfg wins over Ctrl+Shift+U
            }
        }
        // TF3-DLSS-DID-NOT-START.txt: gone once an upscaled frame is shown, else says why not.
        if (!g_statusCleared) {
            if (g_lastSwapFrame == g_frame) {
                ClearStatus();
                Log("[upscale] first upscaled frame shown (frame %llu, %s)", (unsigned long long)g_frame,
                    BackendName(g_dlss.backend));
            } else if (g_frame % 120 == 0) {
                std::string why;
                if (!g_dlss.enabled) why = "the upscaler is switched off (enabled=0 in tf3_dlss.cfg, or Ctrl+Shift+D with debug_keys=1)";
                else if (g_dlss.dev && g_dlss.backend == Backend::None && g_firstFsrFrame) why = NoUpscalerReason();
                else if (!g_firstFsrFrame)
                    why = "the game hasn't run its own FSR 1 upscaling pass yet, which is the pass the mod replaces. "
                          "Check that the game's resolution scale (graphics options) is below 100%.";
                else why = "an upscaler is selected but no frame was upscaled yet; see the log";
                if (why != g_statusReason) {
                    WriteStatus(why);
                    Log("[status] not upscaling yet: %s", why.c_str());
                }
            }
        }
        ProbeReport();
        CountFrameForFps();
        if (LogFrame(g_frame)) {
            Log("[frame] %llu: dlss %s, blit swapped %s", (unsigned long long)g_frame,
                g_lastDlssFrame == g_frame ? "ran" : "did not run", g_lastSwapFrame == g_frame ? "yes" : "no");
        }
        {
            FrameNote n;
            n.frame = g_frame;
            n.upscaled = g_lastDlssFrame == g_frame;
            n.swapped = g_lastSwapFrame == g_frame;
            n.fgInputs = g_fgRec.frame == g_frame && g_fgCam.frame == g_frame;
            n.submits = g_frameSubmits.exchange(0, std::memory_order_relaxed);
            n.cbs = g_frameCbs.exchange(0, std::memory_order_relaxed);
            // a change from the frame before (menus, loading, the game skipping its 3D frame): logged, so
            // what happened just before a crash can be read from the log
            static FrameNote last;
            static int changes = 0;
            if (last.frame != UINT64_MAX && g_statusCleared &&
                (n.upscaled != last.upscaled || n.swapped != last.swapped || n.fgInputs != last.fgInputs) &&
                changes < 400) {
                ++changes;
                Log("[frame] %llu: upscaled %s, final blit swapped %s, frame generation inputs %s (%u submits)",
                    (unsigned long long)g_frame, n.upscaled ? "yes" : "NO", n.swapped ? "yes" : "NO",
                    n.fgInputs ? "yes" : "NO", n.submits);
            }
            last = n;
            g_frameNotes[g_frame % kFrameNotes] = n;
        }
        ++g_frame;
        UpdateHot();
    }
    {
        TLock lk(g_t);
        PerfPresent();  // perf=1: frame times, and the report every perf_seconds
    }
    PaceNote(true);
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pInfo) {
    if (!g_fgAttached.load(std::memory_order_acquire)) PresentBookkeeping();
    PaceNote(false);
    DeviceData* d = GetDevice(Key(queue));
    if (d->checkpoints) NoteQueue(queue);  // Streamline presents on its own queue
    VkResult r;
    {
        QueueShared ql;
        r = d->QueuePresentKHR(queue, pInfo);
    }
    return CheckLost(d, r, "vkQueuePresentKHR");
}

// ---- Frame generation bridge (proxy/fg_bridge.h) ------------------------------------------------
TF3_EXPORT int VKAPI_CALL tf3dlss_FgAttach(uint32_t version) {
    if (version != TF3_FG_BRIDGE_VERSION) {
        Log("[fg] version.dll speaks bridge version %u, the layer %u: frame generation not attached", version,
            TF3_FG_BRIDGE_VERSION);
        return 0;
    }
    g_fgAttached = true;
    Log("[fg] frame generation host attached (version.dll, Streamline)");
    return 1;
}

TF3_EXPORT int VKAPI_CALL tf3dlss_FgGetInputs(Tf3FgInputs* out) {
    if (!out) return 0;
    TLock lk(g_t);
    std::memset(out, 0, sizeof *out);
    out->version = TF3_FG_BRIDGE_VERSION;
    out->frame = g_frame;
    bool have = g_fgRec.frame == g_frame && g_fgCam.frame == g_frame && g_fgRec.mvec.width && g_fgRec.mvec.height;
    if (!have) return 1;
    out->valid = 1;
    out->depth = g_fgRec.depth;
    out->mvec = g_fgRec.mvec;
    out->hudless = g_fgRec.hudless;
    out->mvecScale[0] = g_cfg.mvScaleX / (float)g_fgRec.mvec.width;
    out->mvecScale[1] = g_cfg.mvScaleY / (float)g_fgRec.mvec.height;
    out->jitter[0] = g_fgRec.jitter[0] * g_cfg.jitterSignX;  // as DLSS is told (pixels)
    out->jitter[1] = g_fgRec.jitter[1] * g_cfg.jitterSignY;
    out->reset = g_fgRec.reset ? 1 : 0;
    std::memcpy(out->camera, g_fgCam.cur, sizeof out->camera);
    out->havePrevCamera = g_fgCam.prevFrame + 1 == g_fgCam.frame ? 1 : 0;
    if (out->havePrevCamera) std::memcpy(out->prevCamera, g_fgCam.prev, sizeof out->prevCamera);
    return 1;
}

TF3_EXPORT void VKAPI_CALL tf3dlss_FgGamePresent(VkQueue, const VkPresentInfoKHR*) { PresentBookkeeping(); }

// version.dll calls this from vkDestroyDevice right before it shuts Streamline down. Streamline's shutdown
// also shuts NGX down, which this layer shares with it, so the layer's DLSS feature is released now; after
// it the layer makes no NGX calls. The game has finished all GPU work before destroying the device.
TF3_EXPORT void VKAPI_CALL tf3dlss_FgBeforeShutdown() {
    TLock lk(g_t);
    if (g_ngxGone) return;
    if (DeviceData* d = g_dlss.dev) {
        RunRetired(d, true);  // includes DLSS features retired after a size change
        if (g_dlss.handle) NVSDK_NGX_VULKAN_ReleaseFeature(g_dlss.handle);
        if (g_dlss.params) NVSDK_NGX_VULKAN_DestroyParameters(g_dlss.params);
        g_dlss.handle = nullptr;
        g_dlss.params = nullptr;
        Log("[fg] frame generation shutting down: DLSS feature released before Streamline takes NGX down");
    }
    g_ngxGone = true;
}

// Only to notice a GPU crash (see ReportDeviceLost): the game usually learns of it here first.
static VKAPI_ATTR VkResult VKAPI_CALL tf3_WaitForFences(VkDevice device, uint32_t count, const VkFence* pFences,
                                                        VkBool32 waitAll, uint64_t timeout) {
    DeviceData* d = GetDevice(Key(device));
    return CheckLost(d, d->WaitForFences(device, count, pFences, waitAll, timeout), "vkWaitForFences");
}

static VKAPI_ATTR VkResult VKAPI_CALL tf3_GetFenceStatus(VkDevice device, VkFence fence) {
    DeviceData* d = GetDevice(Key(device));
    return CheckLost(d, d->GetFenceStatus(device, fence), "vkGetFenceStatus");
}

// =============================================================================================
// Proc-address plumbing
// =============================================================================================
struct HookEntry {
    const char* name;
    PFN_vkVoidFunction fn;
    size_t offset;
};

static const HookEntry kHooks[] = {
#define X(name) {"vk" #name, (PFN_vkVoidFunction)&tf3_##name, offsetof(DeviceData, name)},
    DEVICE_HOOKS(X)
#undef X
};

static PFN_vkVoidFunction DeviceHook(const char* name, DeviceData* d) {
    for (const auto& h : kHooks)
        if (!std::strcmp(name, h.name)) {
            if (d && !*reinterpret_cast<void**>(reinterpret_cast<char*>(d) + h.offset)) return nullptr;
            return h.fn;
        }
    return nullptr;
}

TF3_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL tf3_GetDeviceProcAddr(VkDevice device, const char* pName);

TF3_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL tf3_GetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!std::strcmp(pName, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)&tf3_GetInstanceProcAddr;
    if (!std::strcmp(pName, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)&tf3_GetDeviceProcAddr;
    if (!std::strcmp(pName, "vkCreateInstance")) return (PFN_vkVoidFunction)&tf3_CreateInstance;
    if (!std::strcmp(pName, "vkDestroyInstance")) return (PFN_vkVoidFunction)&tf3_DestroyInstance;
    if (!std::strcmp(pName, "vkCreateDevice")) return (PFN_vkVoidFunction)&tf3_CreateDevice;
    if (PFN_vkVoidFunction f = DeviceHook(pName, nullptr)) return f;
    if (!instance) return nullptr;
    InstanceData* d = GetInstance(Key(instance));
    return d ? d->GetInstanceProcAddr(instance, pName) : nullptr;
}

TF3_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL tf3_GetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!std::strcmp(pName, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)&tf3_GetDeviceProcAddr;
    DeviceData* d = GetDevice(Key(device));
    if (!d) return nullptr;
    if (PFN_vkVoidFunction f = DeviceHook(pName, d)) return f;
    return d->GetDeviceProcAddr(device, pName);
}

// Log header: what's running where, for bug reports.
static void LogHeader() {
    Log(TF3_DLSS_NAME " %s (layer %s, built %s %s)", TF3_DLSS_VERSION, LAYER_NAME, __DATE__, __TIME__);
#ifdef _WIN32
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::string ver = "?";
    DWORD dummy = 0, size = GetFileVersionInfoSizeW(exe, &dummy);
    if (size) {
        std::vector<char> buf(size);
        VS_FIXEDFILEINFO* fi = nullptr;
        UINT len = 0;
        if (GetFileVersionInfoW(exe, 0, size, buf.data()) &&
            VerQueryValueW(buf.data(), L"\\", (void**)&fi, &len) && fi && len) {
            char b[64];
            std::snprintf(b, sizeof b, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS),
                          HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
            ver = b;
        }
    }
    Log("game: %s (version %s)", Narrow(exe).c_str(), ver.c_str());
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    OSVERSIONINFOW os{sizeof(OSVERSIONINFOW)};
    if (HMODULE nt = GetModuleHandleW(L"ntdll.dll"))
        if (auto fn = (RtlGetVersionFn)(void*)GetProcAddress(nt, "RtlGetVersion")) fn(&os);
    Log("Windows %lu.%lu build %lu", (unsigned long)os.dwMajorVersion, (unsigned long)os.dwMinorVersion,
        (unsigned long)os.dwBuildNumber);
#endif
    Log("mod folder: %s", Narrow(RootDir()).c_str());
    Log("log: %s", Narrow(g_logPath).c_str());
}

TF3_EXPORT VKAPI_ATTR VkResult VKAPI_CALL tf3_NegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* p) {
    if (!p || p->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    // Installed as an implicit layer, the loader offers us to every Vulkan program. Outside the game,
    // fail the negotiation (before touching any file): the loader then leaves the layer out.
    if (!IsGameProcess()) return VK_ERROR_INITIALIZATION_FAILED;
    if (p->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    p->pfnGetInstanceProcAddr = &tf3_GetInstanceProcAddr;
    p->pfnGetDeviceProcAddr = &tf3_GetDeviceProcAddr;
    p->pfnGetPhysicalDeviceProcAddr = nullptr;
    p->loaderLayerInterfaceVersion = 2;
    static bool first = true;
    if (first) {
        first = false;
        LogHeader();
        LoadConfig();
        WriteStatus("The game loaded the layer, but hasn't drawn its 3D scene through it yet (it was closed or "
                    "crashed while loading, or the game's Vulkan device couldn't be created).");
    }
    Log("[layer] negotiated with the Vulkan loader (interface v%u)", p->loaderLayerInterfaceVersion);
    return VK_SUCCESS;
}
