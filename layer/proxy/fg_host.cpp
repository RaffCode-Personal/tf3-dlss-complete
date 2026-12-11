// Frame generation host: NVIDIA DLSS Frame Generation (with Reflex) through NVIDIA Streamline, in
// version.dll, above the Vulkan loader.
//
// Why here and not in the layer: Streamline must see the game's instance, device and swapchain calls
// before the loader does ("manual hooking"). So version.dll patches the game's (and SDL2's) import of
// GetProcAddress: when they look up a Vulkan function in vulkan-1.dll, the ones Streamline needs come
// back routed through its proxies (sl.interposer.dll), the rest unchanged. Streamline then calls the
// loader, which runs our layer as usual.
//
// Each frame, at the game's present, the layer (VkLayer_tf3_dlss.dll) hands over the inputs it made
// while upscaling - motion vectors with vehicles and animated models, depth, the scene before the UI,
// the camera (proxy/fg_bridge.h) - and Streamline generates the frame(s) in between.
//
// Adapted from the TF3 DLSS Frame Generation mod (github.com/WhiteTortoise/transportfever3-dlss-framegen,
// MIT): its Streamline setup, frame markers and camera constants, which work in the game. Its own
// detection of depth / scene / camera is replaced by the layer's inputs.
//
// Portions Copyright (c) 2026 WhiteTortoise (src/streamline.cpp, src/vk_hooks.cpp, src/main.cpp of
// that project): MIT License. Its full copyright and permission notice is in THIRD_PARTY_NOTICES.md
// and, in releases, in TF3-DLSS\licenses\WhiteTortoise-framegen-LICENSE.txt.
// Copyright (c) 2026 the TF3-DLSS FG authors (named in LICENSE): everything else in this file. MIT License.
//
// Settings (TF3-DLSS\tf3_dlss.cfg): frame_generation=1 to enable (needs a restart),
// fg_frames=1..3 frames generated per rendered frame (2 and 3 need an RTX 50 series card),
// Ctrl+Shift+F toggles it in game. Streamline's files live in TF3-DLSS\bin\streamline\.
#define NOMINMAX
#include <windows.h>
#include <share.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include <sl.h>
#include <sl_consts.h>
#include <sl_dlss_g.h>
#include <sl_pcl.h>
#include <sl_reflex.h>

#include "fg_bridge.h"

namespace fghost {
namespace {

// ---- log and settings -----------------------------------------------------------------------------
std::wstring g_modDir;  // <game>\TF3-DLSS\  (trailing backslash)
FILE* g_log = nullptr;
std::mutex g_logLock;
DWORD g_t0 = 0;

void Log(const char* fmt, ...) {
    if (!g_log) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(g_logLock);
    DWORD ms = GetTickCount() - g_t0;
    fprintf(g_log, "[%6lu.%03lu] %s\n", ms / 1000, ms % 1000, buf);
    fflush(g_log);
}

struct Settings {
    bool enabled = false;  // frame_generation
    int frames = 1;        // fg_frames
} g_set;

// The few keys this side reads from tf3_dlss.cfg (the layer reads the rest).
void LoadSettings() {
    FILE* f = _wfopen((g_modDir + L"tf3_dlss.cfg").c_str(), L"rb");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == ';') continue;
        char* eq = strchr(p, '=');
        if (!eq) continue;
        *eq = 0;
        std::string k(p), v(eq + 1);
        while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
        size_t a = v.find_first_not_of(" \t"), b = v.find_first_of(" \t\r\n#;", a == std::string::npos ? 0 : a);
        v = a == std::string::npos ? "" : v.substr(a, b == std::string::npos ? std::string::npos : b - a);
        if (k == "frame_generation") g_set.enabled = v == "1" || v == "on" || v == "true";
        else if (k == "fg_frames") g_set.frames = std::min(3, std::max(1, atoi(v.c_str())));
    }
    fclose(f);
}

// ---- the layer's side of the bridge ------------------------------------------------------------------
struct Bridge {
    PFN_tf3dlss_FgAttach attach = nullptr;
    PFN_tf3dlss_FgGetInputs getInputs = nullptr;
    PFN_tf3dlss_FgGamePresent gamePresent = nullptr;
    PFN_tf3dlss_FgBeforeShutdown beforeShutdown = nullptr;  // optional
    bool attached = false;
} g_bridge;

bool AttachLayer() {
    if (g_bridge.attached) return true;
    HMODULE layer = GetModuleHandleW(L"VkLayer_tf3_dlss.dll");
    if (!layer) {
        Log("the TF3-DLSS layer isn't loaded: frame generation has no inputs and stays off");
        return false;
    }
    g_bridge.attach = reinterpret_cast<PFN_tf3dlss_FgAttach>(GetProcAddress(layer, "tf3dlss_FgAttach"));
    g_bridge.getInputs = reinterpret_cast<PFN_tf3dlss_FgGetInputs>(GetProcAddress(layer, "tf3dlss_FgGetInputs"));
    g_bridge.gamePresent = reinterpret_cast<PFN_tf3dlss_FgGamePresent>(GetProcAddress(layer, "tf3dlss_FgGamePresent"));
    g_bridge.beforeShutdown =
        reinterpret_cast<PFN_tf3dlss_FgBeforeShutdown>(GetProcAddress(layer, "tf3dlss_FgBeforeShutdown"));
    if (!g_bridge.attach || !g_bridge.getInputs || !g_bridge.gamePresent) {
        Log("the layer has no frame generation bridge (older build?): frame generation stays off");
        return false;
    }
    if (!g_bridge.attach(TF3_FG_BRIDGE_VERSION)) {
        Log("the layer refused the bridge (version mismatch): frame generation stays off");
        return false;
    }
    g_bridge.attached = true;
    Log("attached to the layer");
    return true;
}

// ---- Streamline -------------------------------------------------------------------------------------
HMODULE g_sl = nullptr;
bool g_slTried = false, g_slActive = false, g_deviceReady = false, g_vsyncOffRequired = false;
std::wstring g_slDir;
PFun_slInit* slInit_ = nullptr;
PFun_slShutdown* slShutdown_ = nullptr;
PFun_slIsFeatureSupported* slIsFeatureSupported_ = nullptr;
PFun_slGetFeatureRequirements* slGetFeatureRequirements_ = nullptr;
PFun_slSetTagForFrame* slSetTagForFrame_ = nullptr;
PFun_slSetConstants* slSetConstants_ = nullptr;
PFun_slGetNewFrameToken* slGetNewFrameToken_ = nullptr;
PFun_slGetFeatureFunction* slGetFeatureFunction_ = nullptr;
PFun_slDLSSGSetOptions* slDLSSGSetOptions_ = nullptr;
PFun_slDLSSGGetState* slDLSSGGetState_ = nullptr;
PFun_slReflexSetOptions* slReflexSetOptions_ = nullptr;
PFun_slReflexSleep* slReflexSleep_ = nullptr;
PFun_slPCLSetMarker* slPCLSetMarker_ = nullptr;
PFN_vkGetInstanceProcAddr slGIPA = nullptr;
PFN_vkGetDeviceProcAddr slGDPA = nullptr;

const sl::ViewportHandle kViewport{0};
sl::FrameToken* g_token = nullptr;
std::atomic<bool> g_submitStarted{false};
bool g_userOn = true;  // Ctrl+Shift+F
bool g_modeKnown = false;
sl::DLSSGMode g_mode = sl::DLSSGMode::eOff;
uint32_t g_modeFrames = 0;
DWORD g_lastStateLog = 0;
uint64_t g_framesSinceLog = 0;

void OnSlLog(sl::LogType type, const char* msg) {
    if (type == sl::LogType::eInfo) return;  // the full log is sl.log in the streamline folder
    std::string m(msg ? msg : "");
    while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) m.pop_back();
    Log("Streamline %s: %s", type == sl::LogType::eError ? "ERROR" : "warning", m.c_str());
}

template <typename T>
bool Resolve(T*& out, const char* name) {
    out = reinterpret_cast<T*>(GetProcAddress(g_sl, name));
    if (!out) Log("Streamline: missing export %s", name);
    return out != nullptr;
}
template <typename T>
bool FeatureFn(sl::Feature feature, T*& out, const char* name) {
    void* fn = nullptr;
    if (slGetFeatureFunction_(feature, name, fn) != sl::Result::eOk || !fn) {
        Log("Streamline: feature function %s unavailable", name);
        return false;
    }
    out = reinterpret_cast<T*>(fn);
    return true;
}

void Marker(sl::PCLMarker m) {
    if (slPCLSetMarker_ && g_token) slPCLSetMarker_(m, *g_token);
}

void BeginFrame() {  // after a present: new frame token, Reflex sleep, simulation start
    if (!g_deviceReady) return;
    if (slGetNewFrameToken_(g_token, nullptr) != sl::Result::eOk) {
        g_token = nullptr;
        return;
    }
    if (slReflexSleep_) slReflexSleep_(*g_token);
    Marker(sl::PCLMarker::eSimulationStart);
    g_submitStarted = false;
}

bool SlLoadAndInit() {
    if (g_slTried) return g_slActive;
    g_slTried = true;
    g_slDir = g_modDir + L"bin\\streamline\\";
    std::wstring interposer = g_slDir + L"sl.interposer.dll";
    if (GetFileAttributesW(interposer.c_str()) == INVALID_FILE_ATTRIBUTES) {
        Log("Streamline: %ls not found, frame generation unavailable", interposer.c_str());
        return false;
    }
    SetDllDirectoryW(g_slDir.c_str());  // its plugins load NGX and Reflex DLLs by name
    g_sl = LoadLibraryExW(interposer.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_sl) {
        Log("Streamline: could not load sl.interposer.dll (error %lu)", GetLastError());
        return false;
    }
    bool ok = Resolve(slInit_, "slInit") && Resolve(slShutdown_, "slShutdown") &&
              Resolve(slIsFeatureSupported_, "slIsFeatureSupported") &&
              Resolve(slGetFeatureRequirements_, "slGetFeatureRequirements") &&
              Resolve(slSetTagForFrame_, "slSetTagForFrame") && Resolve(slSetConstants_, "slSetConstants") &&
              Resolve(slGetNewFrameToken_, "slGetNewFrameToken") &&
              Resolve(slGetFeatureFunction_, "slGetFeatureFunction");
    slGIPA = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(g_sl, "vkGetInstanceProcAddr"));
    slGDPA = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(g_sl, "vkGetDeviceProcAddr"));
    if (!ok || !slGIPA || !slGDPA) return false;

    static const sl::Feature kFeatures[] = {sl::kFeatureDLSS_G, sl::kFeatureReflex, sl::kFeaturePCL};
    const wchar_t* paths[] = {g_slDir.c_str()};
    sl::Preferences pref{};
    pref.showConsole = false;
    pref.logLevel = sl::LogLevel::eDefault;
    pref.pathsToPlugins = paths;
    pref.numPathsToPlugins = 1;
    pref.pathToLogsAndData = g_slDir.c_str();
    pref.logMessageCallback = &OnSlLog;
    pref.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseManualHooking |
                 sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    pref.featuresToLoad = kFeatures;
    pref.numFeaturesToLoad = 3;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "1.0";
    pref.projectId = "a0f57b54-1daf-4934-90ae-c4035c19df04";  // the layer's NGX project id
    pref.renderAPI = sl::RenderAPI::eVulkan;
    sl::Result r = slInit_(pref, sl::kSDKVersion);
    if (r != sl::Result::eOk) {
        Log("Streamline: slInit failed (%d), frame generation unavailable", static_cast<int>(r));
        return false;
    }
    sl::FeatureRequirements req{};
    if (slGetFeatureRequirements_(sl::kFeatureDLSS_G, req) == sl::Result::eOk) {
        g_vsyncOffRequired = (static_cast<uint32_t>(req.flags) &
                              static_cast<uint32_t>(sl::FeatureRequirementFlags::eVSyncOffRequired)) != 0;
        Log("Streamline: DLSS-G requirement flags 0x%x (VSync off required: %s)", static_cast<uint32_t>(req.flags),
            g_vsyncOffRequired ? "yes" : "no");
    }
    g_slActive = true;
    Log("Streamline initialised (manual hooking, plugins in %ls)", g_slDir.c_str());
    return true;
}

void SlOnDeviceCreated(VkPhysicalDevice phys) {
    if (!g_slActive) return;
    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = phys;
    sl::Result supported = slIsFeatureSupported_(sl::kFeatureDLSS_G, adapter);
    Log("Streamline: DLSS Frame Generation %s on this GPU (%d)",
        supported == sl::Result::eOk ? "supported" : "NOT supported", static_cast<int>(supported));
    FeatureFn(sl::kFeatureDLSS_G, slDLSSGSetOptions_, "slDLSSGSetOptions");
    FeatureFn(sl::kFeatureDLSS_G, slDLSSGGetState_, "slDLSSGGetState");
    FeatureFn(sl::kFeatureReflex, slReflexSetOptions_, "slReflexSetOptions");
    FeatureFn(sl::kFeatureReflex, slReflexSleep_, "slReflexSleep");
    FeatureFn(sl::kFeaturePCL, slPCLSetMarker_, "slPCLSetMarker");
    if (slReflexSetOptions_) {
        sl::ReflexOptions ro{};
        ro.mode = sl::ReflexMode::eLowLatency;
        Log("Streamline: Reflex low latency on (%d)", static_cast<int>(slReflexSetOptions_(ro)));
    }
    if (supported != sl::Result::eOk || !slDLSSGSetOptions_) return;
    if (!AttachLayer()) return;
    g_deviceReady = true;
    g_modeKnown = false;
    BeginFrame();
}

void SlShutdown() {
    if (!g_slActive) return;
    g_deviceReady = false;
    g_token = nullptr;
    Log("Streamline shut down (%d)", static_cast<int>(slShutdown_()));
    g_slActive = false;
}

// --- camera constants (from the FG mod) ---
// The game uses GL conventions (column vectors, clip z in [-1,1], depth = (z+1)/2). Streamline wants
// row vectors in row-major storage - the same memory layout as a column-major column-vector matrix -
// and a clip space whose z equals the depth buffer value, so z is remapped with T.
void Mul(const double* a, const double* b, double* o) {  // column-major o = a * b
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + r] * b[c * 4 + k];
            o[c * 4 + r] = s;
        }
}
const double kT[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0, 0, 0, 0.5, 1};
const double kTInv[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, -1, 1};
const double kIdentity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
void Load(const float* src, double* dst) {
    for (int i = 0; i < 16; ++i) dst[i] = src[i];
}
void Store(const double* m, sl::float4x4& out) {
    float* p = &out[0].x;
    for (int i = 0; i < 16; ++i) p[i] = static_cast<float>(m[i]);
}
void Remapped(const double* a, const double* b, double* out) {  // T * a * b * TInv
    double t0[16], t1[16];
    Mul(kT, a, t0);
    Mul(t0, b, t1);
    Mul(t1, kTInv, out);
}
// Camera block (floats): projView 0, projViewInverse 16, proj 32, projInverse 48, viewInverse 80,
// camPos 96, near 104, far 105, fov 114.
void FillConstants(sl::Constants& c, const Tf3FgInputs& in) {
    const float* cam = in.camera;
    double proj[16], projInv[16], pv[16], pvInv[16], tmp[16];
    Load(cam + 32, proj);
    Load(cam + 48, projInv);
    Load(cam + 0, pv);
    Load(cam + 16, pvInv);
    Mul(kT, proj, tmp);
    Store(tmp, c.cameraViewToClip);
    Mul(projInv, kTInv, tmp);
    Store(tmp, c.clipToCameraView);
    Store(kIdentity, c.clipToLensClip);
    if (in.havePrevCamera) {
        double prevPv[16], prevPvInv[16];
        Load(in.prevCamera + 0, prevPv);
        Load(in.prevCamera + 16, prevPvInv);
        Remapped(prevPv, pvInv, tmp);
        Store(tmp, c.clipToPrevClip);
        Remapped(pv, prevPvInv, tmp);
        Store(tmp, c.prevClipToClip);
    } else {
        Store(kIdentity, c.clipToPrevClip);
        Store(kIdentity, c.prevClipToClip);
    }
    c.jitterOffset = {in.jitter[0], in.jitter[1]};
    c.mvecScale = {in.mvecScale[0], in.mvecScale[1]};  // the layer's vectors are in render pixels
    c.cameraPinholeOffset = {0.0f, 0.0f};
    const float* vi = cam + 80;  // viewInverse columns: right, up, back
    c.cameraRight = {vi[0], vi[1], vi[2]};
    c.cameraUp = {vi[4], vi[5], vi[6]};
    c.cameraFwd = {-vi[8], -vi[9], -vi[10]};
    c.cameraPos = {cam[96], cam[97], cam[98]};
    c.cameraNear = cam[104];
    c.cameraFar = cam[105];
    c.cameraFOV = cam[114];
    c.cameraAspectRatio = in.depth.height ? static_cast<float>(in.depth.width) / in.depth.height : 1.f;
    c.depthInverted = sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.reset = (in.reset || !in.havePrevCamera) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;
}
void FillIdleConstants(sl::Constants& c) {
    Store(kIdentity, c.cameraViewToClip);
    Store(kIdentity, c.clipToCameraView);
    Store(kIdentity, c.clipToLensClip);
    Store(kIdentity, c.clipToPrevClip);
    Store(kIdentity, c.prevClipToClip);
    c.jitterOffset = {0.0f, 0.0f};
    c.mvecScale = {1.0f, 1.0f};
    c.cameraPinholeOffset = {0.0f, 0.0f};
    c.cameraPos = {0.0f, 0.0f, 0.0f};
    c.cameraUp = {0.0f, 1.0f, 0.0f};
    c.cameraRight = {1.0f, 0.0f, 0.0f};
    c.cameraFwd = {0.0f, 0.0f, -1.0f};
    c.cameraNear = 1.0f;
    c.cameraFar = 1000.0f;
    c.cameraFOV = 1.0f;
    c.cameraAspectRatio = 16.f / 9.f;
    c.depthInverted = sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.reset = sl::Boolean::eTrue;
}

sl::Resource MakeResource(const Tf3FgImage& im) {
    sl::Resource r(sl::ResourceType::eTex2d, reinterpret_cast<void*>(im.image), nullptr,
                   reinterpret_cast<void*>(im.view), static_cast<uint32_t>(im.layout));
    r.width = im.width;
    r.height = im.height;
    r.nativeFormat = static_cast<uint32_t>(im.format);
    r.mipLevels = 1;
    r.arrayLayers = 1;
    r.flags = 0;
    r.usage = im.usage;
    return r;
}

void SetMode(sl::DLSSGMode mode, const Tf3FgInputs* in) {
    uint32_t frames = static_cast<uint32_t>(g_set.frames);
    if (!slDLSSGSetOptions_ || (g_modeKnown && mode == g_mode && frames == g_modeFrames)) return;
    sl::DLSSGOptions o{};
    o.mode = mode;
    o.numFramesToGenerate = frames;
    o.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
    if (in) {  // hints, so its resources fit the first time
        o.mvecDepthWidth = in->mvec.width;
        o.mvecDepthHeight = in->mvec.height;
        o.colorWidth = in->hudless.width;
        o.colorHeight = in->hudless.height;
        o.mvecBufferFormat = static_cast<uint32_t>(in->mvec.format);
        o.depthBufferFormat = static_cast<uint32_t>(in->depth.format);
        o.hudLessBufferFormat = static_cast<uint32_t>(in->hudless.format);
    }
    sl::Result r = slDLSSGSetOptions_(kViewport, o);
    Log("DLSS Frame Generation %s, %u generated per rendered frame (result %d)",
        mode == sl::DLSSGMode::eOn ? "on" : "off", frames, static_cast<int>(r));
    g_mode = mode;
    g_modeFrames = frames;
    g_modeKnown = true;
}

void LogState() {
    ++g_framesSinceLog;
    DWORD now = GetTickCount();
    if (!slDLSSGGetState_ || now - g_lastStateLog < 10000) return;
    sl::DLSSGState s{};
    if (slDLSSGGetState_(kViewport, s, nullptr) == sl::Result::eOk)
        Log("DLSS-G: status 0x%x, %u frames presented per rendered frame, %llu frames rendered in %.1f s, at most %u "
            "generated",
            static_cast<uint32_t>(s.status), s.numFramesActuallyPresented,
            static_cast<unsigned long long>(g_framesSinceLog), (now - g_lastStateLog) / 1000.0, s.numFramesToGenerateMax);
    g_lastStateLog = now;
    g_framesSinceLog = 0;
}

void OnSubmit() {
    if (!g_deviceReady || g_submitStarted.exchange(true)) return;
    Marker(sl::PCLMarker::eSimulationEnd);
    Marker(sl::PCLMarker::eRenderSubmitStart);
}

bool Focused() {
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    return pid == GetCurrentProcessId();
}

// At the game's present: tags, constants and mode for this frame.
void ProvideFrame(const Tf3FgInputs* in) {
    if (!g_deviceReady || !g_token) return;
    static bool wasDown = false;
    bool focused = Focused();
    bool down = focused && (GetAsyncKeyState(VK_CONTROL) & 0x8000) && (GetAsyncKeyState(VK_SHIFT) & 0x8000) &&
                (GetAsyncKeyState('F') & 0x8000);
    if (down && !wasDown) {
        g_userOn = !g_userOn;
        Log("Ctrl+Shift+F: frame generation %s", g_userOn ? "on" : "off");
    }
    wasDown = down;
    sl::Constants c{};
    if (in) FillConstants(c, *in);
    else FillIdleConstants(c);
    slSetConstants_(c, *g_token, kViewport);
    if (in) {
        sl::Resource depth = MakeResource(in->depth), mvec = MakeResource(in->mvec), hudless = MakeResource(in->hudless);
        sl::Extent de{0, 0, in->depth.width, in->depth.height}, me{0, 0, in->mvec.width, in->mvec.height},
            he{0, 0, in->hudless.width, in->hudless.height};
        sl::ResourceTag tags[3] = {
            sl::ResourceTag(&depth, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, &de),
            sl::ResourceTag(&mvec, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, &me),
            sl::ResourceTag(&hudless, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, &he),
        };
        slSetTagForFrame_(*g_token, kViewport, tags, 3, nullptr);
    } else {
        sl::ResourceTag tags[3] = {
            sl::ResourceTag(nullptr, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent),
            sl::ResourceTag(nullptr, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent),
            sl::ResourceTag(nullptr, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent),
        };
        slSetTagForFrame_(*g_token, kViewport, tags, 3, nullptr);
    }
    // off without a 3D frame (menus, loading) and while the window isn't in front
    SetMode(in && g_userOn && focused ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff, in);
    LogState();
}

// ---- Vulkan interception -------------------------------------------------------------------------------
HMODULE g_vulkan = nullptr;
using PFN_GetProcAddress = FARPROC(WINAPI*)(HMODULE, LPCSTR);
PFN_GetProcAddress g_realGetProcAddress = nullptr;

#define FGH_REAL(X)                                                                                              \
    X(GetInstanceProcAddr) X(GetDeviceProcAddr) X(CreateInstance) X(DestroyInstance) X(EnumeratePhysicalDevices) \
    X(CreateWin32SurfaceKHR) X(DestroySurfaceKHR) X(CreateDevice) X(DestroyDevice) X(CreateSwapchainKHR)        \
    X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) X(AcquireNextImageKHR) X(QueuePresentKHR) X(DeviceWaitIdle) \
    X(QueueSubmit) X(QueueSubmit2)
struct Real {
#define X(n) PFN_vk##n n = nullptr;
    FGH_REAL(X)
#undef X
} real;
#define FGH_SL_INSTANCE(X) \
    X(CreateInstance) X(EnumeratePhysicalDevices) X(CreateDevice) X(CreateWin32SurfaceKHR) X(DestroySurfaceKHR)
#define FGH_SL_DEVICE(X)                                                                                       \
    X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR) X(AcquireNextImageKHR) X(QueuePresentKHR) \
    X(DeviceWaitIdle)
struct SlProxies {
#define X(n) PFN_vk##n n = nullptr;
    FGH_SL_INSTANCE(X)
    FGH_SL_DEVICE(X)
#undef X
} slp;
#define VIA_SL(n) (slp.n ? slp.n : real.n)

PFN_vkGetPhysicalDeviceSurfacePresentModesKHR real_GetPhysicalDeviceSurfacePresentModesKHR = nullptr;
VkInstance g_instance = VK_NULL_HANDLE;
VkPhysicalDevice g_phys = VK_NULL_HANDLE;
VkDevice g_device = VK_NULL_HANDLE;

PFN_vkVoidFunction Intercept(const char* name, PFN_vkVoidFunction realFn);

PFN_vkVoidFunction LoaderProc(const char* name) {
    return g_vulkan && g_realGetProcAddress ? reinterpret_cast<PFN_vkVoidFunction>(g_realGetProcAddress(g_vulkan, name))
                                            : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Hook_GetInstanceProcAddr(VkInstance instance, const char* name) {
    return Intercept(name, real.GetInstanceProcAddr(instance, name));
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL Hook_GetDeviceProcAddr(VkDevice device, const char* name) {
    return Intercept(name, real.GetDeviceProcAddr(device, name));
}

VKAPI_ATTR VkResult VKAPI_CALL Hook_CreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* alloc,
                                                   VkInstance* out) {
    if (!real.CreateInstance) real.CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(LoaderProc("vkCreateInstance"));
    if (!real.GetInstanceProcAddr)
        real.GetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(LoaderProc("vkGetInstanceProcAddr"));
    if (SlLoadAndInit()) {
#define X(n) slp.n = reinterpret_cast<PFN_vk##n>(slGIPA(VK_NULL_HANDLE, "vk" #n));
        FGH_SL_INSTANCE(X)
#undef X
    }
    // Ask for our layer by name too, not only through VK_INSTANCE_LAYERS / VK_LOADER_LAYERS_ENABLE
    // (version.dll sets them): with Streamline creating the instance, the variables alone were not
    // always honoured. The loader finds it through VK_ADD_LAYER_PATH either way.
    VkInstanceCreateInfo withLayer = *ci;
    std::vector<const char*> layers(ci->ppEnabledLayerNames, ci->ppEnabledLayerNames + ci->enabledLayerCount);
    bool asked = false;
    for (const char* l : layers) asked |= l && strcmp(l, "VK_LAYER_TF3_dlss") == 0;
    wchar_t dis[8] = {};
    bool disabled = GetEnvironmentVariableW(L"TF3_DLSS_DISABLE", dis, 8) && dis[0] == L'1';
    if (!asked && !disabled) {
        layers.push_back("VK_LAYER_TF3_dlss");
        withLayer.enabledLayerCount = (uint32_t)layers.size();
        withLayer.ppEnabledLayerNames = layers.data();
    }
    for (uint32_t i = 0; i < withLayer.enabledLayerCount; ++i) Log("  instance layer %s", withLayer.ppEnabledLayerNames[i]);
    for (const wchar_t* v : {L"VK_ADD_LAYER_PATH", L"VK_INSTANCE_LAYERS", L"VK_LOADER_LAYERS_ENABLE",
                             L"VK_LOADER_LAYERS_DISABLE", L"VK_LAYER_PATH", L"VK_LOADER_DEBUG"}) {
        wchar_t buf[2048] = {};
        DWORD len = GetEnvironmentVariableW(v, buf, 2048);
        Log("  at vkCreateInstance: %ls = %ls", v, len ? buf : L"(not set)");
    }
    VkResult r = VIA_SL(CreateInstance)(&withLayer, alloc, out);
    if (r == VK_ERROR_LAYER_NOT_PRESENT && withLayer.ppEnabledLayerNames != ci->ppEnabledLayerNames) {
        Log("vkCreateInstance: the loader can't find VK_LAYER_TF3_dlss (VK_ADD_LAYER_PATH?); without it");
        r = VIA_SL(CreateInstance)(ci, alloc, out);
    }
    if (r != VK_SUCCESS && slp.CreateInstance) {
        Log("vkCreateInstance through Streamline failed (%d); retrying without it", r);
        SlShutdown();
        slp = SlProxies{};
        r = real.CreateInstance(ci, alloc, out);
    }
    Log("vkCreateInstance -> %d%s", r, slp.CreateInstance ? " (through Streamline)" : "");
    if (r == VK_SUCCESS) {
        g_instance = *out;
        real_GetPhysicalDeviceSurfacePresentModesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
            real.GetInstanceProcAddr(g_instance, "vkGetPhysicalDeviceSurfacePresentModesKHR"));
        if (!real.GetDeviceProcAddr)
            real.GetDeviceProcAddr =
                reinterpret_cast<PFN_vkGetDeviceProcAddr>(real.GetInstanceProcAddr(g_instance, "vkGetDeviceProcAddr"));
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL Hook_DestroyInstance(VkInstance instance, const VkAllocationCallbacks* alloc) {
    real.DestroyInstance(instance, alloc);
    if (instance == g_instance) g_instance = VK_NULL_HANDLE;
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_EnumeratePhysicalDevices(VkInstance i, uint32_t* n, VkPhysicalDevice* d) {
    return VIA_SL(EnumeratePhysicalDevices)(i, n, d);
}
HWND g_gameWindow = nullptr;
VKAPI_ATTR VkResult VKAPI_CALL Hook_CreateWin32SurfaceKHR(VkInstance i, const VkWin32SurfaceCreateInfoKHR* ci,
                                                          const VkAllocationCallbacks* a, VkSurfaceKHR* out) {
    if (ci) g_gameWindow = ci->hwnd;
    return VIA_SL(CreateWin32SurfaceKHR)(i, ci, a, out);
}

// The game's window against its monitor. Windows can hand a swapchain straight to the display (independent
// flip, which frame generation's pacing and G-Sync rely on) only if it covers the monitor exactly; a window a
// pixel larger or smaller is composed by the desktop window manager instead.
void LogWindow(const VkSwapchainCreateInfoKHR* ci) {
    HWND w = g_gameWindow;
    if (!w || !IsWindow(w)) return;
    RECT wr{}, cr{};
    GetWindowRect(w, &wr);
    GetClientRect(w, &cr);
    POINT tl{0, 0};
    ClientToScreen(w, &tl);
    MONITORINFOEXA mi{};
    mi.cbSize = sizeof mi;
    GetMonitorInfoA(MonitorFromWindow(w, MONITOR_DEFAULTTONEAREST), &mi);
    LONG style = GetWindowLongA(w, GWL_STYLE), ex = GetWindowLongA(w, GWL_EXSTYLE);
    const RECT& m = mi.rcMonitor;
    bool covers = tl.x == m.left && tl.y == m.top && cr.right == m.right - m.left && cr.bottom == m.bottom - m.top;
    Log("window: client %ldx%ld at %ld,%ld, window rect %ld,%ld-%ld,%ld, monitor %s %ld,%ld-%ld,%ld, style 0x%lx%s%s, "
        "ex 0x%lx; swapchain %ux%u, %u images -> %s",
        cr.right, cr.bottom, tl.x, tl.y, wr.left, wr.top, wr.right, wr.bottom, mi.szDevice, m.left, m.top, m.right,
        m.bottom, (unsigned long)style, (style & WS_POPUP) ? " popup" : "", (style & WS_CAPTION) ? " caption" : "",
        (unsigned long)ex, ci->imageExtent.width, ci->imageExtent.height, ci->minImageCount,
        covers ? "covers the monitor exactly" : "does NOT cover the monitor exactly (composed by the desktop)");
}
VKAPI_ATTR void VKAPI_CALL Hook_DestroySurfaceKHR(VkInstance i, VkSurfaceKHR s, const VkAllocationCallbacks* a) {
    VIA_SL(DestroySurfaceKHR)(i, s, a);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                                 const VkAllocationCallbacks* alloc, VkDevice* out) {
    VkResult r = VIA_SL(CreateDevice)(phys, ci, alloc, out);
    Log("vkCreateDevice -> %d%s", r, slp.CreateDevice ? " (through Streamline)" : "");
    if (r != VK_SUCCESS) return r;
    g_device = *out;
    g_phys = phys;
    if (g_slActive && slp.CreateDevice) {
#define X(n) slp.n = reinterpret_cast<PFN_vk##n>(slGDPA(g_device, "vk" #n));
        FGH_SL_DEVICE(X)
#undef X
        SlOnDeviceCreated(phys);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL Hook_DestroyDevice(VkDevice device, const VkAllocationCallbacks* alloc) {
    if (device == g_device) {
        // the layer shares NGX with Streamline, whose shutdown takes it down: the layer lets go first
        if (g_bridge.attached && g_bridge.beforeShutdown) g_bridge.beforeShutdown();
        SlShutdown();
        slp = SlProxies{};
    }
    real.DestroyDevice(device, alloc);
    if (device == g_device) g_device = VK_NULL_HANDLE;
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* ci,
                                                       const VkAllocationCallbacks* alloc, VkSwapchainKHR* out) {
    VkSwapchainCreateInfoKHR patched = *ci;
    LogWindow(ci);
    if (g_deviceReady && g_vsyncOffRequired && ci->presentMode == VK_PRESENT_MODE_FIFO_KHR &&
        real_GetPhysicalDeviceSurfacePresentModesKHR) {
        // Frame generation paces frames itself and needs VSync off on Vulkan.
        uint32_t n = 0;
        real_GetPhysicalDeviceSurfacePresentModesKHR(g_phys, ci->surface, &n, nullptr);
        std::vector<VkPresentModeKHR> modes(n);
        real_GetPhysicalDeviceSurfacePresentModesKHR(g_phys, ci->surface, &n, modes.data());
        for (VkPresentModeKHR want : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR})
            if (std::find(modes.begin(), modes.end(), want) != modes.end()) {
                patched.presentMode = want;
                Log("swapchain %ux%u: present mode %d instead of FIFO, for frame generation", ci->imageExtent.width,
                    ci->imageExtent.height, (int)want);
                break;
            }
    }
    VkResult r = VIA_SL(CreateSwapchainKHR)(device, &patched, alloc, out);
    if (r != VK_SUCCESS && slp.CreateSwapchainKHR) {
        Log("frame generation could not attach to the swapchain (%d); continuing without it", r);
        g_deviceReady = false;
        g_token = nullptr;
#define X(n) slp.n = nullptr;
        FGH_SL_DEVICE(X)
#undef X
        r = real.CreateSwapchainKHR(device, ci, alloc, out);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL Hook_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR s, const VkAllocationCallbacks* a) {
    VIA_SL(DestroySwapchainKHR)(d, s, a);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_GetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR s, uint32_t* n, VkImage* im) {
    return VIA_SL(GetSwapchainImagesKHR)(d, s, n, im);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_AcquireNextImageKHR(VkDevice d, VkSwapchainKHR s, uint64_t t, VkSemaphore sem,
                                                        VkFence f, uint32_t* i) {
    return VIA_SL(AcquireNextImageKHR)(d, s, t, sem, f, i);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_DeviceWaitIdle(VkDevice d) {
    return VIA_SL(DeviceWaitIdle)(d);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence f) {
    OnSubmit();
    return real.QueueSubmit(q, n, s, f);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f) {
    OnSubmit();
    return real.QueueSubmit2(q, n, s, f);
}
VKAPI_ATTR VkResult VKAPI_CALL Hook_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
    if (!g_bridge.attached) return VIA_SL(QueuePresentKHR)(queue, info);
    Tf3FgInputs in{};
    bool have = g_bridge.getInputs(&in) && in.valid && info->swapchainCount == 1;
    g_bridge.gamePresent(queue, info);  // the layer's once-per-frame work (it skips it in its own present hook)
    if (g_deviceReady) {
        ProvideFrame(have ? &in : nullptr);
        if (g_token) {
            if (g_submitStarted) Marker(sl::PCLMarker::eRenderSubmitEnd);
            Marker(sl::PCLMarker::ePresentStart);
        }
    }
    VkResult r = VIA_SL(QueuePresentKHR)(queue, info);
    if (g_deviceReady && g_token) {
        Marker(sl::PCLMarker::ePresentEnd);
        BeginFrame();
    }
    return r;
}

struct HookEntry {
    const char* name;
    void* hook;
    void** slot;
};
#define FGH_ENTRY(n) {"vk" #n, reinterpret_cast<void*>(&Hook_##n), reinterpret_cast<void**>(&real.n)},
const HookEntry kHooks[] = {FGH_REAL(FGH_ENTRY)};
#undef FGH_ENTRY

PFN_vkVoidFunction Intercept(const char* name, PFN_vkVoidFunction realFn) {
    if (!realFn || !name) return realFn;
    for (const HookEntry& h : kHooks)
        if (strcmp(h.name, name) == 0) {
            if (!*h.slot) *h.slot = reinterpret_cast<void*>(realFn);
            return reinterpret_cast<PFN_vkVoidFunction>(h.hook);
        }
    return realFn;
}

bool IsVulkanLoader(HMODULE mod) {
    if (!mod) return false;
    if (mod == g_vulkan) return true;
    wchar_t path[MAX_PATH];
    DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
    if (!len) return false;
    const wchar_t* base = wcsrchr(path, L'\\');
    base = base ? base + 1 : path;
    if (_wcsicmp(base, L"vulkan-1.dll") != 0) return false;
    if (!g_vulkan) {
        g_vulkan = mod;
        Log("Vulkan loader: %ls", path);
    }
    return true;
}

FARPROC WINAPI Hook_GetProcAddress(HMODULE mod, LPCSTR name) {
    FARPROC fn = g_realGetProcAddress(mod, name);
    if (!fn || IS_INTRESOURCE(name) || name[0] != 'v' || name[1] != 'k' || !IsVulkanLoader(mod)) return fn;
    return reinterpret_cast<FARPROC>(Intercept(name, reinterpret_cast<PFN_vkVoidFunction>(fn)));
}

// Replace one entry in the import address table of `mod`.
bool PatchImport(HMODULE mod, const char* dll, const char* func, void* hook, void** original) {
    auto base = reinterpret_cast<uint8_t*>(mod);
    auto dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return false;
    for (auto imp = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); imp->Name; ++imp) {
        if (_stricmp(reinterpret_cast<const char*>(base + imp->Name), dll) != 0 || !imp->OriginalFirstThunk) continue;
        auto names = reinterpret_cast<IMAGE_THUNK_DATA*>(base + imp->OriginalFirstThunk);
        auto addrs = reinterpret_cast<IMAGE_THUNK_DATA*>(base + imp->FirstThunk);
        for (; names->u1.AddressOfData; ++names, ++addrs) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            auto byName = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            if (strcmp(reinterpret_cast<const char*>(byName->Name), func) != 0) continue;
            DWORD oldProtect;
            if (!VirtualProtect(&addrs->u1.Function, sizeof(void*), PAGE_READWRITE, &oldProtect)) return false;
            *original = reinterpret_cast<void*>(addrs->u1.Function);
            addrs->u1.Function = reinterpret_cast<ULONG_PTR>(hook);
            VirtualProtect(&addrs->u1.Function, sizeof(void*), oldProtect, &oldProtect);
            return true;
        }
    }
    return false;
}

}  // namespace

// From version.dll's DllMain, after the layer was enabled. Kernel32 calls only until the game runs.
void Install(HMODULE self) {
    wchar_t dir[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(self, dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    std::wstring d(dir, n);
    g_modDir = d.substr(0, d.find_last_of(L'\\') + 1) + L"TF3-DLSS\\";
    LoadSettings();
    if (!g_set.enabled) return;  // frame_generation=0: version.dll stays a plain pass-through
    g_t0 = GetTickCount();
    g_log = _wfsopen((g_modDir + L"tf3_dlss_fg.log").c_str(), L"w", _SH_DENYNO);
    Log("frame generation host: frame_generation=1, fg_frames=%d", g_set.frames);
    for (const wchar_t* v : {L"VK_ADD_LAYER_PATH", L"VK_INSTANCE_LAYERS", L"VK_LOADER_LAYERS_ENABLE",
                             L"VK_LOADER_LAYERS_DISABLE", L"VK_LAYER_PATH", L"VK_LOADER_DEBUG"}) {
        wchar_t buf[2048] = {};
        DWORD len = GetEnvironmentVariableW(v, buf, 2048);
        Log("  %ls = %ls", v, len ? buf : L"(not set)");
    }
    HMODULE exe = GetModuleHandleW(nullptr);
    void* original = nullptr;
    if (PatchImport(exe, "KERNEL32.dll", "GetProcAddress", reinterpret_cast<void*>(&Hook_GetProcAddress), &original)) {
        g_realGetProcAddress = reinterpret_cast<PFN_GetProcAddress>(original);
        Log("hooked the game's GetProcAddress import");
    } else {
        Log("could not hook the game's GetProcAddress import: frame generation unavailable");
        return;
    }
    // SDL creates the window surface with Vulkan functions it looks up itself; Streamline must see that
    // call to know which window the swapchain belongs to.
    if (HMODULE sdl = GetModuleHandleW(L"SDL2.dll")) {
        if (PatchImport(sdl, "KERNEL32.dll", "GetProcAddress", reinterpret_cast<void*>(&Hook_GetProcAddress), &original))
            Log("hooked SDL2.dll's GetProcAddress import");
    } else {
        Log("SDL2.dll isn't loaded yet; only the game's own lookups are routed");
    }
}

}  // namespace fghost
