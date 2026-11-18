# Development notes: object motion, frame generation, crash hunting (17–18 Nov 2026)

Where this fork of [lucasmokwa/tf3-dlss](https://github.com/lucasmokwa/tf3-dlss) stands, what was learned
on the way, and what is still open. Branch `work` on top of upstream.

## Update, 18 Nov night (autonomous test session)

Both open problems are fixed and verified in game (RTX 5090, 4K, 50% render scale, game MSAA 4x):

- **Floaty ground: the game's depth buffer is 4x multisampled.** Neither the motion pass's `sampler2D` nor
  a buffer copy can read a multisampled image. The raw data looked like a 2×-zoomed quarter of the scene
  (buffer copy) or like stacked bands of a different view (shader read), so camera motion vectors were
  wrong almost everywhere. Now the layer copies the scene depth into an R32F image (`depth_snapshot=1`,
  `depth_snap_ms.comp`, sample 0) right before the tonemap pass. The motion pass, the object pass, DLSS
  and frame generation all read that copy. Camera-test check (`tools/mvcap_check.py`): with the vectors
  applied, the remaining image error now drops to the level of a still frame (pan: 6.6 → 2.4; before
  the fix 6.6 → 5.9).
- **Esc crash: the blit swap bound our descriptor set for draws that don't own it.** Every draw after
  RCAS that still had RCAS's output bound got our replacement set, bound with the *blit's* pipeline layout.
  That included UI and menu draws with other pipeline layouts. Binding a set with an incompatible layout
  disturbs the lower sets those draws use, and the GPU then read garbage descriptors. The menu draws
  three such pipelines. Bisected in game: `blit_swap=0` gave no crash in 3 min of Esc menus; the
  swap as it was crashed within seconds of opening the menu. Now only a draw whose pipeline layout is the
  one the set was bound with gets swapped (`[blit] … not its own, left alone` in the log). Result: 200+ s
  soaks with 10 menu openings each, with and without frame generation, and no crash.
- Also: replacement sets are dropped when the game destroys their set layout (handles get reused).
  `version.dll` does nothing in an elevated game unless the layer is registered in HKLM, so Steam
  launches as administrator stay vanilla.
- **Unattended testing**: `scripts/autotest/` starts the game directly (not elevated, so no HKLM entry is
  needed and input works), loads the last save, drives camera/Esc/camera test, and quits.
  See its README.

How to play with the mod now: the desktop shortcut "Transport Fever 3 (DLSS mod)" starts
`TransportFever3.exe` directly (Steam must be running; the `steam_appid.txt` next to the exe stops it from
relaunching itself through Steam). Started from the elevated Steam client the game runs vanilla, unless the
layer is registered in HKLM (see Installing). Installed cfg: frame_generation=1, jitter=1,
object_motion=1, skin_motion=1, debug_keys=0. The game folder has the mod installed again (build `c3c080d`
and later); to go vanilla, move `version.dll`, `steam_appid.txt` and `TF3-DLSS\` out.

**State before the night session (superseded above):** the game folder is vanilla again (see [Uninstalled](#uninstalled)). The last
build (`654fa3f`) runs: DLSS SR works, frame generation works and was stable for minutes, people get motion
vectors. **Two known problems remain:** the game crashes when opening the menu (Esc), and the ground still
looked "floaty" in the last test (see [Open problems](#open-problems)).

## Setup

| What | Where |
|---|---|
| Repo (development happened in a cloud copy; synced with git bundles) | `%USERPROFILE%\Dev\tf3-dlss`, branch `work` |
| Build | `$env:VULKAN_SDK='C:\VulkanSDK\1.4.363.0'; scripts\build.ps1 -StreamlineSdk %USERPROFILE%\Dev\tf3-framegen-nostutter\src\external\streamline` |
| Outputs | `build\proxy\version.dll` (drop-in + frame generation host), `build\bin\` (layer, NGX DLLs, `streamline\`) |
| Linux test harness | `cmake -S harness -B build/harness -G Ninja && cmake --build build/harness && harness/run.sh` (lavapipe + Khronos validation) |
| Archive of everything removed from the game folder | `%USERPROFILE%\Dev\tf3-dlss-archive\2026-11-18\removed-from-game-folder\` |
| Earlier FG-only mod work (WhiteTortoise, profiler stripped) | `%USERPROFILE%\Dev\tf3-framegen-nostutter` |

### Installing a build (manual)

1. Quit the game. It runs elevated (Steam does), so it can't be stopped from a normal shell; ask, don't kill.
2. `version.dll` → game folder; `build\bin\*` → `<game>\TF3-DLSS\bin\`; `tf3_dlss.cfg` → `<game>\TF3-DLSS\`.
3. Copy `nvngx_dlssg.dll` next to the layer (`TF3-DLSS\bin\`); since `f8ba0a8` the build does this.
4. **Elevated games need the layer registered in HKLM.** The Vulkan loader ignores `VK_ADD_LAYER_PATH` /
   `VK_INSTANCE_LAYERS` in high-integrity processes. Register the manifest (needs admin):
   `HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers`, value name = full path to
   `TF3-DLSS\bin\VkLayer_tf3_dlss.json`, DWORD 0. The FG host then enables `VK_LAYER_TF3_dlss` by name at
   `vkCreateInstance`. Removed again on 18 Nov.

## What was built

### Object motion (`159c62b`, `layer/src/obj_match.h`)
- Instances are matched frame to frame per mesh: exact position → velocity prediction → near (≤ 4 units)
  → far but unambiguous (ratio test). One-to-one.
- A flat open-addressing table (splitmix64-spread keys) replaced node maps. Regular grid positions collided
  in linear probing, which first made it 10 ms per frame. Below 512 copies a plain scan is used.
- Synthetic tests are in `harness/obj_match_test.cpp`: fast trains, stop-and-go, passing trains, pop-in, and
  a 3000-car city.

### Skinned models (`c634044`, `layer/shaders/skin_mv.vert`)
- TF3 skins in the vertex shader. The joints are in `LAYOUT_UBO(3, 11) uniform Skinned { mat4 joints[45]; }`.
  `attrInfluence` is a vec4: the integer part is the joint, the fraction is the weight, and the weights sum to 1
  (0.999 counts as 1). There is no model matrix.
- The layer reads the joint matrices at submit, matches each skinned draw to last frame's by its joint-0
  translation, and replays the draw with current and previous joints into the motion-vector image.
- Exact in the harness, including on the RTX 5090 (worst 0.003 px). `skin_motion=1` (needs `object_motion=1`).

### Frame generation (`143d43c`, `layer/proxy/fg_host.cpp`, `fg_bridge.h`)
- NVIDIA Streamline 2.14.1 (DLSS-G, Reflex, PCL), hosted in `version.dll`. It patches the GetProcAddress
  imports of the exe and SDL2 so `vk*` calls go through Streamline's manual hooking.
- The layer exports `tf3dlss_FgAttach/FgGetInputs/FgGamePresent`. Inputs: depth (R32F), motion vectors
  (R16G16F), hudless colour (the DLSS output), jitter, and the camera (row-major,
  GL z remapped with `T = {1,0,0,0, 0,1,0,0, 0,0,0.5,0, 0,0,0.5,1}`).
- `frame_generation=1`, `fg_frames=1`. Ctrl+Shift+F toggles it. FG turns off without a 3D frame or without focus.
- NGX is process-wide and the layer initialises it first, so **`nvngx_dlssg.dll` must sit next to the layer**,
  not only in Streamline's folder. Otherwise DLSS-G reports "not available".
- Swapchain: FIFO is turned into IMMEDIATE/MAILBOX, because DLSS-G requires VSync off.
- Not done yet: waiting on DLSS-G's inputs-processing fence before the next frame overwrites the tagged
  inputs (`eValidUntilPresent`).

### Robustness and diagnostics (`f8ba0a8`, `f82a381`)
- **No GPU waits under the layer lock.** With FG, Streamline's threads submit and present through the
  layer, so `vkDeviceWaitIdle` under `g_t` could deadlock (the "froze, Windows asked to close it" hang).
  Objects the GPU may still use are now retired and destroyed 8 frames later (`Retire`, `RenewPool`).
  `WaitIdle` logs `[sync] … (reason)`; only device destruction, the debug view, FSR and the info box still use it.
- **Hang watchdog** (`layer/src/hang_watch.h`): with no game frame for 6 s it writes every thread's stack
  (dbghelp, local PDBs) and the lock state to `tf3_dlss_hang.log`, plus `tf3_dlss_hang.dmp`.
- **GPU crash report** (`gpu_crash_info=1`): NV checkpoints at the start of every game command buffer,
  between the layer's passes, and around the game's final blit. After a device lost it also logs the last
  32 frames (upscaled, blit swapped, FG inputs, submits) and any change in those from frame to frame.

### Last commit (`654fa3f`), not working as intended in game
- `depth_snapshot=1`: copies the scene depth into an R32F image right before the tonemap pass, and the layer
  reads that copy (see the floaty-ground finding below). It was active in game (`[depth] … use the depth
  copy`), but the ground was still reported floaty, so this is either not the whole cause or not the cause.
- `blit_copy=1`: meant to copy the DLSS image into the game's FSR output so the game's blit stays
  untouched. **It didn't engage**: the image the layer calls "RCAS output" is 1920×1081 (render size), and the
  game's final blit itself stretches it to 4K. So it fell back to the old descriptor swap.

## Findings

### Floaty ground: the depth the motion pass read was wrong
Camera-test recordings (Ctrl+Shift+T, frame generation off, before `654fa3f`) checked with
`tools/mvcap_check.py`:
- The recorded depth showed the **top-left quarter of the scene at twice the scale**, as if drawn with a
  3840×2162 viewport into the 1920×1081 depth buffer. The colour was right.
- Reprojecting with the correctly scaled depth reproduced the real block motion within about 1 px. So the
  camera matrices are right and only the depth was wrong.
- The stored motion vectors didn't even match the recorded depth. They agreed only in 128-row bands, and
  elsewhere were ≈0 (depth 1 = cleared). So the depth was **being drawn while the motion pass read it**.
- All of the layer's barriers are ALL_COMMANDS. That suggests the writer is on the game's **second queue**:
  the crash report shows two queues, both getting game command buffers.
- Open question: which pass draws that 2×-viewport depth, and whether it also races the depth copy. Next
  check: record again with `depth_snapshot=1` (the json then has `"depth_r32f": true`) and run
  `tools/mvcap_check.py`. If the copy is right and the ground still floats, the cause is elsewhere: object
  pass, jitter, or DLSS-G inputs.

### Crash when opening the menu (Esc)
- Happens with frame generation on and off. A Nexus page for one of the TF3 DLSS mods reports the same.
- Checkpoints, every time: bottom of pipe = "game: its final blit (swapped input)", top of pipe = "final
  blit done". **The GPU stops in, or right after, the game's final blit that reads the layer's DLSS image
  through the replacement descriptor set.** Streamline logs `waitCPUFence … timed out` about 2–3 s before
  device lost.
- The blit's replacement set (`BlitSet`) is cached per layout, so the same set is used for every draw whose
  sets match that layout.
- Next idea: don't let the game sample our image at all. Do the final 4K stretch ourselves (draw or blit
  `outImage` to the blit's target and skip the game's blit draw), or find what changes in the blit/UI when
  the menu opens (Ctrl+Shift+L draw log at that moment).

### Other things learned
- TF3's frame (50% render scale at 4K): scene at 1920×1081, then tonemap (whose framebuffer holds the scene
  depth), then EASU/RCAS at render size, then the game's blit stretches to 3840×2161, then the UI.
  D24S8 depth, GL-style projection, near 4, far ≈ 1e4.
- In the game's command stream, Streamline's present comes through the layer's `vkQueuePresentKHR`, so
  the layer's once-per-frame work moved to `tf3dlss_FgGamePresent` while FG is attached.
- The first FG-only mod (WhiteTortoise) stuttered because of a profiler snapshot every 2 s. That was stripped
  in `%USERPROFILE%\Dev\tf3-framegen-nostutter`.

## Open problems
1. ~~Esc crash~~ and ~~floaty ground~~: fixed (see the update at the top).
2. One zoom-out capture had an object motion vector of 426 px (`final` vs `cam` slightly worse): probably a
   vehicle matched to the wrong one, or a pop-in. Worth a look with the object pass debug view.
3. Frame generation does not yet wait on DLSS-G's inputs-processing fence before the next frame overwrites
   the tagged inputs (`eValidUntilPresent`). It hasn't crashed, but there may be rare artefacts.
4. `blit_copy` never applies in TF3 (the game's FSR output is render size), so it falls back to the swap.
4. The layer's object/skin resources aren't destroyed at device teardown (validation note at harness exit).
5. Goal still ahead: good enough motion vectors for a DLSS 5 neural rendering mod.

## Uninstalled
On 18 Nov the game folder was returned to vanilla. Everything was moved, not deleted, to
`%USERPROFILE%\Dev\tf3-dlss-archive\2026-11-18\removed-from-game-folder\`:
- `version.dll` (the mod's drop-in and FG host)
- `TF3-DLSS\`: layer, Streamline runtime, cfg, logs, the last crash/hang reports, the 18 Nov camera-test
  recordings (`backup-f82a381\mvcap-before-fix`), and earlier builds in `backup-*`
- `framegen\`, `tf3_framegen.ini`, `tf3_framegen.log`: leftovers of the WhiteTortoise FG mod

The HKLM layer registration was removed too; no Vulkan layer environment variables were set.
To reinstall: [Installing a build](#installing-a-build-manual).
