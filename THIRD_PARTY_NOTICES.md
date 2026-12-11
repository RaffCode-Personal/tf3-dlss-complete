# Where this code comes from, and third-party notices

This repository is a fork of **[lucasmokwa/tf3-dlss](https://github.com/lucasmokwa/tf3-dlss)** (TF3-DLSS by
Lucas Ravanello Mokwa, MIT). Its frame generation is adapted in part from
**[WhiteTortoise/transportfever3-dlss-framegen](https://github.com/WhiteTortoise/transportfever3-dlss-framegen)**
(DLSS Frame Generation for Transport Fever 3 by WhiteTortoise, MIT). Both are credited here and in
`README.md`. The git history shows every change since the fork.

## TF3-DLSS (upstream)

- **What:** everything up to commit `af11fb4` (16 Oct 2026, upstream `main`): the Vulkan layer with DLSS SR /
  DLAA and FSR 3.1, camera motion vectors, the first object motion pass, jitter, the drop-in `version.dll`,
  the test harness, packaging, CI and the Nexus upload. About 83% of today's `layer/src/layer.cpp` is
  upstream's code.
- **License:** MIT, `Copyright (c) 2026 Lucas` (kept in `LICENSE`).

## DLSS Frame Generation for Transport Fever 3 (WhiteTortoise)

- **What:** parts of `layer/proxy/fg_host.cpp`: the Streamline setup (`slInit` preferences, feature
  loading, manual hooking through the interposer's proxies), PCL frame markers, the camera constants for
  DLSS-G (matrix layout and the clip-z remap), the GetProcAddress import patching and device teardown. Taken
  from its `src/streamline.cpp`, `src/vk_hooks.cpp` and `src/main.cpp` (v0.2.0, commit `346bad5`), adapted.
  Roughly 200 of the file's 550 code lines match it.
- **License:**

```
MIT License

Copyright (c) 2026 WhiteTortoise

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Changes and additions since the fork

Copyright (c) 2026 the TF3-DLSS FG authors (named in `LICENSE`), MIT: object motion matching, skinned-model motion vectors, frame
generation hosting and the layer bridge, the MSAA depth copy, the blit and exit crash fixes, the hang watchdog
and GPU crash report additions, DLSS 5 neural rendering compatibility, camera window handling, frame pacing
diagnostics, unattended test scripts, the motion vector checker: every commit after upstream's `af11fb4`.
This code was written with Claude (Anthropic's Claude Code).

## SDKs and runtimes (not in this repository)

| Component | Used for | License | Ships in a release zip |
|---|---|---|---|
| NVIDIA DLSS SDK (NGX) | DLSS SR / DLAA | NVIDIA RTX SDKs license | `nvngx_dlss.dll` (unmodified) and the NGX library linked into the layer |
| NVIDIA Streamline 2.14.1 | frame generation host | MIT (the Streamline SDK) | `sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll` (production builds, unmodified) |
| NVIDIA DLSS Frame Generation, Reflex | frame generation | NVIDIA RTX SDKs license (`nvngx_dlss.license.txt`); NVIDIA SDK license (`reflex.license.txt`) | `nvngx_dlssg.dll`, `NvLowLatencyVk.dll` (unmodified) |
| AMD FidelityFX SDK 1.1.4 | FSR 3.1 | MIT, Copyright (c) 2024 Advanced Micro Devices, Inc. | `amd_fidelityfx_vk.dll` (signed, unmodified) |
| Khronos Vulkan headers | building | Apache 2.0 or MIT | nothing (headers only) |

This software contains source code provided by NVIDIA Corporation. NVIDIA, GeForce RTX, DLSS and Reflex are
trademarks of NVIDIA Corporation; AMD, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc.
This mod is unofficial and not made or endorsed by Urban Games, NVIDIA or AMD.
