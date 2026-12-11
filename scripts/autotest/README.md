# Driving the game for tests (Windows, PowerShell)

Lets a test run start Transport Fever 3, get into the last save, move the camera, open the Esc menu,
record the layer's camera test and quit, without anyone at the keyboard. Paths: set `$env:TF3_GAME_DIR` to the game folder
(`<Steam library>\steamapps\common\Transport Fever 3`) first, and for `deploy.ps1` also
`$env:STREAMLINE_SDK` (for example `third_party\streamline` from `scripts\get_streamline.ps1`); results go
to `_work\` in the repo (ignored by git).

The game is started directly (`TransportFever3.exe` with a `steam_appid.txt` next to it, Steam running),
so it runs with normal rights: the Vulkan loader then honours `VK_ADD_LAYER_PATH` (no HKLM entry needed),
and input can be sent to it and the process ended. Started from a Steam client that runs as administrator
it would be elevated, and none of that works.

| Script | Does |
|---|---|
| `ctl.ps1` | helpers (dot-source): `Shot`, `Click`, `Key 'ctrl+shift+t'`, `Wheel`, `Focus`, `GameUp` |
| `deploy.ps1 -Bundle x.bundle` | fetch a git bundle, build, install the layer and version.dll (game closed) |
| `run.ps1 -Cfg @{frame_generation=1}` | set cfg values, start the game, click Continue / Start Game, wait for the 3D world |
| `soak.ps1 -Seconds 200` | camera moves and Esc menu open/close until a GPU crash or the time is up |
| `camtest.ps1 -Name cap` | run the camera test (needs `debug_keys=1`) and zip `TF3-DLSS\mvcap` |
| `quit.ps1 -Keep name` | close the game (window, then process) and keep the logs under `_work\runs\` |

Recordings are checked with `tools/mvcap_check.py <folder>`.
The click positions in `run.ps1` (Continue, Start Game) are for a 3840×2160 screen.
