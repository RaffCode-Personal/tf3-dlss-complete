param([string]$Bundle)
# Fetch a bundle from the cloud copy, build, install into the game. The game must not be running.
$ErrorActionPreference = 'Continue'
if (-not $env:TF3_GAME_DIR) { throw 'Set $env:TF3_GAME_DIR to the game folder first (see README.md)' }
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path; $g = $env:TF3_GAME_DIR
Set-Location $repo
if ($Bundle) { git fetch -q $Bundle work 2>$null; git merge --ff-only FETCH_HEAD 2>&1 | Select-Object -Last 1 }
git log --oneline -1
$env:VULKAN_SDK = 'C:\VulkanSDK\1.4.363.0'
if (-not $env:STREAMLINE_SDK) { throw 'Set $env:STREAMLINE_SDK (scripts\get_streamline.ps1 puts it in third_party\streamline)' }
$out = powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -StreamlineSdk $env:STREAMLINE_SDK 2>&1
$out | Select-String -Pattern 'error C|error:|FAILED|stopped|Linking' | Select-Object -First 20
if (Get-Process TransportFever3 -ErrorAction SilentlyContinue) { 'GAME RUNNING - not installed'; return }
Copy-Item "$repo\build\bin\VkLayer_tf3_dlss.dll" "$g\TF3-DLSS\bin\" -Force
Copy-Item "$repo\build\proxy\version.dll" "$g\version.dll" -Force
$ok = (Get-FileHash "$g\TF3-DLSS\bin\VkLayer_tf3_dlss.dll").Hash -eq (Get-FileHash "$repo\build\bin\VkLayer_tf3_dlss.dll").Hash
"installed: $ok"
