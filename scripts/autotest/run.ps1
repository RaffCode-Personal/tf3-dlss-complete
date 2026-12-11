param([string]$Name = 'run', [hashtable]$Cfg = @{})
# Start the game (directly, medium integrity: the layer loads through VK_ADD_LAYER_PATH, no HKLM entry
# needed), with cfg values set; click Continue in the main menu and Start Game after loading; wait
# until the game's FSR pass (the 3D world) shows up; focus the window.
. $PSScriptRoot\ctl.ps1
if (-not $env:TF3_GAME_DIR) { throw 'Set $env:TF3_GAME_DIR to the game folder first (see README.md)' }
$g = $env:TF3_GAME_DIR; $d = "$g\TF3-DLSS"
if (Get-Process TransportFever3 -ErrorAction SilentlyContinue) { 'already running'; return }
$c = "$d\tf3_dlss.cfg"; $t = Get-Content $c -Raw
foreach ($k in $Cfg.Keys) {
  if ($t -match "(?m)^$k=") { $t = $t -replace "(?m)^$k=[^\r\n]*", "$k=$($Cfg[$k])" } else { $t += "`r`n$k=$($Cfg[$k])`r`n" }
}
[IO.File]::WriteAllText($c, $t)
Remove-Item "$d\tf3_dlss_hang.log", "$d\tf3_dlss_hang.dmp" -ErrorAction SilentlyContinue
if (-not (Test-Path "$g\steam_appid.txt")) { Set-Content "$g\steam_appid.txt" '3493540' -NoNewline -Encoding ascii }
$p = Start-Process -FilePath "$g\TransportFever3.exe" -WorkingDirectory $g -PassThru
$t0 = Get-Date; $clickedContinue = $false
function InWorld { Select-String -Path "$d\tf3_dlss.log" -Pattern 'FSR pass first seen' -Quiet -ErrorAction SilentlyContinue }
while (((Get-Date) - $t0).TotalSeconds -lt 240) {
  Start-Sleep 4
  if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { 'game exited during start'; return }
  if (InWorld) { break }
  $el = ((Get-Date) - $t0).TotalSeconds
  if (-not $clickedContinue -and $el -gt 25) { Focus | Out-Null; Click 1112 1520; $clickedContinue = $true; continue }
  if ($clickedContinue -and $el -gt 45) { Focus | Out-Null; Click 3580 1960 }   # "Start Game" after loading
}
"pid $($p.Id): in the world after $([int]((Get-Date) - $t0).TotalSeconds) s"
Start-Sleep 3
Focus
