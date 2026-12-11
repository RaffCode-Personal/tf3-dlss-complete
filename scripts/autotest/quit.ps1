# Close the game: ask its window first, then end the process. Keeps the run's logs.
param([string]$Keep = '')
if (-not $env:TF3_GAME_DIR) { throw 'Set $env:TF3_GAME_DIR to the game folder first (see README.md)' }
$g = $env:TF3_GAME_DIR
$p = Get-Process TransportFever3 -ErrorAction SilentlyContinue
if ($p) {
  $p.CloseMainWindow() | Out-Null; Start-Sleep 6
  $p = Get-Process TransportFever3 -ErrorAction SilentlyContinue
  if ($p) { Stop-Process -Id $p.Id -Force; Start-Sleep 3 }
}
if ($Keep) { $k = "$PSScriptRoot\..\..\_work\runs\$Keep"; New-Item -ItemType Directory -Force $k | Out-Null; Copy-Item "$g\TF3-DLSS\tf3_dlss*.*" $k -ErrorAction SilentlyContinue }
"game running: $([bool](Get-Process TransportFever3 -ErrorAction SilentlyContinue))"
