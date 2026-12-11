param([int]$Seconds = 180, [switch]$NoEsc, [switch]$NoFocus)
# Play-test loop: camera moves and Esc menu open/close until a GPU crash or the time is up.
. $PSScriptRoot\ctl.ps1
if (-not $env:TF3_GAME_DIR) { throw 'Set $env:TF3_GAME_DIR to the game folder first (see README.md)' }
$d = "$env:TF3_GAME_DIR\TF3-DLSS"
$t0 = Get-Date; $i = 0
function Crashed { (Select-String -Path "$d\tf3_dlss.log" -Pattern '\[gpu-crash\]' -Quiet -ErrorAction SilentlyContinue) -or -not (GameUp) }
while (((Get-Date) - $t0).TotalSeconds -lt $Seconds) {
  if (Crashed) { break }
  if (-not $NoFocus) { $f = Focus }
  switch ($i % 4) {
    0 { Key 'w' 900; Key 'd' 700 }
    1 { if (-not $NoEsc) { Key 'esc'; Start-Sleep 3; Key 'esc' } }
    2 { Wheel 3; Start-Sleep -Milliseconds 500; Wheel -3 }
    3 { Key 's' 900; Key 'a' 700 }
  }
  $i++; Start-Sleep 4
}
$el = [int]((Get-Date) - $t0).TotalSeconds
if (Crashed) { "CRASH after $el s ($i actions)"; Get-Content "$d\tf3_dlss.log" | Select-String 'gpu-crash\] (the GPU|queue)' | ForEach-Object Line }
else { "no crash in $el s ($i actions)" }
