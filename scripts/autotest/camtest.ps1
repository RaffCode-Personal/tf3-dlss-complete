param([string]$Name = 'cap')
# Run the layer's camera test (Ctrl+Shift+T, debug_keys=1) and zip the recordings to _work\<Name>.zip
. $PSScriptRoot\ctl.ps1
if (-not $env:TF3_GAME_DIR) { throw 'Set $env:TF3_GAME_DIR to the game folder first (see README.md)' }
$d = "$env:TF3_GAME_DIR\TF3-DLSS"
if (Test-Path "$d\mvcap") { Move-Item "$d\mvcap" "$PSScriptRoot\..\..\_work\runs\mvcap-old-$(Get-Date -f HHmmss)" }
$before = (Select-String -Path "$d\tf3_dlss.log" -Pattern 'camera test finished').Count
Focus | Out-Null; Shot "$Name-start" 0.25 | Out-Null
Key 'ctrl+shift+t' 150
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt 60) {
  Start-Sleep 2
  if ((Select-String -Path "$d\tf3_dlss.log" -Pattern 'camera test finished').Count -gt $before) { break }
}
Get-Content "$d\tf3_dlss.log" | Select-String 'camera test (finished|started)' | Select-Object -Last 1 | ForEach-Object Line
$o = "$PSScriptRoot\..\..\_work\$Name.zip"
Compress-Archive -Path "$d\mvcap\*" -DestinationPath $o -CompressionLevel Fastest -Force
"$o $([int]((Get-Item $o).Length/1MB)) MB, $((Get-ChildItem "$d\mvcap" -Filter *.json).Count) captures"
