# Test-driving helpers for TF3 (dot-source: . $PSScriptRoot\ctl.ps1)
# Shot <name> [scale]      screenshot of the primary screen (DPI-aware), saved to _work\shots\<name>.png
# Click <x> <y> [button]   click at physical screen pixels
# Key <name> [holdMs]      press a key (Esc, Enter, Space, F1.., A..Z, 0..9); "Ctrl+Shift+T" style combos
# Wheel <clicks>           mouse wheel (+ = away from you = zoom in)
# GameUp                   is TransportFever3 running
Add-Type -AssemblyName System.Drawing
if (-not ('TfCtl' -as [type])) {
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class TfCtl {
  [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr v);
  [DllImport("user32.dll")] public static extern int GetSystemMetrics(int i);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern uint SendInput(uint n, INPUT[] i, int size);
  [StructLayout(LayoutKind.Sequential)] public struct MOUSEINPUT { public int dx, dy; public uint data, flags, time; public IntPtr extra; }
  [StructLayout(LayoutKind.Sequential)] public struct KEYBDINPUT { public ushort vk, scan; public uint flags, time; public IntPtr extra; }
  [StructLayout(LayoutKind.Explicit)] public struct U { [FieldOffset(0)] public MOUSEINPUT mi; [FieldOffset(0)] public KEYBDINPUT ki; }
  [StructLayout(LayoutKind.Sequential)] public struct INPUT { public uint type; public U u; }
  public static void Mouse(uint flags, uint data) { var i = new INPUT[1]; i[0].type = 0; i[0].u.mi.flags = flags; i[0].u.mi.data = data; SendInput(1, i, Marshal.SizeOf(typeof(INPUT))); }
  public static void KeyEv(ushort vk, bool up) { var i = new INPUT[1]; i[0].type = 1; i[0].u.ki.vk = vk; i[0].u.ki.scan = (ushort)MapVirtualKey(vk, 0); i[0].u.ki.flags = (up ? 2u : 0u) | 8u; SendInput(1, i, Marshal.SizeOf(typeof(INPUT))); }
  [DllImport("user32.dll")] public static extern uint MapVirtualKey(uint c, uint t);
}
'@
}
[TfCtl]::SetProcessDpiAwarenessContext([IntPtr](-4)) | Out-Null   # per-monitor v2: physical pixels
$global:TfShots = "$PSScriptRoot\..\..\_work\shots"
function Shot([string]$name, [double]$scale = 0.5) {
  $w = [TfCtl]::GetSystemMetrics(0); $h = [TfCtl]::GetSystemMetrics(1)
  $bmp = New-Object System.Drawing.Bitmap $w, $h
  $g = [System.Drawing.Graphics]::FromImage($bmp); $g.CopyFromScreen(0, 0, 0, 0, (New-Object System.Drawing.Size $w, $h)); $g.Dispose()
  $s = New-Object System.Drawing.Bitmap $bmp, ([int]($w * $scale)), ([int]($h * $scale))
  $p = Join-Path $global:TfShots "$name.png"; $s.Save($p, [System.Drawing.Imaging.ImageFormat]::Png); $s.Dispose(); $bmp.Dispose()
  "$p (${w}x${h} screen, scale $scale)"
}
function Click([int]$x, [int]$y, [string]$button = 'left') {
  [TfCtl]::SetCursorPos($x, $y) | Out-Null; Start-Sleep -Milliseconds 80
  if ($button -eq 'right') { [TfCtl]::Mouse(0x8, 0); Start-Sleep -Milliseconds 60; [TfCtl]::Mouse(0x10, 0) }
  else { [TfCtl]::Mouse(0x2, 0); Start-Sleep -Milliseconds 60; [TfCtl]::Mouse(0x4, 0) }
}
function Wheel([int]$clicks) { $d = if ($clicks -ge 0) { 120 } else { [uint32]4294967176 }; for ($i = 0; $i -lt [Math]::Abs($clicks); $i++) { [TfCtl]::Mouse(0x800, $d); Start-Sleep -Milliseconds 40 } }
function VkOf([string]$k) {
  switch ($k.ToLower()) { 'esc' {0x1B} 'enter' {0x0D} 'space' {0x20} 'ctrl' {0x11} 'shift' {0x10} 'alt' {0x12} 'tab' {0x09}
    'left' {0x25} 'up' {0x26} 'right' {0x27} 'down' {0x28}
    default { if ($k -match '^f(\d+)$') { 0x6F + [int]$matches[1] } else { [int][char]$k.ToUpper()[0] } } }
}
function Key([string]$combo, [int]$holdMs = 60) {
  $keys = $combo -split '\+' | ForEach-Object { VkOf $_ }
  foreach ($k in $keys) { [TfCtl]::KeyEv([uint16]$k, $false); Start-Sleep -Milliseconds 30 }
  Start-Sleep -Milliseconds $holdMs
  [array]::Reverse($keys); foreach ($k in $keys) { [TfCtl]::KeyEv([uint16]$k, $true); Start-Sleep -Milliseconds 30 }
}
function GameUp { [bool](Get-Process TransportFever3 -ErrorAction SilentlyContinue) }

if (-not ('TfWin' -as [type])) {
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class TfWin {
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint a, uint b, bool f);
  [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
}
'@
}
function Focus {
  $p = Get-Process TransportFever3 -ErrorAction SilentlyContinue; if (-not $p) { return 'game not running' }
  $h = $p.MainWindowHandle
  for ($i = 0; $i -lt 5; $i++) {
    [TfCtl]::KeyEv(0x12, $false); [TfCtl]::KeyEv(0x12, $true)   # Alt tap: lets us take the foreground
    $fg = [TfWin]::GetForegroundWindow(); $fpid = 0; $ft = [TfWin]::GetWindowThreadProcessId($fg, [ref]$fpid)
    $me = [TfWin]::GetCurrentThreadId(); [TfWin]::AttachThreadInput($me, $ft, $true) | Out-Null
    [TfWin]::ShowWindow($h, 9) | Out-Null; [TfWin]::BringWindowToTop($h) | Out-Null; [TfWin]::SetForegroundWindow($h) | Out-Null
    [TfWin]::AttachThreadInput($me, $ft, $false) | Out-Null
    Start-Sleep -Milliseconds 300
    if ([TfWin]::GetForegroundWindow() -eq $h) { return 'game focused' }
  }
  'could not focus the game'
}
