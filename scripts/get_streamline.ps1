# Downloads NVIDIA Streamline SDK 2.14.1 (frame generation) from NVIDIA's GitHub release, checks it against
# the pinned SHA-256 and unpacks what the build needs (include\ and the production DLLs in bin\x64) into
# third_party\streamline. Then build with: scripts\build.ps1 -StreamlineSdk third_party\streamline
# Nothing of it is kept in git; the zip is about 270 MB and is deleted after unpacking.
#   -Zip <file>  use a streamline-sdk-v2.14.1.zip already on disk instead of downloading it (kept)
param([string]$Zip)
$ErrorActionPreference = 'Stop'
$root    = Split-Path -Parent $PSScriptRoot
$dir     = Join-Path $root 'third_party\streamline'
$version = '2.14.1'
$url     = "https://github.com/NVIDIA-RTX/Streamline/releases/download/v$version/streamline-sdk-v$version.zip"
$sha256  = '92C4D954631A1710DA86CA3FA8D5034F2B9503838C95FC4AE977AE149319781B'
$stamp   = Join-Path $dir 'VERSION.txt'

if ((Test-Path $stamp) -and (Get-Content $stamp -Raw).Trim() -eq $version -and (Test-Path (Join-Path $dir 'include\sl.h'))) {
    Write-Host "Streamline $version already in $dir" -ForegroundColor Green
    return
}

if ($Zip) {
    $file = (Resolve-Path $Zip).Path
} else {
    $file = Join-Path ([IO.Path]::GetTempPath()) "streamline-sdk-v$version.zip"
    Write-Host "Downloading $url"
    $ProgressPreference = 'SilentlyContinue'  # (the progress bar makes Invoke-WebRequest very slow)
    Invoke-WebRequest -Uri $url -OutFile $file -UseBasicParsing
}
$hash = (Get-FileHash $file -Algorithm SHA256).Hash
if ($hash -ne $sha256) {
    if (-not $Zip) { Remove-Item $file }
    throw "The download doesn't match Streamline $version's SHA-256 (got $hash). Not using it."
}

if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
New-Item -ItemType Directory -Force $dir | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$z = [IO.Compression.ZipFile]::OpenRead($file)
try {
    foreach ($e in $z.Entries) {
        $n = $e.FullName
        # headers, and the production runtime (bin\x64\*, not bin\x64\development\*)
        $take = ($n -like 'include/*' -and $e.Name) -or ($n -match '^bin/x64/[^/]+\.(dll|txt)$')
        if (-not $take) { continue }
        $dst = Join-Path $dir ($n -replace '/', '\')
        New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
        [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
    }
} finally { $z.Dispose() }
if (-not $Zip) { Remove-Item $file }
Set-Content $stamp $version -Encoding ascii
Write-Host "OK: Streamline $version in $dir" -ForegroundColor Green
