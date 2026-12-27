param(
    [int]$Port = 8742,
    [string]$ModelsDir = "",
    [string]$Preload = "",
    [switch]$InstallOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $Root ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$DepsMarker = Join-Path $VenvDir ".deps_ok"

function Find-SystemPython {
    $candidates = @("py", "python", "python3")
    $checkCode = "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); sys.exit(0 if sys.version_info >= (3, 10) else 1)"
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($cmd in $candidates) {
            $found = Get-Command $cmd -ErrorAction SilentlyContinue
            if (-not $found) { continue }
            try {
                if ($cmd -eq "py") {
                    $ver = & py -3 -c $checkCode 2>$null
                    if ($LASTEXITCODE -eq 0 -and $ver) { return @{ Cmd = "py"; Args = @("-3") } }
                } else {
                    $ver = & $found.Source -c $checkCode 2>$null
                    if ($LASTEXITCODE -eq 0 -and $ver) { return @{ Cmd = $found.Source; Args = @() } }
                }
            } catch {}
        }
    } finally {
        $ErrorActionPreference = $prevPref
    }
    throw "Python 3.10 or newer not found on PATH. Install 64-bit Python from https://www.python.org/downloads/ and re-run."
}

if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Host "[WEIGHT.LAB] Creating virtual environment in .venv ..." -ForegroundColor Gray
    $sysPy = Find-SystemPython
    $venvArgs = @($sysPy.Args) + @("-m", "venv", $VenvDir)
    & $sysPy.Cmd @venvArgs
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

if (-not (Test-Path -LiteralPath $DepsMarker)) {
    Write-Host "[WEIGHT.LAB] Installing dependencies (this may take a few minutes on first run)..." -ForegroundColor Gray
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed. Fix the error above and re-run launch.bat." }
    Set-Content -LiteralPath $DepsMarker -Value "ok" -Encoding ASCII
}

if ($InstallOnly) {
    Write-Host "[WEIGHT.LAB] Setup complete. Run launch.bat to start." -ForegroundColor Green
    exit 0
}

$Url = "http://127.0.0.1:$Port"
$Healthy = $false
try {
    $h = Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 2
    if ($h.ok) { $Healthy = $true }
} catch {}

if (-not $Healthy) {
    $pyArgs = @("-u", (Join-Path $Root "weightd.py"), "--port", "$Port")
    if ($ModelsDir) { $pyArgs += @("--models-dir", $ModelsDir) }
    if ($Preload) { $pyArgs += @("--preload", $Preload) }

    Write-Host "[WEIGHT.LAB] Starting local worker on $Url ..." -ForegroundColor Gray
    Start-Process -FilePath $VenvPy -ArgumentList $pyArgs -WorkingDirectory $Root -WindowStyle Minimized | Out-Null

    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $h = Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 2
            if ($h.ok) { $ready = $true; break }
        } catch {}
    }
    if (-not $ready) {
        throw "Worker did not become healthy at $Url within 30 seconds."
    }
}

Write-Host "[WEIGHT.LAB] Opening $Url" -ForegroundColor White
Start-Process $Url
