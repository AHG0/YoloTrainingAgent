param(
    [string]$HostAddress = "127.0.0.1",
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [switch]$Restart,
    [switch]$NoReload
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python virtual environment not found. Create .venv and install backend/requirements.txt first."
}

function Get-ListeningProcessId([int]$TargetPort) {
    $match = netstat -ano -p tcp | Select-String -Pattern "^\s*TCP\s+\S+:$TargetPort\s+\S+\s+LISTENING\s+(\d+)\s*$" | Select-Object -First 1
    if (-not $match) { return $null }
    return [int]$match.Matches[0].Groups[1].Value
}

$ListeningPid = Get-ListeningProcessId $Port
if ($ListeningPid) {
    $Healthy = $false
    try {
        $Health = Invoke-RestMethod -Uri "http://$HostAddress`:$Port/api/health" -TimeoutSec 3
        $Healthy = $Health.status -eq "ok"
    } catch {
        $Healthy = $false
    }

    if (-not $Restart) {
        if ($Healthy) {
            Write-Host "GDSAgent backend is already running at http://$HostAddress`:$Port (PID $ListeningPid)." -ForegroundColor Green
            Write-Host "Use .\scripts\start-backend.ps1 -Restart to reload backend code."
            exit 0
        }
        throw "Port $Port is occupied by PID $ListeningPid, but it is not a healthy GDSAgent backend. Stop that process or choose -Port <port>."
    }

    $Process = Get-CimInstance Win32_Process -Filter "ProcessId=$ListeningPid"
    if (-not $Process -or $Process.CommandLine -notmatch "uvicorn|backend\.app\.main") {
        throw "Refusing to stop PID $ListeningPid because it does not look like the GDSAgent uvicorn process."
    }
    Write-Host "Stopping existing backend process PID $ListeningPid..." -ForegroundColor Yellow
    Stop-Process -Id $ListeningPid -Force
    for ($attempt = 0; $attempt -lt 20 -and (Get-ListeningProcessId $Port); $attempt++) {
        Start-Sleep -Milliseconds 250
    }
    if (Get-ListeningProcessId $Port) {
        throw "Port $Port was not released after stopping PID $ListeningPid."
    }
}

$Arguments = @("-m", "uvicorn", "backend.app.main:app", "--host", $HostAddress, "--port", "$Port")
if (-not $NoReload) { $Arguments += "--reload" }

Write-Host "Starting GDSAgent backend at http://$HostAddress`:$Port using $Python" -ForegroundColor Cyan
& $Python @Arguments
