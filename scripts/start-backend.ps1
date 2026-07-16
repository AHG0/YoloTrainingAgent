param(
    [string]$HostAddress = "127.0.0.1",
    [ValidateRange(0, 65535)][int]$Port = 0,
    [switch]$Restart,
    [switch]$NoReload,
    [switch]$SkipDependencies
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

function Get-ConfiguredValue([string]$Name, [string]$Default = "") {
    $ProcessValue = [Environment]::GetEnvironmentVariable($Name)
    if (-not [string]::IsNullOrWhiteSpace($ProcessValue)) { return $ProcessValue }
    $EnvFile = Join-Path $ProjectRoot ".env"
    if (Test-Path -LiteralPath $EnvFile) {
        $Match = Get-Content -LiteralPath $EnvFile -Encoding utf8 |
            Where-Object { $_ -match "^\s*$([regex]::Escape($Name))\s*=" } |
            Select-Object -Last 1
        if ($Match) { return (($Match -split "=", 2)[1]).Trim() }
    }
    return $Default
}

function Test-DockerReady([string]$Docker) {
    & $Docker info --format "{{.ServerVersion}}" *> $null
    return $LASTEXITCODE -eq 0
}

function Wait-ComposeService([string]$Docker, [string]$Service, [int]$TimeoutSeconds = 45) {
    $Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        $ContainerId = (& $Docker compose ps -q $Service 2>$null | Select-Object -First 1)
        if ($ContainerId) {
            $State = (& $Docker inspect --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" $ContainerId 2>$null)
            if ($State -in @("healthy", "running")) { return }
            if ($State -in @("exited", "dead", "unhealthy")) {
                throw "$Service container entered state '$State'. Run 'docker compose logs $Service' for details."
            }
        }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $Deadline)
    throw "$Service did not become healthy within $TimeoutSeconds seconds. Run 'docker compose logs $Service' for details."
}

function Ensure-LocalDependencies {
    $StorageBackend = (Get-ConfiguredValue "STORAGE_BACKEND" "json").ToLowerInvariant()
    $DatabaseUrl = Get-ConfiguredValue "DATABASE_URL"
    $RedisUrl = Get-ConfiguredValue "REDIS_URL" "redis://127.0.0.1:6379/0"
    $ManageMySql = $StorageBackend -eq "mysql" -and $DatabaseUrl -match "@(127\.0\.0\.1|localhost):3307(?:/|$)"
    $ManageRedis = $RedisUrl -match "redis://(127\.0\.0\.1|localhost):6379(?:/|$)"
    if (-not $ManageMySql -and -not $ManageRedis) { return }

    $Docker = (Get-Command docker -ErrorAction SilentlyContinue).Source
    if (-not $Docker) {
        throw "Local MySQL/Redis are configured, but Docker was not found. Install Docker Desktop or use -SkipDependencies with externally managed services."
    }
    if (-not (Test-DockerReady $Docker)) {
        $DockerDesktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
        if (-not (Test-Path -LiteralPath $DockerDesktop)) {
            throw "Docker Desktop is installed but its engine is stopped. Start Docker Desktop, then retry."
        }
        Write-Host "Docker engine is stopped; starting Docker Desktop..." -ForegroundColor Yellow
        Start-Process -FilePath $DockerDesktop -WindowStyle Hidden
        $Deadline = (Get-Date).AddSeconds(60)
        do {
            Start-Sleep -Seconds 1
            if (Test-DockerReady $Docker) { break }
        } while ((Get-Date) -lt $Deadline)
        if (-not (Test-DockerReady $Docker)) {
            throw "Docker Desktop did not become ready within 60 seconds. Open Docker Desktop and inspect its engine status."
        }
    }

    $Services = @()
    if ($ManageMySql) { $Services += "mysql" }
    if ($ManageRedis) { $Services += "redis" }
    Write-Host "Ensuring local dependencies: $($Services -join ', ')..." -ForegroundColor Cyan
    & $Docker compose up -d @Services
    if ($LASTEXITCODE -ne 0) { throw "Failed to start Docker dependencies: $($Services -join ', ')." }
    foreach ($Service in $Services) { Wait-ComposeService $Docker $Service }

    if ($ManageMySql -and (Get-ConfiguredValue "APP_ENV" "development") -ne "production") {
        Write-Host "Applying database migrations..." -ForegroundColor Cyan
        & $Python -m alembic upgrade head
        if ($LASTEXITCODE -ne 0) { throw "Database migration failed; backend was not started." }
    }
}

if ($Port -eq 0) { $Port = [int](Get-ConfiguredValue "API_PORT" "7000") }
if ($Port -lt 1) { throw "API_PORT must be between 1 and 65535." }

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

if (-not $SkipDependencies) { Ensure-LocalDependencies }

$Arguments = @("-m", "uvicorn", "backend.app.main:app", "--host", $HostAddress, "--port", "$Port")
if (-not $NoReload) { $Arguments += "--reload" }

Write-Host "Starting GDSAgent backend at http://$HostAddress`:$Port using $Python" -ForegroundColor Cyan
& $Python @Arguments
