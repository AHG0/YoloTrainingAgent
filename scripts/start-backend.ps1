param(
    [string]$HostAddress = "",
    [ValidateRange(0, 65535)][int]$Port = 0,
    [switch]$Restart,
    [switch]$Stop,
    [switch]$NoReload,
    [switch]$SkipDependencies,
    [switch]$SkipMigrations,
    [switch]$CheckOnly,
    [switch]$Background,
    [ValidateRange(5, 300)][int]$StartupTimeoutSeconds = 45
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$ManagerRoot = Join-Path $ProjectRoot "data\agent_shared\service_manager"
$BackendPidFile = Join-Path $ManagerRoot "backend.pid"
$BackendStdoutLog = Join-Path $ManagerRoot "backend.stdout.log"
$BackendStderrLog = Join-Path $ManagerRoot "backend.stderr.log"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python virtual environment not found. Create .venv and install backend/requirements.txt first."
}

function Get-ConfiguredValue([string]$Name, [string]$Default = "") {
    $ProcessValue = [Environment]::GetEnvironmentVariable($Name)
    if (-not [string]::IsNullOrWhiteSpace($ProcessValue)) { return $ProcessValue.Trim() }

    $EnvFile = Join-Path $ProjectRoot ".env"
    if (Test-Path -LiteralPath $EnvFile) {
        $Match = Get-Content -LiteralPath $EnvFile -Encoding utf8 |
            Where-Object { $_ -match "^\s*$([regex]::Escape($Name))\s*=" } |
            Select-Object -Last 1
        if ($Match) {
            $Value = (($Match -split "=", 2)[1]).Trim()
            if ($Value.Length -ge 2 -and (
                ($Value.StartsWith('"') -and $Value.EndsWith('"')) -or
                ($Value.StartsWith("'") -and $Value.EndsWith("'"))
            )) {
                $Value = $Value.Substring(1, $Value.Length - 2)
            }
            return $Value
        }
    }
    return $Default
}

function Get-ListeningProcessId([int]$TargetPort) {
    if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
        $Connection = Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($Connection) { return [int]$Connection.OwningProcess }
    }

    $Match = netstat -ano -p tcp |
        Select-String -Pattern "^\s*TCP\s+\S+:$TargetPort\s+\S+\s+LISTENING\s+(\d+)\s*$" |
        Select-Object -First 1
    if (-not $Match) { return $null }
    return [int]$Match.Matches[0].Groups[1].Value
}

function Get-ExcludedTcpRange([int]$TargetPort) {
    foreach ($Family in @("ipv4", "ipv6")) {
        $Output = & netsh interface $Family show excludedportrange protocol=tcp 2>$null
        foreach ($Line in $Output) {
            if ($Line -match "^\s*(\d+)\s+(\d+)\s*\*?\s*$") {
                $StartPort = [int]$Matches[1]
                $EndPort = [int]$Matches[2]
                if ($TargetPort -ge $StartPort -and $TargetPort -le $EndPort) {
                    return "$Family $StartPort-$EndPort"
                }
            }
        }
    }
    return $null
}

function Get-ProcessRecord([int]$ProcessId) {
    return Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
}

function Get-BackendRootProcessId([int]$ListeningProcessId) {
    $CurrentId = $ListeningProcessId
    $Visited = @{}
    for ($Depth = 0; $Depth -lt 12 -and $CurrentId -gt 0; $Depth++) {
        if ($Visited.ContainsKey($CurrentId)) { break }
        $Visited[$CurrentId] = $true
        $Record = Get-ProcessRecord $CurrentId
        if (-not $Record) { break }
        $CommandLine = [string]$Record.CommandLine
        $UsesProjectPython = (
            [string]$Record.ExecutablePath -eq $Python -or
            $CommandLine -match [regex]::Escape($Python)
        )
        if ($UsesProjectPython -and $CommandLine -match "uvicorn" -and $CommandLine -match "backend\.app\.main:app") {
            return [int]$Record.ProcessId
        }
        $CurrentId = [int]$Record.ParentProcessId
    }
    return $null
}

function Get-DescendantProcessIds([int]$RootProcessId) {
    $Records = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $Pending = New-Object System.Collections.Generic.Queue[int]
    $Pending.Enqueue($RootProcessId)
    $Descendants = New-Object System.Collections.Generic.List[int]
    while ($Pending.Count -gt 0) {
        $ParentId = $Pending.Dequeue()
        foreach ($Record in $Records | Where-Object { [int]$_.ParentProcessId -eq $ParentId }) {
            $ChildId = [int]$Record.ProcessId
            if (-not $Descendants.Contains($ChildId)) {
                $Descendants.Add($ChildId)
                $Pending.Enqueue($ChildId)
            }
        }
    }
    return @($Descendants)
}

function Stop-BackendProcessTree([int]$RootProcessId) {
    $Root = Get-ProcessRecord $RootProcessId
    $UsesProjectPython = $Root -and (
        [string]$Root.ExecutablePath -eq $Python -or
        [string]$Root.CommandLine -match [regex]::Escape($Python)
    )
    if (-not $UsesProjectPython -or [string]$Root.CommandLine -notmatch "uvicorn" -or [string]$Root.CommandLine -notmatch "backend\.app\.main:app") {
        throw "Refusing to stop PID $RootProcessId because it is not the GDSAgent uvicorn root process."
    }
    $Descendants = @(Get-DescendantProcessIds $RootProcessId)
    [array]::Reverse($Descendants)
    foreach ($ProcessId in $Descendants) {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
    }
    Stop-Process -Id $RootProcessId -Force -ErrorAction SilentlyContinue
}

function Test-DockerReady([string]$Docker) {
    & $Docker info --format "{{.ServerVersion}}" *> $null
    return $LASTEXITCODE -eq 0
}

function Wait-ComposeService([string]$Docker, [string]$Service, [int]$TimeoutSeconds = 60) {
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
    $BrokerUrl = Get-ConfiguredValue "CELERY_BROKER_URL" $RedisUrl
    $ManageMySql = $StorageBackend -eq "mysql" -and $DatabaseUrl -match "@(127\.0\.0\.1|localhost):3307(?:/|$)"
    $ManageRedis = (
        $RedisUrl -match "redis://(127\.0\.0\.1|localhost):6379(?:/|$)" -or
        $BrokerUrl -match "redis://(127\.0\.0\.1|localhost):6379(?:/|$)"
    )
    if (-not $ManageMySql -and -not $ManageRedis) { return }

    $DockerCommand = Get-Command docker -ErrorAction SilentlyContinue
    if (-not $DockerCommand) {
        throw "Local MySQL/Redis are configured, but Docker was not found. Install Docker Desktop or use -SkipDependencies with externally managed services."
    }
    $Docker = $DockerCommand.Source
    if (-not (Test-DockerReady $Docker)) {
        $DockerDesktop = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
        if (-not (Test-Path -LiteralPath $DockerDesktop)) {
            throw "Docker is installed but its engine is stopped. Start Docker Desktop, then retry."
        }
        Write-Host "Docker engine is stopped; starting Docker Desktop..." -ForegroundColor Yellow
        Start-Process -FilePath $DockerDesktop -WindowStyle Hidden
        $Deadline = (Get-Date).AddSeconds(90)
        do {
            Start-Sleep -Seconds 1
            if (Test-DockerReady $Docker) { break }
        } while ((Get-Date) -lt $Deadline)
        if (-not (Test-DockerReady $Docker)) {
            throw "Docker Desktop did not become ready within 90 seconds. Open Docker Desktop and inspect its engine status."
        }
    }

    $Services = @()
    if ($ManageMySql) { $Services += "mysql" }
    if ($ManageRedis) { $Services += "redis" }
    $Services = @($Services | Select-Object -Unique)
    Write-Host "Ensuring local dependencies: $($Services -join ', ')..." -ForegroundColor Cyan
    & $Docker compose up -d @Services
    if ($LASTEXITCODE -ne 0) { throw "Failed to start Docker dependencies: $($Services -join ', ')." }
    foreach ($Service in $Services) { Wait-ComposeService $Docker $Service }
}

function Invoke-DatabaseMigrations {
    $StorageBackend = (Get-ConfiguredValue "STORAGE_BACKEND" "json").ToLowerInvariant()
    if ($StorageBackend -eq "json" -or $SkipMigrations) { return }
    if ($StorageBackend -notin @("mysql", "sqlalchemy")) {
        throw "Unsupported STORAGE_BACKEND '$StorageBackend'."
    }
    if ((Get-ConfiguredValue "DATABASE_AUTO_CREATE_SCHEMA" "false").ToLowerInvariant() -eq "true") {
        Write-Host "DATABASE_AUTO_CREATE_SCHEMA=true is disabled for this launch; Alembic owns the database schema." -ForegroundColor Yellow
    }
    # Environment variables override .env in pydantic-settings and are
    # inherited by migration, preflight and uvicorn child processes.
    $env:DATABASE_AUTO_CREATE_SCHEMA = "false"
    Write-Host "Applying database migrations..." -ForegroundColor Cyan
    & $Python -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw "Database migration failed; backend was not started." }
}

function Invoke-ApplicationPreflight {
    Write-Host "Validating backend configuration and application imports..." -ForegroundColor Cyan
    $PreflightArguments = @("-m", "backend.app.startup_check")
    if ($CheckOnly) { $PreflightArguments += "--full" }
    & $Python @PreflightArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Backend startup preflight failed. Review the report above; no server process was started."
    }
}

function Get-BackendHealth([string]$ProbeHost, [int]$ProbePort) {
    try {
        return Invoke-RestMethod -Uri "http://$ProbeHost`:$ProbePort/api/health" -TimeoutSec 3
    } catch {
        return $null
    }
}

function Wait-BackendReady([System.Diagnostics.Process]$Process, [string]$ProbeHost, [int]$ProbePort) {
    $Deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    do {
        $Process.Refresh()
        if ($Process.HasExited) {
            $ErrorTail = if (Test-Path -LiteralPath $BackendStderrLog) {
                (Get-Content -LiteralPath $BackendStderrLog -Encoding utf8 -Tail 20) -join [Environment]::NewLine
            } else { "No stderr log was created." }
            throw "Backend process exited during startup (code $($Process.ExitCode)).`n$ErrorTail"
        }
        try {
            $Ready = Invoke-RestMethod -Uri "http://$ProbeHost`:$ProbePort/api/ready" -TimeoutSec 3
            if ($Ready.status -eq "ready") { return }
        } catch {
            # The process can be listening before storage readiness completes.
        }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $Deadline)
    throw "Backend did not become ready within $StartupTimeoutSeconds seconds. Check $BackendStdoutLog and $BackendStderrLog."
}

if ([string]::IsNullOrWhiteSpace($HostAddress)) {
    $HostAddress = Get-ConfiguredValue "API_HOST" "127.0.0.1"
}
$ConfiguredPort = [int](Get-ConfiguredValue "API_PORT" "7000")
if ($ConfiguredPort -lt 1 -or $ConfiguredPort -gt 65535) {
    throw "API_PORT must be between 1 and 65535."
}
if ($Port -eq 0) { $Port = $ConfiguredPort }
if ($Port -ne $ConfiguredPort) {
    throw "The requested port $Port does not match API_PORT=$ConfiguredPort. Change API_PORT in .env so the backend and frontend proxy keep one canonical API endpoint."
}
$ProbeHost = if ($HostAddress -in @("0.0.0.0", "::", "[::]")) { "127.0.0.1" } else { $HostAddress }
$ExpectedAppName = Get-ConfiguredValue "APP_NAME" "GDSAgent"

if ($Stop -and ($Restart -or $CheckOnly -or $Background)) {
    throw "-Stop cannot be combined with -Restart, -CheckOnly or -Background."
}
if ($CheckOnly -and ($Restart -or $Background)) {
    throw "-CheckOnly cannot be combined with -Restart or -Background."
}

if (-not $Stop -and -not $CheckOnly -and -not (Get-ListeningProcessId $Port)) {
    $ExcludedRange = Get-ExcludedTcpRange $Port
    if ($ExcludedRange) {
        throw "Windows has reserved backend port $Port in TCP exclusion range $ExcludedRange. Choose one free API_PORT in .env (7000 is recommended on Windows), then restart both backend and Vite. The launcher will not silently switch ports because that would desynchronize the frontend proxy."
    }
}

$StartupMutex = New-Object System.Threading.Mutex($false, "Local\GDSAgent.Backend.Startup.$Port")
$StartupMutexAcquired = $false
try {
    try {
        $StartupMutexAcquired = $StartupMutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $StartupMutexAcquired = $true
    }
    if (-not $StartupMutexAcquired) {
        throw "Another backend start, stop or migration command is already running for port $Port."
    }

    $ListeningPid = Get-ListeningProcessId $Port
if ($Stop) {
    if (-not $ListeningPid) {
        Remove-Item -LiteralPath $BackendPidFile -Force -ErrorAction SilentlyContinue
        Write-Host "$ExpectedAppName backend is already stopped on port $Port." -ForegroundColor Green
        exit 0
    }
    $RootPid = Get-BackendRootProcessId $ListeningPid
    if (-not $RootPid) {
        throw "Refusing to stop PID $ListeningPid because it is not owned by this project's uvicorn process."
    }
    Write-Host "Stopping $ExpectedAppName backend process tree rooted at PID $RootPid..." -ForegroundColor Yellow
    Stop-BackendProcessTree $RootPid
    for ($Attempt = 0; $Attempt -lt 40 -and (Get-ListeningProcessId $Port); $Attempt++) {
        Start-Sleep -Milliseconds 250
    }
    if (Get-ListeningProcessId $Port) { throw "Port $Port was not released after stopping backend process tree $RootPid." }
    Remove-Item -LiteralPath $BackendPidFile -Force -ErrorAction SilentlyContinue
    Write-Host "$ExpectedAppName backend has stopped." -ForegroundColor Green
    exit 0
}

if ($ListeningPid -and -not $Restart -and -not $CheckOnly) {
    $Health = Get-BackendHealth $ProbeHost $Port
    if ($Health -and $Health.status -eq "ok" -and $Health.app -eq $ExpectedAppName) {
        Write-Host "$ExpectedAppName backend is already running at http://$ProbeHost`:$Port (PID $ListeningPid)." -ForegroundColor Green
        Write-Host "Use .\scripts\start-backend.ps1 -Restart to reload backend code."
        exit 0
    }
    throw "Port $Port is occupied by PID $ListeningPid, but it is not the configured $ExpectedAppName backend. Stop that process or set one free API_PORT in .env, then restart both backend and Vite."
}

if (-not $CheckOnly) {
    if (-not $SkipDependencies) { Ensure-LocalDependencies }
    Invoke-DatabaseMigrations
}
Invoke-ApplicationPreflight

if ($CheckOnly) {
    Write-Host "Backend startup check completed successfully; no server process was started." -ForegroundColor Green
    exit 0
}

if ($ListeningPid) {
    $RootPid = Get-BackendRootProcessId $ListeningPid
    if (-not $RootPid) {
        throw "Refusing to restart PID $ListeningPid because it is not owned by this project's uvicorn process."
    }
    Write-Host "Stopping existing backend process tree rooted at PID $RootPid..." -ForegroundColor Yellow
    Stop-BackendProcessTree $RootPid
    for ($Attempt = 0; $Attempt -lt 40 -and (Get-ListeningProcessId $Port); $Attempt++) {
        Start-Sleep -Milliseconds 250
    }
    if (Get-ListeningProcessId $Port) {
        throw "Port $Port was not released after stopping backend process tree $RootPid."
    }
    Remove-Item -LiteralPath $BackendPidFile -Force -ErrorAction SilentlyContinue
}

$Arguments = @("-m", "uvicorn", "backend.app.main:app", "--host", $HostAddress, "--port", "$Port")
if (-not $NoReload) { $Arguments += "--reload" }

if ($Background) {
    New-Item -ItemType Directory -Path $ManagerRoot -Force | Out-Null
    Write-Host "Starting $ExpectedAppName backend in the background at http://$ProbeHost`:$Port..." -ForegroundColor Cyan
    $Process = Start-Process `
        -FilePath $Python `
        -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $BackendStdoutLog `
        -RedirectStandardError $BackendStderrLog `
        -PassThru
    Set-Content -LiteralPath $BackendPidFile -Value $Process.Id -Encoding ascii
    try {
        Wait-BackendReady $Process $ProbeHost $Port
    } catch {
        if (-not $Process.HasExited) { Stop-BackendProcessTree ([int]$Process.Id) }
        Remove-Item -LiteralPath $BackendPidFile -Force -ErrorAction SilentlyContinue
        throw
    }
    Write-Host "$ExpectedAppName backend is ready (PID $($Process.Id))." -ForegroundColor Green
    Write-Host "Logs: $BackendStdoutLog and $BackendStderrLog"
    exit 0
}

Write-Host "Starting $ExpectedAppName backend at http://$ProbeHost`:$Port using $Python" -ForegroundColor Cyan
$StartupMutex.ReleaseMutex()
$StartupMutexAcquired = $false
& $Python @Arguments
exit $LASTEXITCODE
} finally {
    if ($StartupMutexAcquired) {
        $StartupMutex.ReleaseMutex()
    }
    $StartupMutex.Dispose()
}
