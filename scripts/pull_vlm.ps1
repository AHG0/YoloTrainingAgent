<#
.SYNOPSIS
  一键拉取本地多模态 VLM 模型到 Ollama，供 GDSAgent visual_inspect 节点使用。

.PARAMETER Model
  要拉取的模型 key，对应 configs/agent.yaml 里 vlms.candidates 的 model_name。
  默认 "moondream"（~1.7GB），可选 "llava-phi3"（~2.9GB）或 "llava:7b"（~4.7GB）。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts/pull_vlm.ps1
  powershell -ExecutionPolicy Bypass -File scripts/pull_vlm.ps1 -Model llava-phi3
#>
param(
    [string]$Model = "moondream",
    [string]$OllamaBaseUrl = $env:OLLAMA_BASE_URL
)

if (-not $OllamaBaseUrl -or $OllamaBaseUrl.Trim() -eq "") {
    $OllamaBaseUrl = "http://127.0.0.1:11434"
}

Write-Host ""
Write-Host ">> Checking Ollama at $OllamaBaseUrl ..." -ForegroundColor Cyan
try {
    $version = Invoke-RestMethod -Uri "$OllamaBaseUrl/api/version" -TimeoutSec 5
    Write-Host "   Ollama version: $($version.version)" -ForegroundColor Green
} catch {
    Write-Host "   ERROR: Ollama is not running at $OllamaBaseUrl." -ForegroundColor Red
    Write-Host "   Install from https://ollama.com/download then run: ollama serve" -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host ">> Pulling VLM model: $Model" -ForegroundColor Cyan
Write-Host "   This will download a few GB. Progress is streamed by Ollama:" -ForegroundColor DarkGray
& ollama pull $Model
if ($LASTEXITCODE -ne 0) {
    Write-Host "   ERROR: 'ollama pull $Model' exited with code $LASTEXITCODE." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host ">> Verifying via /api/chat ..." -ForegroundColor Cyan
$payload = @{
    model = $Model
    stream = $false
    messages = @(
        @{ role = "user"; content = "Reply with the single word OK." }
    )
} | ConvertTo-Json -Depth 5

try {
    $response = Invoke-RestMethod -Uri "$OllamaBaseUrl/api/chat" -Method Post -ContentType "application/json" -Body $payload -TimeoutSec 60
    $reply = ($response.message.content -as [string])
    if ([string]::IsNullOrWhiteSpace($reply)) {
        Write-Host "   WARNING: Empty reply (model loaded but answer is blank)." -ForegroundColor Yellow
    } else {
        Write-Host "   Sample reply: $($reply.Trim())" -ForegroundColor Green
    }
} catch {
    Write-Host "   WARNING: probe call failed: $($_.Exception.Message)" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done. Make sure configs/agent.yaml's vlms.active_visual_inspector points to this model" -ForegroundColor Cyan
Write-Host "  (or set env VLM_MODEL_KEY=ollama_<model_alias> before starting uvicorn)." -ForegroundColor Cyan
Write-Host ""
