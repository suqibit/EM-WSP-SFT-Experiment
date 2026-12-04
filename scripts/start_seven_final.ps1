# 等待本轮专用 GPU 环境就绪，用自拟样本核对两个模型入口后启用正式队列。
$ErrorActionPreference = 'Stop'
$root = 'D:\EM-WSP-V030-Data\formal-seven-v030'
$python = 'D:\EM-WSP-V030-Data\formal-eval-runtime\Scripts\python.exe'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$guard = [IO.File]::Open((Join-Path $root 'launcher.guard'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Write-Output '准备中：等待 CUDA PyTorch 就绪。'
    do {
        & $python -c "from importlib.metadata import version; import sys; sys.exit(0 if version('torch') == '2.14.1+cu130' else 1)"
        $ready = $LASTEXITCODE -eq 0
        if (-not $ready) { Start-Sleep -Seconds 30 }
    } until ($ready)
    foreach ($name in @('C', 'B1')) {
        & $python -u -m scripts.run_seven_final --probe $name
        if ($LASTEXITCODE -ne 0) { throw "GPU 推理预检失败：$name" }
    }
    & $python -u -m scripts.run_seven_final
    if ($LASTEXITCODE -ne 0) { throw '正式队列退出，请查看状态回执。' }
} finally {
    $guard.Dispose()
}
