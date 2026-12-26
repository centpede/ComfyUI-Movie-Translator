#requires -Version 5.1
<#  Installs Confucius4-TTS in its own Python 3.10 environment. ComfyUI is not changed.
    Download: about 11 GB (models 7.4 GB, PyTorch about 3 GB). Safe to run again.
    Default target: <ComfyUI>\tools\Confucius4-TTS. Another -Target must also be set as confucius_dir in config.json.  #>
param(
    [string]$Target = (Join-Path $PSScriptRoot '..\..\..\tools\Confucius4-TTS'),
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu126',
    [switch]$SkipModels
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Target = [IO.Path]::GetFullPath($Target)
$onWindows = [Environment]::OSVersion.Platform -eq 'Win32NT'
$commit = '0267ef80fa29366dfa5a18edd93f0771e145f8ed'

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE) { throw "Error $LASTEXITCODE in: $Exe $($Arguments -join ' ')" }
}
function Save-Checked([string]$Url, [string]$File, [string]$Hash) {
    Invoke-WebRequest -Uri $Url -OutFile $File -UseBasicParsing
    $found = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash
    if ($Hash -and $found -ne $Hash) { throw "Wrong checksum: $Url ($found)" }
}

$temp = Join-Path ([IO.Path]::GetTempPath()) ('confucius4-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    if (-not (Test-Path -LiteralPath (Join-Path $Target 'confuciustts'))) {
        Write-Host '1/4 Program code'
        Save-Checked "https://github.com/netease-youdao/Confucius4-TTS/archive/$commit.zip" "$temp/code.zip" $null
        Expand-Archive -LiteralPath "$temp/code.zip" -DestinationPath $temp
        New-Item -ItemType Directory -Path $Target -Force | Out-Null
        Copy-Item -Path "$temp/Confucius4-TTS-$commit/*" -Destination $Target -Recurse -Force
    }
    Write-Host '2/4 Python 3.10 and packages'
    if ($onWindows) { $asset = 'uv-x86_64-pc-windows-msvc.zip'; $hash = 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984' }
    else { $asset = 'uv-x86_64-unknown-linux-gnu.tar.gz'; $hash = 'aab924fd522efd06f1c5f3b93a243864fc453132c94b2dc49f1371b528a4b967' }
    Save-Checked "https://github.com/astral-sh/uv/releases/download/0.11.32/$asset" "$temp/$asset" $hash
    if ($onWindows) { Expand-Archive -LiteralPath "$temp/$asset" -DestinationPath "$temp/uv"; $uv = "$temp/uv/uv.exe" }
    else { Invoke-Checked 'tar' @('-xzf', "$temp/$asset", '-C', $temp); $uv = "$temp/uv-x86_64-unknown-linux-gnu/uv" }
    $venv = Join-Path $Target '.venv'
    $python = Join-Path $venv $(if ($onWindows) { 'Scripts/python.exe' } else { 'bin/python' })
    if (-not (Test-Path -LiteralPath $python)) { Invoke-Checked $uv @('venv', '--python', '3.10', $venv) }
    Invoke-Checked $uv @('pip', 'install', '--python', $python, 'torch==2.7.0', 'torchaudio==2.7.0', '--index-url', $TorchIndex)
    Invoke-Checked $uv @('pip', 'install', '--python', $python, '-r', (Join-Path $PSScriptRoot 'confucius_requirements.txt'))

    if (-not $SkipModels) {
        Write-Host '3/4 Models (7.4 GB)'
        $env:HF_HOME = Join-Path $Target 'hf'
        New-Item -ItemType Directory -Path $env:HF_HOME -Force | Out-Null
        Invoke-Checked $python @((Join-Path $PSScriptRoot 'confucius_download.py'))
    }
    Write-Host '4/4 Check'
    Invoke-Checked $python @('-c', "import torch, torchaudio, transformers, soundfile, wetext; print(torch.__version__, 'CUDA:', torch.cuda.is_available())")
    Write-Host "Done: $Target"
}
finally { Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue }
