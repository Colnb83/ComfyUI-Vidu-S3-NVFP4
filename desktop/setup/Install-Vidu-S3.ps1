$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$InstallRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Cache = Join-Path $InstallRoot '.setup'
$Exe = Join-Path $InstallRoot 'ViduS3.exe'
$App = Join-Path $InstallRoot 'resources/app'
$RuntimePath = Join-Path $InstallRoot 'runtime'
$Compatibility = 'windows-x64-electron43.3.0-py312-cuda130-r1'
$Marker = Join-Path $RuntimePath '.vidu-runtime'
if (-not (Test-Path -LiteralPath (Join-Path $App 'package.json') -PathType Leaf)) {
    throw 'Extract every file from the setup ZIP before launching it.'
}
New-Item -ItemType Directory -Force -Path $Cache | Out-Null
$Lease = [IO.File]::Open((Join-Path $Cache 'install.lock'), 'OpenOrCreate', 'ReadWrite', 'None')

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}

function Get-VerifiedArchive {
    param([string]$Url, [string]$Name, [string]$Digest)
    $Final = Join-Path $Cache $Name
    $Partial = "$Final.part"
    if (Test-Path -LiteralPath $Final -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $Final -Algorithm SHA256).Hash -eq $Digest) { return $Final }
        Remove-Item -LiteralPath $Final
    }
    if ((Test-Path -LiteralPath $Partial -PathType Leaf) -and
        (Get-FileHash -LiteralPath $Partial -Algorithm SHA256).Hash -eq $Digest) {
        Move-Item -LiteralPath $Partial -Destination $Final
        return $Final
    }
    Write-Host "Downloading $Name"
    & curl.exe --fail --location --proto '=https' --proto-redir '=https' --retry 3 --continue-at - --output $Partial $Url
    if ($LASTEXITCODE -in 33,36) {
        if (Test-Path -LiteralPath $Partial -PathType Leaf) { Remove-Item -LiteralPath $Partial }
        Invoke-Checked curl.exe @('--fail','--location','--proto','=https','--proto-redir','=https','--retry','3','--output',$Partial,$Url)
    } elseif ($LASTEXITCODE -ne 0) {
        throw "Download interrupted for $Name. Reopen setup to resume."
    }
    if ((Get-FileHash -LiteralPath $Partial -Algorithm SHA256).Hash -ne $Digest) {
        Remove-Item -LiteralPath $Partial
        throw "SHA-256 verification failed for $Name. Reopen setup to retry."
    }
    Move-Item -LiteralPath $Partial -Destination $Final
    return $Final
}

try {
    if ((Test-Path -LiteralPath $RuntimePath) -and
        (-not (Test-Path -LiteralPath $Marker -PathType Leaf) -or (Get-Content -LiteralPath $Marker -Raw).Trim() -ne $Compatibility)) {
        throw 'This folder already contains a different runtime. Extract the setup ZIP to a fresh folder.'
    }
    if (-not (Test-Path -LiteralPath $Marker -PathType Leaf)) {
        $Python = Get-VerifiedArchive 'https://github.com/astral-sh/python-build-standalone/releases/download/20260807/cpython-3.12.13%2B20260807-x86_64-pc-windows-msvc-install_only.tar.gz' 'python-3.12.13.tar.gz' '6cf2be701aa7e9470454c9c86285c1bcc1832518d63e39c3e34e9d8ea1cbb99f'
        $Stage = Join-Path $Cache 'python'
        Invoke-Checked tar.exe @('-xzf',$Python,'-C',$Cache)
        $Py = Join-Path $Stage 'python.exe'
        & $Py -I -m pip --version
        if ($LASTEXITCODE -ne 0) { Invoke-Checked $Py @('-I','-m','ensurepip') }
        $Torch = Get-VerifiedArchive 'https://download-r2.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp312-cp312-win_amd64.whl' 'torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' '0a09031e93632d14ef49553acd6211ece3ae9cdc0969a369b8c24e3cc4d15be9'
        Invoke-Checked $Py @('-I','-m','pip','--isolated','--disable-pip-version-check','install','--no-deps',$Torch)
        Invoke-Checked $Py @('-I','-m','pip','--isolated','--disable-pip-version-check','install','--index-url','https://pypi.org/simple','--require-hashes','--no-deps','--only-binary=:all:','-r',(Join-Path $InstallRoot 'requirements.lock'))
        Invoke-Checked $Py @('-I','-m','pip','--isolated','--disable-pip-version-check','check')
        Invoke-Checked $Py @('-I','-c','import torch, av, soundfile; from imageio_ffmpeg import get_ffmpeg_exe; assert torch.__version__ == ''2.14.1+cu130''; print(get_ffmpeg_exe())')
        Set-Content -LiteralPath (Join-Path $Stage '.vidu-runtime') -Value $Compatibility -Encoding ASCII
        Move-Item -LiteralPath $Stage -Destination $RuntimePath
    }
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
        $ShellZip = Get-VerifiedArchive 'https://github.com/electron/electron/releases/download/v43.3.0/electron-v43.3.0-win32-x64.zip' 'electron-43.3.0.zip' '18528bedc6a9b04bdc5efb7b803cbc3cb0e5ea6415d54046e23d464d89a00da9'
        $Shell = Join-Path $Cache 'electron'
        New-Item -ItemType Directory -Force -Path $Shell | Out-Null
        Expand-Archive -LiteralPath $ShellZip -DestinationPath $Shell -Force
        Get-ChildItem -LiteralPath $Shell | Where-Object {$_.Name -notin @('electron.exe','resources')} |
            Copy-Item -Destination $InstallRoot -Recurse -Force
        Copy-Item -LiteralPath (Join-Path $Shell 'electron.exe') -Destination $Exe
    }
} finally {
    $Lease.Dispose()
}
if ($env:VIDU_SETUP_NO_LAUNCH -ne '1') {
    Start-Process -FilePath $Exe -WorkingDirectory $InstallRoot
}
