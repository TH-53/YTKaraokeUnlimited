# scripts/bootstrap.ps1
# Makes sure a private Python 3.11 and the project environment (.venv) exist.
# Nothing has to be installed by hand and no administrator rights are needed:
#   1. downloads `uv` (a tiny single-file tool by Astral) into runtime\uv
#   2. lets uv download a private Python into runtime\python
#   3. creates .venv with that Python (pip included)
# The Python packages, ffmpeg and the separation model are installed afterwards by launcher.py.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}

$German  = $false
try { $German = (Get-UICulture).TwoLetterISOLanguageName -eq 'de' } catch {}
function T($de, $en) { if ($German) { return $de } else { return $en } }

$Root    = Split-Path -Parent $PSScriptRoot
$Runtime = Join-Path $Root 'runtime'
$UvDir   = Join-Path $Runtime 'uv'
$Uv      = Join-Path $UvDir 'uv.exe'
$PyVer   = '3.11'
$Venv    = Join-Path $Root '.venv'

function Get-File($Url, $Out) {
    for ($i = 1; $i -le 3; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Out; return }
        catch { if ($i -eq 3) { throw }; Start-Sleep -Seconds (2 * $i) }
    }
}

try {
    if (-not (Test-Path $Uv)) {
        Write-Host (T '[1/3] Lade den Python-Verwalter herunter (uv, ca. 20 MB) ...' '[1/3] Downloading the Python manager (uv, about 20 MB) ...')
        New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
        $a = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
        $arch = if ($a -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
        $zip = Join-Path $UvDir 'uv.zip'
        Get-File "https://github.com/astral-sh/uv/releases/latest/download/uv-$arch-pc-windows-msvc.zip" $zip
        Expand-Archive -Path $zip -DestinationPath $UvDir -Force
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
        if (-not (Test-Path $Uv)) { throw (T 'uv.exe wurde im Download nicht gefunden.' 'uv.exe was not found in the download.') }
    }

    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Runtime 'python'
    $env:UV_CACHE_DIR          = Join-Path $Runtime 'uv-cache'
    $env:UV_PYTHON_PREFERENCE  = 'only-managed'
    $env:UV_PYTHON_DOWNLOADS   = 'automatic'

    Write-Host (T "[2/3] Lade Python $PyVer herunter (ca. 30 MB) ..." "[2/3] Downloading Python $PyVer (about 30 MB) ...")
    & $Uv python install $PyVer
    if ($LASTEXITCODE -ne 0) { throw (T 'Python konnte nicht heruntergeladen werden.' 'Python could not be downloaded.') }

    Write-Host (T '[3/3] Erstelle die private Umgebung (.venv) ...' '[3/3] Creating the private environment (.venv) ...')
    if (Test-Path $Venv) { Remove-Item $Venv -Recurse -Force }
    & $Uv venv $Venv --python $PyVer --seed
    if ($LASTEXITCODE -ne 0) { throw (T 'Die Umgebung konnte nicht erstellt werden.' 'The environment could not be created.') }
    exit 0
}
catch {
    Write-Host ''
    Write-Host ((T 'FEHLER: ' 'ERROR: ') + $_.Exception.Message) -ForegroundColor Red
    Write-Host (T 'Bitte Internetverbindung, Firewall/VPN und freien Speicherplatz pruefen und run.bat erneut starten.' 'Please check your internet connection, firewall/VPN and free disk space, then start run.bat again.')
    exit 1
}
