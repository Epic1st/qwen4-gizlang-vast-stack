# =============================================================================
# GizLang / Qwen4-NV4 One-Command Auto-Deploy Wrapper (Windows PowerShell)
# =============================================================================
# Forwards all CLI flags untouched to `deploy_gizlang_dp8.py`.
# Loads `.env.deploy.local` into process environment when present (existing
# environment variables always take precedence).
#
# Examples:
#   .\deploy_gizlang.ps1
#   .\deploy_gizlang.ps1 --auto-rent --dry-run
#   .\deploy_gizlang.ps1 --instance-id <YOUR_INSTANCE_ID> --base-remote-port 30031 --ssh-remote-port 30025 --proxy-prefix giz-stage --skip-cutover
#   .\deploy_gizlang.ps1 --auto-rent --role primary --gpus 8 --max-price 3.50
#   .\deploy_gizlang.ps1 --auto-rent --role backup --gpus 1 --rent-type on-demand --max-price 1.10
# =============================================================================

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DeployPy = Join-Path $ScriptDir "deploy_gizlang_dp8.py"
$EnvLocal = Join-Path $ScriptDir ".env.deploy.local"
$EnvExample = Join-Path $ScriptDir ".env.deploy.example"

if (-not (Test-Path -LiteralPath $DeployPy)) {
    Write-Error "Missing deployment script: $DeployPy"
    exit 1
}

# Load `.env.deploy.local` into current process environment without clobbering
# variables already explicitly set in the shell.
if (Test-Path -LiteralPath $EnvLocal) {
    foreach ($rawLine in Get-Content -LiteralPath $EnvLocal -Encoding UTF8) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
            continue
        }
        if ($line.StartsWith("export ")) {
            $line = $line.Substring(7).Trim()
        }
        $eqIdx = $line.IndexOf("=")
        if ($eqIdx -lt 1) {
            continue
        }
        $key = $line.Substring(0, $eqIdx).Trim()
        $val = $line.Substring($eqIdx + 1).Trim()
        if ($val.Length -ge 2) {
            if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                $val = $val.Substring(1, $val.Length - 2)
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($key)) {
            $existing = [Environment]::GetEnvironmentVariable($key, "Process")
            if ([string]::IsNullOrWhiteSpace($existing)) {
                [Environment]::SetEnvironmentVariable($key, $val, "Process")
            }
        }
    }
}

# Detect read-only preview / help flags so users can run `--help` or `--dry-run`
# even before creating `.env.deploy.local`.
$IsHelpOrDryRun = $false
foreach ($arg in $args) {
    if ($arg -in @("-h", "--help", "--dry-run")) {
        $IsHelpOrDryRun = $true
        break
    }
}

if (-not $IsHelpOrDryRun -and -not (Test-Path -LiteralPath $EnvLocal) -and [string]::IsNullOrWhiteSpace($env:VAST_API_KEY)) {
    Write-Host ""
    Write-Host "[SETUP REQUIRED] Local credentials file not found: $EnvLocal" -ForegroundColor Yellow
    Write-Host "  1. Copy the template: Copy-Item `"$EnvExample`" `"$EnvLocal`""
    Write-Host "  2. Edit `"$EnvLocal`" and fill in VAST_API_KEY, VPS_PASSWORD (or VPS_SSH_KEY), and POD_SSH_KEY_PATH."
    Write-Host "  3. Re-run .\deploy_gizlang.ps1 (or run with --dry-run to preview first)."
    Write-Host ""
    exit 2
}

# Locate Python 3 executable
$PythonExe = $null
$PythonPrefix = @()
if (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonExe = "py"
    $PythonPrefix = @("-3")
} else {
    Write-Error "Python 3 was not found in PATH. Install Python 3.10+ and re-run."
    exit 1
}

$env:PYTHONIOENCODING = "utf-8"

& $PythonExe @PythonPrefix $DeployPy @args
$exitCode = $LASTEXITCODE
if ($null -eq $exitCode) {
    $exitCode = 0
}
exit $exitCode
