<#
.SYNOPSIS
  Native Windows PowerShell control center for Colab AI Studio (NO WSL2 required).

.DESCRIPTION
  - Automatically syncs active Windows System Proxy (e.g. 127.0.0.1:7897) into HTTP_PROXY/HTTPS_PROXY
  - Manages Colab GPU sessions with guaranteed auto-stop in finally {} (0.00/hr idle safety)
  - Supports both Drive-mounted workflows and zero-Drive ephemeral workflows (upload -> exec -> download -> stop)
  - Wraps rclone for direct Google Drive CRUD on MyDrive/colab-ai-studio/
  - Wraps gemini-api with automatic proxy + .env GEMINI_API_KEY loading

.EXAMPLE
  .\local\studio.ps1 usage
  .\local\studio.ps1 sessions
  .\local\studio.ps1 stop
  .\local\studio.ps1 run-local T4 scripts/run_music.py --bootstrap music --out-remote /content/out.wav --out-local .\out.wav -- --prompt "warm lo-fi piano" --instrumental --duration 15 --output /content/out.wav
  .\local\studio.ps1 drive auth
  .\local\studio.ps1 drive ls
  .\local\studio.ps1 gemini tts "你好世界" --out .\hello.wav
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Command = "help",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RestArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DriveRemote = "gdrive:colab-ai-studio"

function Sync-SystemProxy {
    try {
        $reg = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction Stop
        if ($reg.ProxyEnable -eq 1 -and -not [string]::IsNullOrWhiteSpace($reg.ProxyServer)) {
            $proxy = $reg.ProxyServer.Trim()
            if ($proxy -notmatch '^https?://') {
                $proxy = "http://$proxy"
            }
            $env:HTTP_PROXY  = $proxy
            $env:HTTPS_PROXY = $proxy
            $env:ALL_PROXY   = $proxy
            if (-not $env:NO_PROXY) {
                $env:NO_PROXY = "localhost,127.0.0.1,::1"
            }
        }
    } catch {}
}

function Load-DotEnvKey {
    if ($env:GEMINI_API_KEY) { return }
    $candidates = @(
        (Join-Path $RepoRoot ".env"),
        (Join-Path (Split-Path -Parent $RepoRoot) ".env")
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) {
            foreach ($line in Get-Content $p) {
                if ($line -match '^\s*GEMINI_API_KEY\s*=\s*(.+)$') {
                    $env:GEMINI_API_KEY = $Matches[1].Trim().Trim('"').Trim("'")
                    return
                }
            }
        }
    }
}

function Resolve-Rclone {
    $cmd = Get-Command rclone -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\rclone.exe"
    if (Test-Path $wingetLinks) { return $wingetLinks }
    $found = Get-ChildItem -Path (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages") -Filter "rclone.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { return $found.FullName }
    throw "rclone not found. Install via: winget install --id Rclone.Rclone -e"
}

function Upload-StudioCode {
    param([string]$Session)
    $pySetup = @"
import os
for d in ("/content/studio", "/content/studio/configs", "/content/studio/scripts"):
    os.makedirs(d, exist_ok=True)
"@
    $pySetup | colab exec -s $Session | Out-Null
    foreach ($f in Get-ChildItem (Join-Path $RepoRoot "configs\*")) {
        colab upload -s $Session $f.FullName "/content/studio/configs/$($f.Name)" | Out-Null
    }
    foreach ($f in Get-ChildItem (Join-Path $RepoRoot "scripts\*.py")) {
        colab upload -s $Session $f.FullName "/content/studio/scripts/$($f.Name)" | Out-Null
    }
}

Sync-SystemProxy

switch ($Command.ToLower()) {
    "usage" {
        colab usage
    }
    "sessions" {
        colab sessions
    }
    "stop" {
        colab stop --all
        colab sessions
    }
    "run" {
        if ($RestArgs.Count -lt 2) {
            throw "Usage: .\local\studio.ps1 run <CPU|T4|L4|A100|H100> <script.py> [args...]"
        }
        $gpu = $RestArgs[0]
        $scriptArgs = ($RestArgs[1..($RestArgs.Count - 1)] -join " ")
        $session = "studio-$($gpu.ToLower())"
        try {
            Write-Host "[Studio] Provisioning Colab ($gpu) session '$session'..."
            if ($gpu.ToUpper() -eq "CPU") {
                colab new -s $session
            } else {
                colab new -s $session --gpu $gpu --high-mem
            }
            Write-Host "[Studio] Mounting Google Drive (click OAuth link if prompted)..."
            colab drivemount -s $session
            $code = @"
import os, subprocess
os.chdir("/content/drive/MyDrive/colab-ai-studio/code")
subprocess.run(r'''python3 $scriptArgs''', shell=True, check=True)
"@
            $code | colab exec -s $session --timeout 1800
            if ($LASTEXITCODE -ne 0) { throw "colab exec failed with exit code $LASTEXITCODE" }
        } finally {
            Write-Host "[Studio] Auto-stopping session '$session'..."
            colab stop -s $session
        }
    }
    "run-local" {
        # Ephemeral zero-Drive workflow: uploads local repo scripts, runs on Colab, downloads artifact, stops VM.
        # Usage: .\local\studio.ps1 run-local <CPU|T4|L4|A100> <scripts/run_x.py> [--bootstrap <group>] [--out-remote <path>] [--out-local <path>] -- <script args...>
        if ($RestArgs.Count -lt 2) {
            throw "Usage: .\local\studio.ps1 run-local <CPU|T4|L4|A100> <scripts/xxx.py> [--bootstrap <group>] [--out-remote <path>] [--out-local <path>] -- [script args...]"
        }
        $gpu = $RestArgs[0]
        $scriptRel = $RestArgs[1]
        $bootstrapGroup = ""
        $outRemote = ""
        $outLocal = ""
        $passArgs = @()

        $i = 2
        while ($i -lt $RestArgs.Count) {
            $tok = $RestArgs[$i]
            if ($tok -eq "--") {
                if ($i + 1 -lt $RestArgs.Count) {
                    $passArgs = $RestArgs[($i + 1)..($RestArgs.Count - 1)]
                }
                break
            } elseif ($tok -eq "--bootstrap" -and $i + 1 -lt $RestArgs.Count) {
                $bootstrapGroup = $RestArgs[$i + 1]; $i += 2
            } elseif ($tok -eq "--out-remote" -and $i + 1 -lt $RestArgs.Count) {
                $outRemote = $RestArgs[$i + 1]; $i += 2
            } elseif ($tok -eq "--out-local" -and $i + 1 -lt $RestArgs.Count) {
                $outLocal = $RestArgs[$i + 1]; $i += 2
            } else {
                $passArgs += $tok; $i += 1
            }
        }

        $session = "studio-ephem-$($gpu.ToLower())"
        try {
            Write-Host "[Studio] Provisioning ephemeral Colab ($gpu) session '$session'..."
            if ($gpu.ToUpper() -eq "CPU") {
                colab new -s $session
            } else {
                colab new -s $session --gpu $gpu --high-mem
            }
            Write-Host "[Studio] Syncing configs & scripts to /content/studio..."
            Upload-StudioCode -Session $session

            if ($bootstrapGroup) {
                Write-Host "[Studio] Bootstrapping dependency group '$bootstrapGroup'..."
                $bootPy = @"
import os, subprocess
os.chdir("/content/studio")
subprocess.run(["python3", "scripts/bootstrap_colab.py", "$bootstrapGroup"], check=True)
"@
                $bootPy | colab exec -s $session --timeout 900
                if ($LASTEXITCODE -ne 0) { throw "bootstrap failed with exit code $LASTEXITCODE" }
            }

            if (-not $passArgs -or $passArgs.Count -eq 0) {
                $jsonArgs = "[]"
            } else {
                $jsonArgs = ConvertTo-Json -InputObject @($passArgs) -Compress
                if (-not $jsonArgs.StartsWith("[")) { $jsonArgs = "[$jsonArgs]" }
            }

            $runPy = @"
import json, os, subprocess
os.chdir("/content/studio")
extra = json.loads(r'''$jsonArgs''')
cmd = ["python3", "$scriptRel", *extra]
print("[Studio] Running:", cmd, flush=True)
subprocess.run(cmd, check=True)
"@
            $runPy | colab exec -s $session --timeout 1800
            if ($LASTEXITCODE -ne 0) { throw "script execution failed with exit code $LASTEXITCODE" }

            if ($outRemote -and $outLocal) {
                $parent = Split-Path -Parent $outLocal
                if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
                Write-Host "[Studio] Downloading $outRemote -> $outLocal..."
                colab download -s $session $outRemote $outLocal
                if ($LASTEXITCODE -ne 0) { throw "colab download failed with exit code $LASTEXITCODE" }
            }
        } finally {
            Write-Host "[Studio] Auto-stopping session '$session'..."
            colab stop -s $session
        }
    }
    "drive" {
        $rclone = Resolve-Rclone
        $sub = if ($RestArgs.Count -gt 0) { $RestArgs[0].ToLower() } else { "ls" }
        $subArgs = if ($RestArgs.Count -gt 1) { $RestArgs[1..($RestArgs.Count - 1)] } else { @() }
        switch ($sub) {
            "auth" {
                Write-Host "[Drive] Creating/updating rclone remote 'gdrive' (browser OAuth will open via proxy $env:HTTPS_PROXY)..."
                & $rclone config create gdrive drive scope=drive
            }
            "ls" {
                $rel = if ($subArgs.Count -gt 0) { "/$($subArgs[0].TrimStart('/'))" } else { "" }
                & $rclone lsf "${DriveRemote}${rel}"
            }
            "mkdir" {
                if ($subArgs.Count -lt 1) { throw "Usage: .\local\studio.ps1 drive mkdir <subpath>" }
                & $rclone mkdir "${DriveRemote}/$($subArgs[0].TrimStart('/'))"
            }
            "push" {
                if ($subArgs.Count -lt 2) { throw "Usage: .\local\studio.ps1 drive push <localPath> <remoteSubpath>" }
                & $rclone copyto $subArgs[0] "${DriveRemote}/$($subArgs[1].TrimStart('/'))" --progress
            }
            "pull" {
                if ($subArgs.Count -lt 2) { throw "Usage: .\local\studio.ps1 drive pull <remoteSubpath> <localPath>" }
                & $rclone copyto "${DriveRemote}/$($subArgs[0].TrimStart('/'))" $subArgs[1] --progress
            }
            "rm" {
                if ($subArgs.Count -lt 1) { throw "Usage: .\local\studio.ps1 drive rm <remoteSubpath>" }
                & $rclone deletefile "${DriveRemote}/$($subArgs[0].TrimStart('/'))"
            }
            default {
                & $rclone $sub @subArgs
            }
        }
    }
    "gemini" {
        Load-DotEnvKey
        & gemini-api @RestArgs
    }
    default {
        Write-Host @"
Colab AI Studio (Native Windows PowerShell — No WSL2)

Commands:
  .\local\studio.ps1 usage
  .\local\studio.ps1 sessions
  .\local\studio.ps1 stop
  .\local\studio.ps1 run <CPU|T4|L4|A100|H100> <script.py> [args...]
  .\local\studio.ps1 run-local <CPU|T4|L4|A100> <scripts/xxx.py> [--bootstrap <group>] [--out-remote <p>] [--out-local <p>] -- [args...]
  .\local\studio.ps1 drive <auth|ls|mkdir|push|pull|rm> [args...]
  .\local\studio.ps1 gemini <subcommand> [args...]
"@
    }
}
