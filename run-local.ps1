[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)][int]$Port = 8765,
    [string]$CredentialFile,
    [switch]$Setup
)

$ErrorActionPreference = 'Stop'
if (-not (Select-String -LiteralPath (Join-Path $PSScriptRoot 'pyproject.toml') -Pattern '^\s*"chromadb==' -Quiet)) {
    throw 'This checkout is the public lesson release. The historical local runtime is preserved at lesson06-baseline.'
}
$initialKey = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'Process')

function Read-OpenAIKey([string]$File) {
    $absolute = [IO.Path]::GetFullPath($File)
    $directory = [IO.Path]::GetPathRoot($absolute)
    $parts = $absolute.Substring($directory.Length) -split '[\\/]'
    if ($directory.StartsWith('\\') -or ($parts | Where-Object {
        $_.TrimEnd(' ', '.') -ieq '_private_corporate' -or $_ -match '~\d+(?:\.|$)'
    })) { throw 'Credential file path is outside the allowed local profile.' }
    foreach ($part in $parts) {
        $directory = Join-Path $directory $part
        if ((Get-Item -LiteralPath $directory).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Credential file cannot be read through a filesystem redirect.'
        }
    }
    $reader = [IO.File]::OpenText($absolute)
    try {
        while (($line = $reader.ReadLine()) -ne $null) {
            if ($line -match '^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*)$') {
                return $Matches[1].Trim().Trim([char]34, [char]39)
            }
        }
    } finally {
        $reader.Dispose()
    }
    return $null
}

Push-Location -LiteralPath $PSScriptRoot
try {
    Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
    if ($Setup -or -not (Test-Path -LiteralPath '.venv/Scripts/python.exe' -PathType Leaf)) {
        uv sync --locked
        if ($LASTEXITCODE -ne 0) { throw 'Python dependency setup failed.' }
    }
    if ($Setup -or -not (Test-Path -LiteralPath 'frontend/dist/index.html' -PathType Leaf)) {
        npm.cmd --prefix frontend ci --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency setup failed.' }
        npm.cmd --prefix frontend run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    }

    $key = $initialKey
    if ($CredentialFile) { $key = Read-OpenAIKey $CredentialFile }
    elseif (-not $key -and (Test-Path -LiteralPath '.env' -PathType Leaf)) {
        $key = Read-OpenAIKey (Join-Path $PSScriptRoot '.env')
    }
    if ($key) { $env:OPENAI_API_KEY = $key }

    & '.\.venv\Scripts\python.exe' -X utf8 -B -m uvicorn 'knowledge_core.web:create_app' --factory --host 127.0.0.1 --port $Port --no-proxy-headers --no-access-log
    if ($LASTEXITCODE -ne 0) { throw 'Local server stopped with an error.' }
} finally {
    [Environment]::SetEnvironmentVariable('OPENAI_API_KEY', $initialKey, 'Process')
    Pop-Location
}
