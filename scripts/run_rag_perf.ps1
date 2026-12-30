[CmdletBinding()]
param(
    [string]$CredentialFile,
    [Parameter(Mandatory)][string[]]$CliArgument
)

$ErrorActionPreference = 'Stop'
$originalKey = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'Process')

function Read-PerfOpenAIKey([string]$File) {
    $absolute = [IO.Path]::GetFullPath($File)
    $partPath = [IO.Path]::GetPathRoot($absolute)
    $parts = $absolute.Substring($partPath.Length) -split '[\\/]'
    if ($partPath.StartsWith('\\') -or ($parts | Where-Object {
        $_.TrimEnd(' ', '.') -ieq '_private_corporate' -or $_ -match '~\d+(?:\.|$)'
    })) { throw 'Credential source must be an approved local file.' }
    foreach ($part in $parts) {
        $partPath = Join-Path $partPath $part
        if ((Get-Item -LiteralPath $partPath).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Credential source cannot use a filesystem redirect.'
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

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($CredentialFile) {
        $resolvedKey = Read-PerfOpenAIKey $CredentialFile
        if (-not $resolvedKey) { throw 'The approved credential source has no OpenAI API key.' }
        $env:OPENAI_API_KEY = $resolvedKey
    }
    & '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.rag_perf @CliArgument
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    [Environment]::SetEnvironmentVariable('OPENAI_API_KEY', $originalKey, 'Process')
    Pop-Location
}
