[CmdletBinding()]
param(
    [string]$DestinationDirectory
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($DestinationDirectory)) {
    $DestinationDirectory = Join-Path $projectRoot "data\downloads"
}
$DestinationDirectory = [System.IO.Path]::GetFullPath($DestinationDirectory)

$driveRoot = [System.IO.Path]::GetPathRoot($DestinationDirectory)
$drive = [System.IO.DriveInfo]::new($driveRoot)
if ($drive.DriveType -ne [System.IO.DriveType]::Removable) {
    throw "Destination must be on a removable drive. Current drive type: $($drive.DriveType)"
}
if ($drive.DriveFormat -eq "FAT32") {
    throw "FAT32 cannot store this archive because of its 4 GB file-size limit."
}
if ($drive.AvailableFreeSpace -lt 20GB) {
    throw "At least 20 GB must be free on $driveRoot before downloading."
}

$archiveName = "common-voice-scripted-speech-27-0-kabyle-7c23583c.tar.gz"
$archivePath = Join-Path $DestinationDirectory $archiveName
$partialPath = "$archivePath.part"
if (Test-Path -LiteralPath $archivePath) {
    throw "The archive already exists: $archivePath"
}

$curl = Get-Command curl.exe -ErrorAction Stop
New-Item -ItemType Directory -Path $DestinationDirectory -Force | Out-Null

$secureKey = Read-Host "Enter your new Mozilla API key (input is hidden)" -AsSecureString
if ($secureKey.Length -eq 0) {
    throw "An API key is required."
}

$bstr = [IntPtr]::Zero
$key = $null
$response = $null
$downloadUrl = $null
try {
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    $key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    $response = Invoke-RestMethod `
        -Method Post `
        -Uri "https://mozilladatacollective.com/api/datasets/cmu5xcvp800eao107zfex7alc/download" `
        -Headers @{ Authorization = "Bearer $key" } `
        -ContentType "application/json"

    $downloadUrl = [string]$response.downloadUrl
    if ([string]::IsNullOrWhiteSpace($downloadUrl)) {
        throw "Mozilla did not return a download URL."
    }
    if (([Uri]$downloadUrl).Scheme -ne "https") {
        throw "Mozilla returned a non-HTTPS download URL."
    }

    Write-Output "Downloading Common Voice 27.0 Kabyle to the removable drive. This is a large archive."
    & $curl.Source `
        --fail `
        --location `
        --silent `
        --show-error `
        --retry 5 `
        --retry-delay 5 `
        --continue-at - `
        --output $partialPath `
        $downloadUrl
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed. The partial file is retained; rerun this script to request a fresh URL and resume."
    }

    $downloaded = Get-Item -LiteralPath $partialPath
    if ($downloaded.Length -lt 1GB) {
        throw "Downloaded file is unexpectedly small. The partial file is retained for diagnosis."
    }

    $stream = [System.IO.File]::OpenRead($partialPath)
    try {
        $firstByte = $stream.ReadByte()
        $secondByte = $stream.ReadByte()
    }
    finally {
        $stream.Dispose()
    }
    if ($firstByte -ne 0x1f -or $secondByte -ne 0x8b) {
        throw "Downloaded file is not a gzip archive. The partial file is retained for diagnosis."
    }

    Move-Item -LiteralPath $partialPath -Destination $archivePath
    $archive = Get-Item -LiteralPath $archivePath
    Write-Output ("Download complete: {0} ({1:N2} GB)" -f $archive.FullName, ($archive.Length / 1GB))
}
finally {
    if ($bstr -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
    if ($secureKey) {
        $secureKey.Dispose()
    }
    Remove-Variable secureKey, key, response, downloadUrl -ErrorAction SilentlyContinue
}
