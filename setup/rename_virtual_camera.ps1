<#
.SYNOPSIS
    Rename the virtual camera device that Morphify publishes to.

.DESCRIPTION
    Morphify does not own this name. The outgoing feed goes through the
    DirectShow filter that the OBS Studio installer registers, and the name
    other apps list it under lives in the registry, not in Morphify's code --
    the app only reads it back. So changing it means editing OBS's own
    registration.

    Two consequences worth knowing before running this:

      * It is machine-wide. Every program that lists cameras sees the new
        name, OBS Studio included. There is one filter, not one per app.
      * Reinstalling or updating OBS rewrites the registration and reverts
        it. Re-run this afterwards.

    Needs an elevated prompt, because the keys live under HKEY_CLASSES_ROOT.

.PARAMETER Name
    The name to use. Omit it and the script proposes the first real camera's
    name with " 2" appended, which is the usual intent -- a second entry that
    sorts next to the real one.

.PARAMETER Revert
    Restore the stock "OBS Virtual Camera" name.

.EXAMPLE
    .\rename_virtual_camera.ps1
    .\rename_virtual_camera.ps1 -Name "Logitech Webcam C925e 2"
    .\rename_virtual_camera.ps1 -Revert
#>
[CmdletBinding()]
param(
    [string] $Name,
    [switch] $Revert
)

$ErrorActionPreference = "Stop"

$VideoInputCategory = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"
$ObsFilterClsid     = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
$StockName          = "OBS Virtual Camera"

$InstanceKey = "Registry::HKEY_CLASSES_ROOT\CLSID\$VideoInputCategory\Instance\$ObsFilterClsid"
$ClassKey    = "Registry::HKEY_CLASSES_ROOT\CLSID\$ObsFilterClsid"

function Test-Elevated {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($id)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-Path $InstanceKey)) {
    Write-Host "The OBS virtual camera is not registered on this machine." -ForegroundColor Red
    Write-Host "Install OBS Studio once (it never has to run): https://obsproject.com/download"
    exit 1
}

$current = (Get-ItemProperty $InstanceKey).FriendlyName
Write-Host "Current device name: $current"

if ($Revert) {
    $Name = $StockName
}

if (-not $Name) {
    # The virtual camera is itself a listed capture device, so exclude the
    # name we are about to replace -- otherwise it can propose a name based
    # on itself.
    $real = @(Get-PnpDevice -Class Camera, Image -Status OK -ErrorAction SilentlyContinue |
              Select-Object -ExpandProperty FriendlyName |
              Where-Object { $_ -and $_ -ne $current })
    if ($real.Count -eq 0) {
        Write-Host "No other camera found to base a name on. Pass -Name explicitly." -ForegroundColor Red
        exit 1
    }
    $Name = "$($real[0]) 2"
    Write-Host "Proposed name (from '$($real[0])'): $Name"
}

if ($Name -eq $current) {
    Write-Host "Already named '$Name'. Nothing to do." -ForegroundColor Green
    exit 0
}

if (-not (Test-Elevated)) {
    Write-Host ""
    Write-Host "This needs an elevated prompt (the keys are under HKEY_CLASSES_ROOT)." -ForegroundColor Yellow
    Write-Host "Right-click PowerShell > Run as administrator, then:"
    Write-Host ""
    Write-Host "  cd '$PSScriptRoot'"
    if ($Revert) {
        Write-Host "  .\rename_virtual_camera.ps1 -Revert"
    } else {
        Write-Host "  .\rename_virtual_camera.ps1 -Name `"$Name`""
    }
    Write-Host ""
    exit 1
}

# FriendlyName is what camera pickers enumerate; the class key's default
# value is the COM description. Setting both keeps them consistent.
Set-ItemProperty -Path $InstanceKey -Name "FriendlyName" -Value $Name
if (Test-Path $ClassKey) {
    Set-Item -Path $ClassKey -Value $Name
}

$after = (Get-ItemProperty $InstanceKey).FriendlyName
if ($after -eq $Name) {
    Write-Host "Renamed to: $after" -ForegroundColor Green
    Write-Host ""
    Write-Host "Apps already running still show the old name -- restart them"
    Write-Host "(and Morphify) to pick it up."
} else {
    Write-Host "Rename did not take. Registry still reads: $after" -ForegroundColor Red
    exit 1
}
