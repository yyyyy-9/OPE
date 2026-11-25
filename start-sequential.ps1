param([int]$Port=8765,[switch]$NoBrowser)
& (Join-Path $PSScriptRoot 'start-workbench.ps1') -Port $Port -NoBrowser:$NoBrowser
