param([int]$Port = 8765, [switch]$NoBrowser, [switch]$CheckOnly, [switch]$PythonPathOnly, [switch]$SetupPython, [switch]$SelectPython, [switch]$PythonPathBase64)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$taskLaunchLog = Join-Path $env:TEMP 'ope-launcher.log'
function Write-OpeLaunchStage([string]$Message) {
  try { [IO.File]::AppendAllText($taskLaunchLog,([DateTime]::Now.ToString('s') + ' [' + $PID + '] ' + $Message + "`r`n")) } catch { }
}
Write-OpeLaunchStage ('start ' + $taskRoot)

function Test-OpePython([string]$Executable, [switch]$Capabilities, [string]$Root=$taskRoot) {
  $taskProcess = $null
  try {
    $taskInfo = New-Object System.Diagnostics.ProcessStartInfo
    $taskInfo.FileName = $Executable
    $taskInfo.Arguments = '-B "' + (Join-Path $Root 'python_backend\runtime_probe.py') + '"'
    if ($SetupPython) { $taskInfo.Arguments += ' --setup' }
    if ($Capabilities) { $taskInfo.Arguments += ' --capabilities' }
    $taskInfo.WorkingDirectory = $Root
    $taskInfo.UseShellExecute = $false
    $taskInfo.CreateNoWindow = $true
    $taskInfo.RedirectStandardOutput = $true
    $taskInfo.RedirectStandardError = $true
    $taskInfo.StandardOutputEncoding = New-Object System.Text.UTF8Encoding
    $taskInfo.StandardErrorEncoding = New-Object System.Text.UTF8Encoding
    $taskProcess = New-Object System.Diagnostics.Process
    $taskProcess.StartInfo = $taskInfo
    [void]$taskProcess.Start()
    $taskOutput = $taskProcess.StandardOutput.ReadToEndAsync()
    $taskError = $taskProcess.StandardError.ReadToEndAsync()
    if (-not $taskProcess.WaitForExit(30000)) {
      $taskProcess.Kill()
      return [pscustomobject]@{ok=$false; candidate=$Executable; error='Python startup/import check timed out after 30 seconds.'}
    }
    $taskText = $taskOutput.Result.Trim()
    $taskStderr = $taskError.Result.Trim()
    $taskProbe = $null
    if ($taskText) {
      try { $taskProbe = $taskText | ConvertFrom-Json } catch { }
    }
    if ($taskProcess.ExitCode -eq 0 -and $taskProbe -and $taskProbe.ok) {
      return [pscustomobject]@{ok=$true; candidate=$Executable; python=$taskProbe.python; details=$taskProbe; json=$taskText}
    }
    $taskReason = if ($taskProbe -and $taskProbe.error) { $taskProbe.error_type + ': ' + $taskProbe.error } elseif ($taskProcess.ExitCode -eq 9009) { 'Windows Python alias did not start an interpreter (exit 9009).' } elseif ($taskStderr) { $taskStderr } elseif ($taskText) { $taskText } else { 'Python did not return a valid startup result (exit ' + $taskProcess.ExitCode + ').' }
    return [pscustomobject]@{ok=$false; candidate=$Executable; error=$taskReason}
  } catch {
    return [pscustomobject]@{ok=$false; candidate=$Executable; error=$_.Exception.Message}
  } finally {
    if ($taskProcess) { $taskProcess.Dispose() }
  }
}

function Get-OpePythonCandidates {
  $taskFound = New-Object 'System.Collections.Generic.List[string]'
  foreach ($taskRelative in @('.venv-cpu\Scripts\python.exe','python_backend\.venv\Scripts\python.exe')) {
    $taskFound.Add((Join-Path $taskRoot $taskRelative))
  }
  foreach ($taskCommandName in @('python','python3')) {
    foreach ($taskCommand in @(Get-Command $taskCommandName -All -CommandType Application -ErrorAction SilentlyContinue)) {
      if ($taskCommand.Source) { $taskFound.Add($taskCommand.Source) }
    }
  }
  foreach ($taskVariable in @('VIRTUAL_ENV','CONDA_PREFIX')) {
    $taskPrefix = [Environment]::GetEnvironmentVariable($taskVariable,'Process')
    if ($taskPrefix) {
      $taskFound.Add((Join-Path $taskPrefix 'python.exe'))
      $taskFound.Add((Join-Path $taskPrefix 'Scripts\python.exe'))
    }
  }
  # Standard Python registrations, independent of Explorer's PATH.
  foreach ($taskRegistry in @('HKCU:\SOFTWARE\Python','HKLM:\SOFTWARE\Python','HKLM:\SOFTWARE\WOW6432Node\Python')) {
    foreach ($taskCompany in @(Get-ChildItem -LiteralPath $taskRegistry -ErrorAction SilentlyContinue)) {
      foreach ($taskTag in @(Get-ChildItem -LiteralPath $taskCompany.PSPath -ErrorAction SilentlyContinue)) {
        $taskInstall = Join-Path $taskTag.PSPath 'InstallPath'
        if (Test-Path -LiteralPath $taskInstall) {
          $taskKey = Get-Item -LiteralPath $taskInstall
          $taskRegistered = $taskKey.GetValue('ExecutablePath')
          $taskDirectory = $taskKey.GetValue('')
          if ($taskRegistered) { $taskFound.Add([string]$taskRegistered) }
          if ($taskDirectory) { $taskFound.Add((Join-Path $taskDirectory 'python.exe')) }
        }
      }
    }
  }
  # Common Conda installations may deliberately not register Python or alter PATH.
  foreach ($taskBase in @($env:ProgramData,$env:USERPROFILE,(Join-Path $env:LOCALAPPDATA 'Programs'))) {
    if ($taskBase) {
      foreach ($taskDistribution in @('miniforge3','miniconda3','anaconda3')) {
        $taskFound.Add((Join-Path (Join-Path $taskBase $taskDistribution) 'python.exe'))
      }
    }
  }
  return @($taskFound | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique)
}

try {
  if (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'dist\index.html'))) { throw 'Built UI missing. Developer: run npm ci and npm run build.' }
  $env:PYTHONUTF8 = '1'
  $env:PYTHONPATH = Join-Path $taskRoot 'python_backend\src'
  $taskPrefsPath = Join-Path $env:LOCALAPPDATA 'OpticalPathExplorer\runtime.json'
  $taskPrefs = $null
  if (Test-Path -LiteralPath $taskPrefsPath) { try { $taskPrefs = Get-Content -LiteralPath $taskPrefsPath -Raw -Encoding UTF8 | ConvertFrom-Json } catch { } }
  $taskCandidates = if ($env:OPE_PYTHON) { @($env:OPE_PYTHON) } else { @($taskPrefs.python) + @(Get-OpePythonCandidates) | Where-Object { $_ } | Select-Object -Unique }
  Write-OpeLaunchStage ('candidates ready: ' + @($taskCandidates).Count)
  $taskAttempts = New-Object 'System.Collections.Generic.List[object]'
  $taskRuntime = $null
  if ($SelectPython -or (-not $NoBrowser -and -not $CheckOnly -and -not $PythonPathOnly -and -not $PythonPathBase64)) {
    . (Join-Path $taskRoot 'runtime-picker.ps1')
    Write-OpeLaunchStage 'enter chooser'
    $taskRuntime = Select-OpeRuntime $taskCandidates $taskPrefsPath
    Write-OpeLaunchStage 'chooser returned'
    if (-not $taskRuntime) { return }
  } else {
    foreach ($taskCandidate in $taskCandidates) {
      $taskAttempt = Test-OpePython $taskCandidate
      $taskAttempts.Add($taskAttempt)
      if ($taskAttempt.ok) { $taskRuntime = $taskAttempt; break }
    }
  }
  if (-not $taskRuntime) {
    $taskProblems = @($taskAttempts | ForEach-Object { $_.candidate + "`r`n  " + $_.error }) -join "`r`n`r`n"
    $taskLog = Join-Path $env:TEMP 'ope-startup-error.txt'
    [IO.File]::WriteAllText($taskLog,$taskRoot + "`r`n`r`n" + $taskProblems,(New-Object System.Text.UTF8Encoding))
    $taskHint = if ($env:OPE_PYTHON) { 'OPE_PYTHON explicitly selects this interpreter. Correct that path or install its required packages.' } elseif ($SetupPython) { 'No Python 3.13 was found for the pinned CPU installer. Install Python 3.13 or set OPE_PYTHON to that python.exe.' } else { 'No usable Python 3.11+ with NumPy 2+ / SciPy 1.14+ was found. Install dependencies using python_backend\cpu_setup.cmd, or set OPE_PYTHON to an existing working python.exe.' }
    throw ($taskHint + "`r`n`r`n" + $taskProblems + "`r`n`r`nDetails: " + $taskLog)
  }
  $taskPython = $taskRuntime.python
  Write-OpeLaunchStage ('selected Python: ' + $taskPython)
  if ($PythonPathBase64) { Write-Output ([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($taskPython))); return }
  if ($PythonPathOnly) { Write-Output $taskPython; return }
  if ($CheckOnly) { Write-Output $taskRuntime.json; return }
  $taskSignature = (& $taskPython -B -c 'import json,sys;from ope_optics.service import runtime_signature;print(json.dumps(runtime_signature(sys.argv[1])))' $taskRoot) | ConvertFrom-Json
  $taskPortPath = Join-Path $env:LOCALAPPDATA ('OpticalPathExplorer\port-' + $taskSignature.app_id.Substring(0,16) + '.json')
  if (-not $PSBoundParameters.ContainsKey('Port') -and (Test-Path -LiteralPath $taskPortPath)) {
    try { $taskLastPort = Get-Content -LiteralPath $taskPortPath -Raw | ConvertFrom-Json; if ($taskLastPort.port -ge 1024 -and $taskLastPort.port -le 65525) { $Port = [int]$taskLastPort.port } } catch { }
  }
  $taskReady = $false
  for ($taskPortOffset = 0; $taskPortOffset -lt 10; $taskPortOffset++) {
    $taskUrl = 'http://127.0.0.1:' + ($Port + $taskPortOffset)
    try {
      $taskResponse = Invoke-RestMethod -Uri "$taskUrl/api/v1/sequential/health" -TimeoutSec 1
      if ($taskResponse.ok -and $taskResponse.data.service -eq 'ope-python' -and $taskResponse.data.build_id -eq $taskSignature.build_id -and $taskResponse.data.app_id -eq $taskSignature.app_id -and $taskResponse.data.runtime_id -eq $taskSignature.runtime_id) { $taskReady = $true; break }
      continue
    } catch { }
    $taskListener = Get-NetTCPConnection -LocalPort ($Port + $taskPortOffset) -State Listen -ErrorAction SilentlyContinue
    if ($taskListener) { continue }
    $taskStdout = Join-Path $env:TEMP ('ope-python-' + ($Port + $taskPortOffset) + '.log')
    $taskStderr = Join-Path $env:TEMP ('ope-python-' + ($Port + $taskPortOffset) + '-error.log')
    $taskArguments = '-B -m ope_optics serve --app-root "' + $taskRoot + '" --port ' + ($Port + $taskPortOffset)
    $taskProcess = Start-Process -FilePath $taskPython -ArgumentList $taskArguments -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $taskStdout -RedirectStandardError $taskStderr
    for ($taskAttempt = 0; $taskAttempt -lt 40; $taskAttempt++) {
      Start-Sleep -Milliseconds 250
      if ($taskProcess.HasExited) { throw "Python service could not start. See $taskStderr" }
      try { $taskResponse = Invoke-RestMethod -Uri "$taskUrl/api/v1/sequential/health" -TimeoutSec 1; if ($taskResponse.ok -and $taskResponse.data.build_id -eq $taskSignature.build_id -and $taskResponse.data.app_id -eq $taskSignature.app_id -and $taskResponse.data.runtime_id -eq $taskSignature.runtime_id) { $taskReady = $true; break } } catch { }
    }
    if ($taskReady) { break }
  }
  if (-not $taskReady) { throw 'No free loopback port or Python service did not become ready.' }
  [IO.Directory]::CreateDirectory((Split-Path -Parent $taskPortPath)) | Out-Null
  [IO.File]::WriteAllText($taskPortPath,('{"port":' + ($Port + $taskPortOffset) + '}'))
  Write-OpeLaunchStage ('ready ' + $taskUrl)
  if (-not $NoBrowser) { Start-Process "$taskUrl/" -WindowStyle Normal }
  Write-Output "$taskUrl/"
} catch {
  Write-OpeLaunchStage ('failed: ' + $_.Exception.Message)
  if ($NoBrowser -or $CheckOnly -or $PythonPathOnly -or $PythonPathBase64) { throw }
  [Console]::Error.WriteLine($_.Exception.Message)
  Add-Type -AssemblyName System.Windows.Forms
  [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'Optical Path Explorer') | Out-Null
  exit 1
}
