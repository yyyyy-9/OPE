function Select-OpeRuntime($Candidates, [string]$PreferencePath) {
  $taskChecker = ${function:Test-OpePython}
  $taskRuntimeRoot = $taskRoot
  $taskPickerLog = {param($stage) try { [IO.File]::AppendAllText((Join-Path $env:TEMP 'ope-launcher.log'),([DateTime]::Now.ToString('s') + ' [' + $PID + '] ' + $stage + "`r`n")) } catch { }}
  Add-Type -AssemblyName System.Windows.Forms
  Add-Type -AssemblyName System.Drawing
  $taskForm = New-Object System.Windows.Forms.Form
  $taskForm.Text = 'Optical Path Explorer - Python 运行环境'
  $taskForm.ClientSize = New-Object System.Drawing.Size(710,310)
  $taskForm.StartPosition = 'CenterScreen'
  $taskForm.FormBorderStyle = 'FixedDialog'
  $taskForm.MaximizeBox = $false
  $taskForm.MinimizeBox = $false
  $taskForm.Font = New-Object System.Drawing.Font('Microsoft YaHei UI',9)
  $taskTitle = New-Object System.Windows.Forms.Label
  $taskTitle.Text = '选择用于本次计算的 python.exe'
  $taskTitle.Location = New-Object System.Drawing.Point(18,16)
  $taskTitle.AutoSize = $true
  $taskForm.Controls.Add($taskTitle)
  $taskChoice = New-Object System.Windows.Forms.ComboBox
  $taskChoice.Location = New-Object System.Drawing.Point(18,45)
  $taskChoice.Size = New-Object System.Drawing.Size(578,28)
  $taskChoice.DropDownWidth = 780
  foreach ($taskCandidate in $Candidates) { if ($taskCandidate) { [void]$taskChoice.Items.Add([string]$taskCandidate) } }
  if ($taskChoice.Items.Count -gt 0) { $taskChoice.SelectedIndex = 0 }
  $taskForm.Controls.Add($taskChoice)
  $taskBrowse = New-Object System.Windows.Forms.Button
  $taskBrowse.Text = '浏览…'
  $taskBrowse.Location = New-Object System.Drawing.Point(610,44)
  $taskBrowse.Size = New-Object System.Drawing.Size(80,29)
  $taskForm.Controls.Add($taskBrowse)
  $taskOutput = New-Object System.Windows.Forms.TextBox
  $taskOutput.Location = New-Object System.Drawing.Point(18,86)
  $taskOutput.Size = New-Object System.Drawing.Size(672,128)
  $taskOutput.Multiline = $true
  $taskOutput.ReadOnly = $true
  $taskOutput.ScrollBars = 'Vertical'
  $taskOutput.Text = '将检查 Python、NumPy、SciPy，以及 Torch 的 CPU 梯度计算。'
  $taskForm.Controls.Add($taskOutput)
  $taskRemember = New-Object System.Windows.Forms.CheckBox
  $taskRemember.Text = '记住所选 Python，下次启动自动填入'
  $taskRemember.Location = New-Object System.Drawing.Point(18,226)
  $taskRemember.Size = New-Object System.Drawing.Size(410,24)
  $taskRemember.Checked = $true
  $taskForm.Controls.Add($taskRemember)
  $taskCheck = New-Object System.Windows.Forms.Button
  $taskCheck.Text = '检查环境'
  $taskCheck.Location = New-Object System.Drawing.Point(392,266)
  $taskCheck.Size = New-Object System.Drawing.Size(92,29)
  $taskStart = New-Object System.Windows.Forms.Button
  $taskStart.Text = '启动'
  $taskStart.Location = New-Object System.Drawing.Point(496,266)
  $taskStart.Size = New-Object System.Drawing.Size(92,29)
  $taskStart.Enabled = $false
  $taskCancel = New-Object System.Windows.Forms.Button
  $taskCancel.Text = '取消'
  $taskCancel.Location = New-Object System.Drawing.Point(600,266)
  $taskCancel.Size = New-Object System.Drawing.Size(90,29)
  $taskCancel.DialogResult = [System.Windows.Forms.DialogResult]::Cancel
  $taskForm.Controls.AddRange(@($taskCheck,$taskStart,$taskCancel))
  $taskForm.CancelButton = $taskCancel
  $taskSelectionState = @{Result=$null; Accepted=$false}
  $taskCheckAction = {
    $taskStart.Enabled = $false
    $taskCheck.Enabled = $false
    $taskForm.UseWaitCursor = $true
    $taskOutput.Text = '正在检查，请稍候…'
    $taskForm.Refresh()
    & $taskPickerLog 'probe started on chooser'
    try {
      $taskSelectionState.Result = & $taskChecker -Executable $taskChoice.Text -Capabilities -Root $taskRuntimeRoot
      $taskResult = $taskSelectionState.Result
      & $taskPickerLog ('probe finished: ' + $taskResult.ok)
      if ($taskResult.ok) {
        $taskD = $taskResult.details
        $taskLines = @('Python: ' + ($taskD.python_version -join '.'), 'NumPy: ' + $taskD.numpy + '    SciPy: ' + $taskD.scipy)
        if ($taskD.torch.available) { $taskLines += 'Torch: ' + $taskD.torch.version + ' (CPU / float64 梯度检查通过)' }
        else { $taskLines += @('Torch 不可用：' + $taskD.torch.error, '基础追迹与默认免 PyTorch 波前补偿（direct-newton / direct-fermat / bidirectional）均可用；仅自动微分 L-BFGS 优化需要含 Torch 的环境。') }
        $taskOutput.Text = $taskLines -join "`r`n"
        $taskStart.Enabled = $true
      } else { $taskOutput.Text = '此环境无法启动软件：' + "`r`n" + $taskResult.error }
    } finally { $taskCheck.Enabled = $true; $taskForm.UseWaitCursor = $false }
  }.GetNewClosure()
  $taskChoice.Add_TextChanged({ $taskStart.Enabled=$false; $taskSelectionState.Result=$null }.GetNewClosure())
  $taskCheck.Add_Click($taskCheckAction)
  $taskBrowse.Add_Click({
    $taskDialog = New-Object System.Windows.Forms.OpenFileDialog
    $taskDialog.Title = '选择 Python 解释器'
    $taskDialog.Filter = 'Python (python.exe)|python.exe|Executable (*.exe)|*.exe'
    if ($taskDialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $taskChoice.Text=$taskDialog.FileName; & $taskCheckAction }
    $taskDialog.Dispose()
  }.GetNewClosure())
  $taskStart.Add_Click({
    if (-not $taskSelectionState.Result.ok) { return }
    if ($taskRemember.Checked) {
      [IO.Directory]::CreateDirectory((Split-Path -Parent $PreferencePath)) | Out-Null
      $taskPreference = @{python=$taskSelectionState.Result.python} | ConvertTo-Json -Compress
      [IO.File]::WriteAllText($PreferencePath,$taskPreference,(New-Object System.Text.UTF8Encoding))
    }
    $taskSelectionState.Accepted=$true
    $taskForm.Close()
  }.GetNewClosure())
  $taskForm.Add_Shown({ & $taskPickerLog 'chooser shown'; if ($taskChoice.Text) { & $taskCheckAction } }.GetNewClosure())
  & $taskPickerLog 'show dialog'
  [void]$taskForm.ShowDialog()
  $taskForm.Dispose()
  if ($taskSelectionState.Accepted) { return $taskSelectionState.Result }
  return $null
}
