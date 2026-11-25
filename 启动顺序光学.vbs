Option Explicit
Dim fso, shell, folder, script
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
script = fso.BuildPath(folder, "start-workbench.ps1")
If Not fso.FileExists(script) Then
  MsgBox "Extract the complete folder first.", 16, "Sequential Optics"
  WScript.Quit 2
End If
shell.Run """" & shell.ExpandEnvironmentStrings("%SystemRoot%") & "\System32\WindowsPowerShell\v1.0\powershell.exe"" -NoProfile -STA -ExecutionPolicy Bypass -File """ & script & """", 1, False
