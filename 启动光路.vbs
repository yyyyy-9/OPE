Option Explicit
Dim fso, shell, folder, script, command
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
script = fso.BuildPath(folder, "start-workbench.ps1")
If Not fso.FileExists(script) Then
  MsgBox "start-workbench.ps1 is missing. Extract the complete folder first.", 16, "Optical Path Explorer"
  WScript.Quit 2
End If
command = """" & shell.ExpandEnvironmentStrings("%SystemRoot%") & "\System32\WindowsPowerShell\v1.0\powershell.exe"" -NoProfile -STA -ExecutionPolicy Bypass -File """ & script & """"
shell.Run command, 1, False
