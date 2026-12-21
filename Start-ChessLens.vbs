Option Explicit
Dim fso, shell, scriptDir, pythonwPath, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwPath = fso.BuildPath(scriptDir, ".venv\Scripts\pythonw.exe")

If Not fso.FileExists(pythonwPath) Then
    MsgBox "Could not find .venv\Scripts\pythonw.exe in:" & vbCrLf & scriptDir & vbCrLf & vbCrLf & "Run 'uv sync' first.", vbCritical, "ChessLens"
    WScript.Quit 1
End If

shell.CurrentDirectory = scriptDir
cmd = """" & pythonwPath & """ -m src.main"
shell.Run cmd, 0, False
