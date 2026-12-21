Option Explicit
Dim fso, shell, scriptDir, pythonwPath, sfPath, lc0Path, weightsPath, setupScript, rc, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwPath = fso.BuildPath(scriptDir, ".venv\Scripts\pythonw.exe")
sfPath = fso.BuildPath(scriptDir, "assets\stockfish\stockfish.exe")
lc0Path = fso.BuildPath(scriptDir, "assets\lc0\lc0.exe")
weightsPath = fso.BuildPath(scriptDir, "assets\lc0\weights.pb.gz")
setupScript = fso.BuildPath(scriptDir, "Setup-ChessLens.ps1")

shell.CurrentDirectory = scriptDir

If (Not fso.FileExists(pythonwPath)) Or (Not fso.FileExists(sfPath)) Or (Not fso.FileExists(lc0Path)) Or (Not fso.FileExists(weightsPath)) Then
    If Not fso.FileExists(setupScript) Then
        MsgBox "Missing Setup-ChessLens.ps1 in:" & vbCrLf & scriptDir, vbCritical, "ChessLens"
        WScript.Quit 1
    End If
    rc = shell.Run("powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & setupScript & """", 1, True)
    If rc <> 0 Then
        MsgBox "ChessLens first-time setup did not finish successfully (exit code " & rc & ").", vbCritical, "ChessLens"
        WScript.Quit rc
    End If
End If

If Not fso.FileExists(pythonwPath) Then
    MsgBox "Could not find .venv\Scripts\pythonw.exe in:" & vbCrLf & scriptDir & vbCrLf & vbCrLf & "Run Setup-ChessLens.ps1 manually.", vbCritical, "ChessLens"
    WScript.Quit 1
End If

cmd = """" & pythonwPath & """ -m src.main"
shell.Run cmd, 0, False
