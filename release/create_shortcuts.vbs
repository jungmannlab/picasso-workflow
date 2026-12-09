' Create the picasso-workflow Start Menu + Desktop shortcuts.
'
' Invoked by post_install.bat to CREATE the shortcuts via
'   cscript //nologo create_shortcuts.vbs "<prefix>"
' and by pre_uninstall.bat to REMOVE them again at uninstall via
'   cscript //nologo create_shortcuts.vbs "<prefix>" remove
'
' VBScript (cscript) is used INSTEAD OF PowerShell because managed / enterprise
' Windows frequently blocks PowerShell script execution via Group Policy
' (ExecutionPolicy Restricted/AllSigned or Constrained Language Mode). A machine
' ExecutionPolicy set by GPO OVERRIDES the -ExecutionPolicy Bypass flag, so the
' old `powershell -File create_shortcuts.ps1` silently ran nothing -- no shortcut
' and no log. cscript is not subject to the PowerShell execution policy and ships
' on every Windows, so it runs where PowerShell is locked down. Shortcuts are
' best-effort: errors are logged and swallowed (exit 0) so a hiccup never fails
' an otherwise-working install (the app still runs via its VBScript launcher).
'
' The shortcut targets `wscript <prefix>\picasso-workflow-launcher.vbs` (written
' by post_install.bat), which sets PYTHONNOUSERSITE=1 and starts the GUI hidden.

Option Explicit

Dim sh, fso, prefix, logPath, manifestPath, allUsersProfile, isAllUsers
Dim vbsPath, iconPath, menuDir, deskDir

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

If WScript.Arguments.Count > 0 Then
    prefix = WScript.Arguments(0)
Else
    prefix = sh.ExpandEnvironmentStrings("%PREFIX%")
End If

logPath = fso.BuildPath(prefix, "shortcut-install.log")
' Manifest of the .lnk files we create, one absolute path per line. The
' shortcuts live OUTSIDE the install prefix (Desktop / Start Menu), so the
' uninstaller's `RMDir /r <prefix>` never touches them -- "remove" mode below
' reads this manifest to delete exactly the shortcuts we made (and no others).
' Recorded here, with SpecialFolders' authoritative paths, so a redirected
' Desktop (OneDrive / roaming profile) is captured correctly. Truncated at the
' start of each create run so a re-install doesn't accumulate stale entries.
manifestPath = fso.BuildPath(prefix, "installed-shortcuts.txt")

' Uninstall mode: a second argument "remove" means delete the shortcuts we
' recorded and exit, creating nothing (and WITHOUT truncating the manifest
' first -- we need to read it). pre_uninstall.bat calls us this way. The delete
' happens here, in VBScript reading the manifest with the SAME TextStream that
' wrote it, rather than a cmd `for /f`+`del` loop: cmd reads text in the console
' OEM code page while we wrote it in the system ANSI page, so a non-ASCII path
' (an accented user name, a redirected Desktop) would round-trip wrong and the
' stale shortcut would survive. Staying in VBScript avoids that mismatch.
If WScript.Arguments.Count > 1 Then
    If LCase(WScript.Arguments(1)) = "remove" Then
        RemoveShortcuts
        WScript.Quit 0
    End If
End If

On Error Resume Next
fso.CreateTextFile(manifestPath, True).Close
On Error GoTo 0
WriteLog "create_shortcuts started (Prefix=" & prefix & ")"

On Error Resume Next

vbsPath = fso.BuildPath(prefix, "picasso-workflow-launcher.vbs")
iconPath = fso.BuildPath( _
    prefix, "Lib\site-packages\picasso_workflow\picasso-workflow.ico")

' An all-users install lives under %ALLUSERSPROFILE% (e.g. C:\ProgramData);
' write the COMMON (all-users) menu/desktop so every account sees it. A per-user
' install writes that user's own folders.
allUsersProfile = sh.ExpandEnvironmentStrings("%ALLUSERSPROFILE%")
isAllUsers = (InStr(1, prefix, allUsersProfile, vbTextCompare) = 1)
If isAllUsers Then
    menuDir = sh.SpecialFolders("AllUsersPrograms")
    deskDir = sh.SpecialFolders("AllUsersDesktop")
Else
    menuDir = sh.SpecialFolders("Programs")
    deskDir = sh.SpecialFolders("Desktop")
End If

MakeShortcut menuDir
MakeShortcut deskDir

WriteLog "shortcuts done"
WScript.Quit 0


Sub MakeShortcut(dir)
    Dim lnkPath, lnk
    If Len(dir) = 0 Then
        WriteLog "skip: empty shortcut folder"
        Exit Sub
    End If
    lnkPath = fso.BuildPath(dir, "picasso-workflow.lnk")
    Set lnk = sh.CreateShortcut(lnkPath)
    lnk.TargetPath = "wscript.exe"
    ' Quote the .vbs path so a space in the install dir is handled.
    lnk.Arguments = """" & vbsPath & """"
    lnk.WorkingDirectory = prefix
    If fso.FileExists(iconPath) Then lnk.IconLocation = iconPath & ",0"
    lnk.Save
    If Err.Number <> 0 Then
        WriteLog "ERROR creating " & lnkPath & ": " & Err.Description
        Err.Clear
    Else
        WriteLog "created " & lnkPath
        RecordShortcut lnkPath
    End If
End Sub


' Append a created shortcut's absolute path to the uninstall manifest.
Sub RecordShortcut(lnkPath)
    Dim f
    On Error Resume Next
    ' 8 = ForAppending, create if absent.
    Set f = fso.OpenTextFile(manifestPath, 8, True)
    f.WriteLine lnkPath
    f.Close
    On Error GoTo 0
End Sub


' Delete every shortcut listed in the manifest (uninstall path). Best-effort:
' a missing manifest or an already-gone shortcut is not an error.
Sub RemoveShortcuts()
    Dim f, lnkPath
    On Error Resume Next
    WriteLog "create_shortcuts remove (Prefix=" & prefix & ")"
    If Not fso.FileExists(manifestPath) Then
        WriteLog "no manifest to remove"
        Exit Sub
    End If
    ' 1 = ForReading, same ANSI TextStream RecordShortcut wrote with.
    Set f = fso.OpenTextFile(manifestPath, 1, False)
    Do Until f.AtEndOfStream
        lnkPath = Trim(f.ReadLine)
        If Len(lnkPath) > 0 Then
            If fso.FileExists(lnkPath) Then
                fso.DeleteFile lnkPath, True   ' True = force (read-only too)
                WriteLog "removed " & lnkPath
            End If
        End If
    Loop
    f.Close
    On Error GoTo 0
End Sub


Sub WriteLog(message)
    Dim f
    On Error Resume Next
    ' 8 = ForAppending, create if absent.
    Set f = fso.OpenTextFile(logPath, 8, True)
    f.WriteLine Now & "  " & message
    f.Close
    On Error GoTo 0
End Sub
