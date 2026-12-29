; The Windows installer, for Inno Setup 7. setup\package.ps1 calls it with the version and the folder to pack.
; It installs for one user and needs no administrator: the server keeps its settings, chats and logs in its own folder.
#ifndef Version
  #define Version "0.0.0"
#endif
#ifndef Stage
  #define Stage "stage\balrog4arc"
#endif

[Setup]
AppId={{6E0B7C1B-5D0C-4C53-9E0B-3D7C6F4A2B41}
AppName=balrog4arc
AppVersion={#Version}
AppPublisher=The balrog4arc authors
AppPublisherURL=https://github.com/balrogbob/balrog4arc
VersionInfoVersion={#Version}
VersionInfoCopyright=Copyright (c) 2026 The balrog4arc authors, Apache License 2.0
VersionInfoOriginalFileName=balrog4arc-{#Version}-setup.exe
DefaultDirName={localappdata}\Programs\balrog4arc
DefaultGroupName=balrog4arc
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; A 64-bit installer: all that is in it is 64-bit.
SetupArchitecture=x64
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#Stage}\LICENSE
OutputBaseFilename=balrog4arc-{#Version}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=balrog4arc {#Version}

[Tasks]
Name: desktop; Description: "Make a shortcut on the &desktop"; Flags: unchecked

[Files]
; local-paths.bat, cache and learned are made later and are the user's own: they are not in here, and uninstalling leaves them.
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "{#Stage}\local-paths.example.bat"; DestDir: "{app}"; DestName: "local-paths.bat"; Flags: onlyifdoesntexist uninsneveruninstall

[InstallDelete]
; Engines of an older version, whose names can differ.
Type: files; Name: "{app}\bin\modules\*.dll"
Type: files; Name: "{app}\bin\modules\cpu\*.dll"

[Icons]
Name: "{group}\balrog4arc"; Filename: "{app}\balrog4arc.exe"; WorkingDir: "{app}"
Name: "{group}\Model paths"; Filename: "{sys}\notepad.exe"; Parameters: """{app}\local-paths.bat"""
Name: "{group}\Read me"; Filename: "https://github.com/balrogbob/balrog4arc#readme"
Name: "{userdesktop}\balrog4arc"; Filename: "{app}\balrog4arc.exe"; WorkingDir: "{app}"; Tasks: desktop

[Run]
; The bundled Python writes the folder into local-paths.bat, so that letters outside ASCII are written as cmd reads them.
Filename: "{app}\python\python.exe"; Parameters: "-X utf8 ""{app}\serve\downloads.py"" --folder ""{code:ModelsFolder}\."""; Flags: runhidden; StatusMsg: "Setting the models folder..."; Check: OwnFolder
Filename: "{app}\balrog4arc.exe"; WorkingDir: "{app}"; Description: "Start balrog4arc: its page can download models"; Flags: postinstall nowait skipifsilent

[Code]
var
  Models: TInputDirWizardPage;

procedure InitializeWizard;
begin
  Models := CreateInputDirPage(wpSelectDir, 'Models folder', 'Where should downloaded models be kept?',
    'Models are large: 2 to 90 GB each. Choose a folder on a drive with room, best an SSD. Nothing is downloaded now: you choose the models on the page, tab Downloads.', False, 'models');
  Models.Add('');
  Models.Values[0] := GetPreviousData('Models', '');
end;

procedure CurPageChanged(Page: Integer);
begin
  if (Page = Models.ID) and (Models.Values[0] = '') then Models.Values[0] := ExpandConstant('{app}\models');
end;

procedure RegisterPreviousData(Key: Integer);
begin
  SetPreviousData(Key, 'Models', Models.Values[0]);
end;

function ModelsFolder(Param: String): String;
begin
  Result := RemoveBackslashUnlessRoot(Models.Values[0]);
end;

{ The usual folder needs no line in local-paths.bat. }
function OwnFolder: Boolean;
begin
  Result := (Models.Values[0] <> '') and (CompareText(ModelsFolder(''), ExpandConstant('{app}\models')) <> 0);
end;

{ An Arc A770 or A770M, the only cards the engines are built for. }
function HasArc: Boolean;
var
  Keys: TArrayOfString; I: Integer; Name: String;
begin
  Result := False;
  if RegGetSubkeyNames(HKLM, 'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}', Keys) then
    for I := 0 to GetArrayLength(Keys) - 1 do
      if RegQueryStringValue(HKLM, 'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\' + Keys[I], 'DriverDesc', Name) then
        if (Pos('Arc', Name) > 0) and (Pos('A770', Name) > 0) then Result := True;
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  if not HasArc then
    Result := SuppressibleMsgBox('No Intel Arc A770 or A770M was found. The engines are built for these cards only, and will not run on others yet.' + #13#10#13#10 + 'Install anyway?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
end;
