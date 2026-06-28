; ============================================================
; MedVisual — InnoSetup 6.x  (Windows installer)
; Genera:  dist\MedVisual-<Version>-windows-setup.exe
;
; Requiere que PyInstaller haya corrido primero:
;   pyinstaller medvisual.spec --clean
; El directorio fuente es:  dist\MedVisual\
; ============================================================

#define MyAppName      "MedVisual"
#define MyAppVersion   "1.5.0"
#define MyAppPublisher "Medical Imaging Lab"
#define MyAppURL       "https://github.com/Marquita-oss/DeepProstate"
#define MyAppExeName   "MedVisual.exe"
#define MySourceDir    "..\dist\MedVisual"
#define MyIconFile     "..\build\icons\deepprostate.ico"

[Setup]
; Identificador único — distinto al de DeepProstate
AppId={{A1C4E8F2-7B3D-4A9E-B456-78901BCDEF12}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}

DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}

OutputDir=..\dist
OutputBaseFilename=MedVisual-{#MyAppVersion}-windows-setup

Compression=zip
SolidCompression=no
WizardStyle=modern

ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
MinVersion=10.0.17763
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon";    Description: "Create a &desktop shortcut";      GroupDescription: "Additional icons:"
Name: "startmenuicon";  Description: "Create a &Start Menu shortcut";   GroupDescription: "Additional icons:"; Flags: checkedonce

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}";           Filename: "{app}\{#MyAppExeName}"; Tasks: startmenuicon
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}";     Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; \
  StatusMsg: "Installing Visual C++ Runtime..."; \
  Flags: skipifdoesntexist runhidden waituntilterminated

Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
