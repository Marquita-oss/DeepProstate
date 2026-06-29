; ============================================================
; DeepProstate — InnoSetup 6.x  (Windows installer)
; Genera:  dist\DeepProstate-<Version>-windows-setup.exe
;
; Requiere que PyInstaller haya corrido primero:
;   pyinstaller deepprostate.spec --clean
; El directorio fuente es:  dist\DeepProstate\
; ============================================================

#define MyAppName      "DeepProstate"
#define MyAppVersion   "1.5.0"
#define MyAppPublisher "Medical Imaging Lab"
#define MyAppURL       "https://github.com/Marquita-oss/DeepProstate"
#define MyAppExeName   "DeepProstate.exe"
#define MySourceDir    "..\dist\DeepProstate"
#define MyIconFile     "..\build\icons\deepprostate.ico"

[Setup]
; Identificador único — NO reusar en otros proyectos
AppId={{B7D3F2A1-9C4E-4B8D-A123-56789ABCDEF0}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}

; Directorio de instalación por defecto
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}

; Salida
OutputDir=..\dist
OutputBaseFilename=DeepProstate-{#MyAppVersion}-windows-setup

; Compresion
Compression=zip
SolidCompression=no

; Apariencia
WizardStyle=modern

; Solo 64 bits (torch, vtk y nnUNet no tienen soporte 32-bit)
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible

; Windows 10+ requerido
MinVersion=10.0.17763

; Solicitar permisos de administrador solo si instala en Program Files
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon";    Description: "Create a &desktop shortcut";      GroupDescription: "Additional icons:"
Name: "startmenuicon";  Description: "Create a &Start Menu shortcut";   GroupDescription: "Additional icons:"; Flags: checkedonce

[Files]
; Copia todo el directorio generado por PyInstaller
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; VCRUNTIME — descargado por el workflow de CI y copiado junto al installer.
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

[UninstallDelete]
; Type: filesandordirs; Name: "{userappdata}\DeepProstate"
