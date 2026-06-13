; ============================================================
; PROSIS / DeepProstate — InnoSetup 6.x  (Windows installer)
; Genera:  dist\PROSIS-<Version>-windows-setup.exe
;
; Requiere que PyInstaller haya corrido primero:
;   pyinstaller deepprostate.spec --clean
; El directorio fuente es:  dist\DeepProstate\
; ============================================================

#define MyAppName      "PROSIS"
#define MyAppVersion   "1.4.4"
#define MyAppPublisher "Medical Imaging Lab"
#define MyAppURL       "https://github.com/ronald-marca/PROSIS"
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
OutputBaseFilename=PROSIS-{#MyAppVersion}-windows-setup
; SetupIconFile: Pillow-generated ICOs are not always valid for InnoSetup.
; The app exe itself carries the embedded icon — no need to repeat it here.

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

[Tasks]
Name: "desktopicon";    Description: "Create a &desktop shortcut";      GroupDescription: "Additional icons:"
Name: "startmenuicon";  Description: "Create a &Start Menu shortcut";   GroupDescription: "Additional icons:"; Flags: checkedonce

[Files]
; Copia todo el directorio generado por PyInstaller
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; VCRUNTIME — descargado por el workflow de CI y copiado junto al installer.
; Si no existe (build local) el paso [Run] lo salta con skipifdoesntexist.
Source: "..\dist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall skipifsourcedoesntexist

[Icons]
; InnoSetup extracts the icon directly from the exe — no IconFilename needed.
Name: "{group}\{#MyAppName}";           Filename: "{app}\{#MyAppExeName}"; Tasks: startmenuicon
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}";     Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
; Instala VCRUNTIME silenciosamente si fue incluido en el installer.
; /install /quiet /norestart: no muestra ventana, no reinicia, ya instalado = no-op.
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; \
  StatusMsg: "Installing Visual C++ Runtime..."; \
  Flags: skipifdoesntexist runhidden waituntilterminated

; Ofrece lanzar la aplicacion al terminar la instalacion
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Limpia archivos de datos del usuario al desinstalar (opcional — comentar si no se desea)
; Type: filesandordirs; Name: "{userappdata}\DeepProstate"
