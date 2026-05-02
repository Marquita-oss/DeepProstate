#!/usr/bin/env bash
# Instala PROSIS en Linux creando un acceso directo en el menú de aplicaciones.
# Corre desde el directorio donde extrajiste el tar.gz:
#   tar -xzf PROSIS-linux-x86_64.tar.gz
#   bash linux_install.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR/DeepProstate"
INSTALL_DIR="$HOME/.local/share/prosis"
ICON_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
DESKTOP_DIR="$HOME/.local/share/applications"

if [ ! -d "$APP_DIR" ]; then
    echo "ERROR: No se encontró el directorio DeepProstate."
    echo "Asegúrate de correr este script desde la carpeta donde extrajiste el tar.gz."
    exit 1
fi

echo "Instalando PROSIS..."

# Copiar la aplicación
mkdir -p "$INSTALL_DIR"
cp -r "$APP_DIR"/. "$INSTALL_DIR/"
chmod +x "$INSTALL_DIR/DeepProstate"

# Instalar icono
mkdir -p "$ICON_DIR"
ICON_SRC="$APP_DIR/_internal/deepprostate/resources/image/logo2.png"
if [ -f "$ICON_SRC" ]; then
    cp "$ICON_SRC" "$ICON_DIR/prosis.png"
    echo "  Icono instalado."
else
    echo "  ADVERTENCIA: icono no encontrado, el acceso directo no tendrá icono."
fi

# Crear archivo .desktop
mkdir -p "$DESKTOP_DIR"
cat > "$DESKTOP_DIR/prosis.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=PROSIS
GenericName=Medical Image Analysis
Comment=AI-powered prostate MRI analysis
Exec=$INSTALL_DIR/DeepProstate
Icon=prosis
Terminal=false
Categories=Science;MedicalSoftware;
Keywords=prostate;MRI;segmentation;AI;medical;
StartupNotify=true
EOF

chmod +x "$DESKTOP_DIR/prosis.desktop"

# Actualizar base de datos de iconos y aplicaciones
update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
gtk-update-icon-cache -f "$ICON_DIR/../../.." 2>/dev/null || true

echo ""
echo "PROSIS instalado correctamente."
echo "  Aplicación: $INSTALL_DIR/DeepProstate"
echo "  Acceso directo creado en el menú de aplicaciones."
echo ""
echo "Para ejecutar directamente:"
echo "  $INSTALL_DIR/DeepProstate"
