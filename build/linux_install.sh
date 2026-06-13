#!/usr/bin/env bash
# Instala PROSIS en Linux creando un acceso directo en el menú de aplicaciones.
# Uso:
#   tar -xzf PROSIS-linux-x86_64.tar.gz
#   bash linux_install.sh
set -euo pipefail

# ── Instalar dependencias del sistema requeridas por Qt6/XCB ─────────────────
install_xcb_deps() {
    echo "Verificando dependencias del sistema para Qt6..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get install -y --no-install-recommends \
            libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
            libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
            libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
            libxkbcommon-x11-0 libxkbcommon0 \
            libgl1 libegl1 libdbus-1-3 2>/dev/null && \
            echo "  Dependencias instaladas (apt)." || \
            echo "  ADVERTENCIA: no se pudieron instalar algunas dependencias."
    elif command -v pacman &>/dev/null; then
        sudo pacman -S --needed --noconfirm \
            xcb-util-cursor xcb-util-icccm xcb-util-image \
            xcb-util-keysyms xcb-util-renderutil xcb-util-wm \
            libxkbcommon-x11 libxkbcommon \
            libgl mesa 2>/dev/null && \
            echo "  Dependencias instaladas (pacman)." || \
            echo "  ADVERTENCIA: no se pudieron instalar algunas dependencias."
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y \
            xcb-util-cursor xcb-util-icccm xcb-util-image \
            xcb-util-keysyms xcb-util-renderutil xcb-util-wm \
            libxkbcommon-x11 mesa-libGL 2>/dev/null && \
            echo "  Dependencias instaladas (dnf)." || \
            echo "  ADVERTENCIA: no se pudieron instalar algunas dependencias."
    else
        echo "  ADVERTENCIA: gestor de paquetes no reconocido."
        echo "  Instala manualmente: libxcb-cursor, libxcb-icccm, libxcb-image,"
        echo "  libxcb-keysyms, libxkbcommon-x11, libGL."
    fi
}

install_xcb_deps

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
