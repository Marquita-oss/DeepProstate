#!/usr/bin/env python3
"""
Create DeepProstate application icons from logo2.svg.

Generates:
  build/icons/deepprostate.ico   – Windows (16/32/48/64/128/256 px)
  build/icons/deepprostate.icns  – macOS   (iconutil on macOS, skipped on Linux)
  build/icons/deepprostate.png   – Linux / fallback (512x512)
  deepprostate/resources/image/logo2.png  – copy for Linux .desktop file

Requirements:
  pip install Pillow
  inkscape OR imagemagick (convert) must be available in PATH

Usage:
  python build/create_icons.py
"""

import subprocess
import sys
import shutil
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow not found. Run: pip install Pillow")

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
SVG_PATH = PROJECT_ROOT / "deepprostate" / "resources" / "image" / "logo2.svg"
ICONS_DIR = SCRIPT_DIR / "icons"
ICONS_DIR.mkdir(exist_ok=True)


# SVG → PNG conversion
def _inkscape(svg: Path, png: Path, size: int) -> bool:
    """Try inkscape 1.x CLI."""
    exe = shutil.which("inkscape") or "/snap/bin/inkscape"
    cmd = [
        exe,
        "--export-type=png",
        f"--export-width={size}",
        f"--export-height={size}",
        f"--export-filename={png}",
        str(svg),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        return r.returncode == 0 and png.exists()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _imagemagick(svg: Path, png: Path, size: int) -> bool:
    """Fallback: ImageMagick. Tries 'magick' (v7, Windows) then 'convert' (v6, Linux)."""
    for exe in filter(None, [shutil.which("magick"), shutil.which("convert")]):
        # ImageMagick 7: magick <src> <dst>
        # ImageMagick 6: convert -background none -resize NxN <src> <dst>
        if "magick" in Path(exe).name:
            cmd = [exe, "-background", "none", "-resize", f"{size}x{size}", str(svg), str(png)]
        else:
            cmd = [exe, "-background", "none", "-resize", f"{size}x{size}", str(svg), str(png)]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=60)
            if r.returncode == 0 and png.exists():
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return False


def svg_to_png(svg: Path, png: Path, size: int) -> bool:
    if _inkscape(svg, png, size):
        return True
    if _imagemagick(svg, png, size):
        return True
    return False


# ICO (Windows)
def create_ico(base_png: Path, ico_path: Path) -> None:
    img = Image.open(base_png).convert("RGBA")
    # Pillow ICO: pass sizes= so it auto-resizes the source into each size layer
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"  Created: {ico_path}  ({ico_path.stat().st_size // 1024} KB)")


# ICNS (macOS)
def create_icns_macos(base_png: Path, icns_path: Path) -> None:
    """Use macOS iconutil to produce a proper .icns file."""
    iconset_dir = ICONS_DIR / "DeepProstate.iconset"
    iconset_dir.mkdir(exist_ok=True)

    img = Image.open(base_png).convert("RGBA")
    entries = {
        "icon_16x16.png": 16,
        "icon_16x16@2x.png": 32,
        "icon_32x32.png": 32,
        "icon_32x32@2x.png": 64,
        "icon_64x64.png": 64,
        "icon_64x64@2x.png": 128,
        "icon_128x128.png": 128,
        "icon_128x128@2x.png": 256,
        "icon_256x256.png": 256,
        "icon_256x256@2x.png": 512,
        "icon_512x512.png": 512,
    }
    for name, px in entries.items():
        img.resize((px, px), Image.LANCZOS).save(iconset_dir / name)

    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(icns_path)],
        check=True,
    )
    print(f"  Created: {icns_path}")


def create_icns_linux(base_png: Path, icns_path: Path) -> None:
    """
    Placeholder on non-macOS systems.
    The .icns is only needed when building on macOS.
    A best-effort attempt with ImageMagick is made; if it fails the file
    is simply not created (the spec falls back to no icon on macOS builds
    performed outside macOS, which is fine – build on macOS to get .icns).
    """
    exe = shutil.which("convert")
    if exe:
        r = subprocess.run([exe, str(base_png), str(icns_path)], capture_output=True)
        if r.returncode == 0:
            print(f"  Created (basic): {icns_path}")
            return
    print("  SKIP: .icns requires macOS iconutil -> build on macOS for proper ICNS")


def main() -> None:
    print("DeepProstate icon generator")
    print(f"  Source SVG : {SVG_PATH}")

    if not SVG_PATH.exists():
        sys.exit(f"ERROR: SVG not found: {SVG_PATH}")

    # If pre-built icons already exist (committed to repo), skip regeneration.
    # This lets CI runners (Windows) use the committed icons when neither
    # inkscape nor imagemagick is available.
    base_png = ICONS_DIR / "deepprostate_512.png"
    ico_path = ICONS_DIR / "deepprostate.ico"
    if base_png.exists() and ico_path.exists():
        print(f"  Pre-built icons found in {ICONS_DIR} — skipping regeneration.")
        print(f"  (Delete build/icons/ and re-run to force regeneration.)")
        print("\nExisting icons:")
        for f in sorted(ICONS_DIR.iterdir()):
            if f.is_file():
                print(f"  {f.name:40s}  {f.stat().st_size // 1024:>5} KB")
        return

    # 1. High-res PNG base (512x512)
    print(f"\n[1/3] SVG -> PNG 512x512 ...")
    if not svg_to_png(SVG_PATH, base_png, 512):
        sys.exit("ERROR: SVG conversion failed. Install inkscape or imagemagick.")
    print(f"  Created: {base_png}")

    # Also place a 512-px PNG inside resources so Linux .desktop files can use it
    logo_png = PROJECT_ROOT / "deepprostate" / "resources" / "image" / "logo2.png"
    Image.open(base_png).save(logo_png)
    print(f"  Copied  : {logo_png}")

    # 2. Windows ICO
    print("\n[2/3] Creating Windows ICO ...")
    create_ico(base_png, ICONS_DIR / "deepprostate.ico")

    # 3. macOS ICNS
    print("\n[3/3] Creating macOS ICNS ...")
    icns_path = ICONS_DIR / "deepprostate.icns"
    if sys.platform == "darwin":
        create_icns_macos(base_png, icns_path)
    else:
        create_icns_linux(base_png, icns_path)

    print("\nIcons in build/icons/:")
    for f in sorted(ICONS_DIR.iterdir()):
        if f.is_file():
            print(f"  {f.name:40s}  {f.stat().st_size // 1024:>5} KB")


if __name__ == "__main__":
    main()
