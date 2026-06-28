# Changelog

All notable changes to DeepProstate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.0] - 2026-06-28

### Added
- **MedVisual brand**: alternative branded executable (`MedVisual`) using `medvisual.png`
  splash screen and `logo2` icon; separate PyInstaller spec, build scripts and
  InnoSetup installer for all three platforms
- **Internationalization (i18n)**: full Spanish/English support via Qt translation
  system; language switcher in UI; `.ts`/`.qm` files for both locales
- **New SVG icon set**: redesigned toolbar and panel icons
- Application brand parameterization — `DeepProstateApplication` now accepts
  `app_name` and `splash_image_path` so the same codebase drives both brands

### Fixed
- **Segmentation brush orientation** (coronal & sagittal views): `modify_mask_at_position`
  and `flood_fill_mask` now index the mask with orientation-aware axes and apply a
  Y-coordinate unflip (`y = nZ − 1 − y`) to match the vertically-flipped display image
- **Overlay flip mismatch**: `_mask_to_qimage` applies `[::-1, :]` flip for coronal and
  sagittal planes so the painted overlay aligns with the displayed slice
- **Quad-view brush cursor offset**: tool cursor is now drawn on the post-`_fit_to_widget`
  scaled pixmap with the correct canvas dimensions, eliminating the position mismatch
  in Quad View
- **Keyboard shortcuts dead code**: `Shift+↑/↓` jump-5-slices branch now executes
  correctly (was shadowed by the plain arrow check); `0` (zoom reset) and `F` (auto-fit)
  keyboard shortcuts now work
- **Patient browser triple display**: selected series UID is preserved across
  `populate_tree` / `clear()` calls via `QTreeWidgetItemIterator` reselection, fixing
  the visual duplication when loading multi-volume files
- **Session persistence reload**: `source_file_path` is stored through the full load
  chain (loader → metadata → patient data dict → JSON session); double-clicking a
  previously saved case in a new session now correctly reloads the file via a new
  `file_reload_requested` signal
- **Multi-sequence NIfTI regression**: reverted accidental single-emit change so all
  volumes in a 4D file are still emitted and shown as separate series
- **DDD layer violations**: moved `segmentation_overlay_service`, `image_rendering_service`
  and `batch_operation_service` from `core/domain` to
  `frameworks/infrastructure/ui/services`; extracted `medical_sequences` constants
  to `core/domain/constants`
- **Tool `draw()` signature**: added `canvas` and `final_pixmap` keyword arguments to
  base `Tool.draw()` and all subclasses so the canvas can pass itself during rendering
- **Window title brand**: main window now reads `QApplication.applicationName()` instead
  of the hardcoded string, keeping title consistent across both branded builds

### Changed
- `pyproject.toml` version bumped to 1.5.0
- `deepprostate.spec` and `build/windows_installer.iss` updated to 1.5.0; installer
  renamed from PROSIS to DeepProstate

## [1.4.4] - 2024-10-28

### Added

- Complete Clean Architecture
- AI-powered prostate segmentation using nnU-Net v2
- Multi-sequence MRI support (T2W, ADC, DWI, High B-Value)
- Quad-view medical image viewer with synchronized cross-hairs
- 3D volume rendering using VTK
- Patient browser with DICOM series organization
- AI analysis panel with multiple analysis types:
  - Prostate gland segmentation
  - Transition Zone (TZ) and Peripheral Zone (PZ) segmentation
  - Clinically Significant Prostate Cancer (csPCa) detection
- Manual editing tools for segmentation refinement
- Quantitative analysis with volume and intensity measurements
- Multi-format support: DICOM, NIfTI, MHA, NRRD
- HIPAA-compliant logging and audit trail
- Clean Architecture implementation
- PyQt6-based modern UI with dark theme support
- Comprehensive error handling and validation
- Resource management for images and icons
- Configuration system for AI models and application settings

### Changed

- Migrated from version-specific naming to clean branding
- Unified logging system across all modules
- Improved performance for image loading and caching

### Fixed

- Performance optimizations for quad view rendering
- Slice interpolation caching issues
- Cross-platform path handling for resources

## [Unreleased]

### Planned

- Batch processing for multiple studies
- Advanced radiomics feature extraction
- Export to DICOM-SEG format
- Integration with PACS systems
- Multi-language support
- Enhanced 3D visualization controls
- PI-RADS scoring assistant
- Report generation in PDF format

---

[1.4.4]: https://github.com/Marquita-oss/DeepProstate/releases/tag/v1.4.4
