# User Guide

## Getting Started

1.  **Launch the Application**: Run `deepprostate` from your terminal.
2.  **Load a Patient**:
    *   Click the **"Open Folder"** icon in the Patient Browser (left panel).
    *   Select a directory containing DICOM files.
    *   The patient list will populate. Double-click a patient to load their images.

## Viewing Images

*   **Navigation**:
    *   **Scroll**: Use the mouse wheel to scroll through slices.
    *   **Pan**: Middle-click and drag to move the image.
    *   **Zoom**: Right-click and drag up/down to zoom in/out.
*   **Window/Level (Brightness/Contrast)**:
    *   **Mouse**: Left-click and drag on the image. Horizontal drag changes Window (Width), vertical drag changes Level (Center).
    *   **Sliders**: Use the sliders at the bottom of the viewer for precise control.
*   **Layouts**:
    *   Use the toolbar buttons to switch between Single View (1x1) and Quad View (2x2).

## Tools

Select tools from the toolbar or context menu:

*   **Window/Level Tool** (Default): Adjust brightness and contrast.
*   **Measurement Tool**:
    *   Click and drag to measure distance.
    *   Measurements are displayed in millimeters.
*   **Segmentation Tool**:
    *   Used for manual editing of masks.
    *   **Draw**: Left-click and drag.
    *   **Erase**: Right-click and drag.
    *   **Brush Size**: Adjust using the slider in the Manual Editing panel.

## AI Analysis

1.  **Select Analysis Type**:
    *   Go to the **AI Analysis** panel (right side).
    *   Choose an analysis type (e.g., "Prostate Gland", "Prostate Zones").
2.  **Select Sequences**:
    *   The system will automatically try to match loaded sequences (T2W, ADC, etc.) to the requirements.
    *   You can manually select sequences from the dropdowns if needed.
3.  **Run Analysis**:
    *   Click **"Run Analysis"**.
    *   The progress bar will show the status.
4.  **View Results**:
    *   Once complete, segmentation masks will be overlaid on the image.
    *   Results (volume, confidence) will be displayed in the Results section.

## Manual Editing

If the AI result needs correction:
1.  Go to the **Manual Editing** panel.
2.  Select the active segmentation layer.
3.  Use the **Segmentation Tool** to add or remove regions.
4.  Click **"Save Changes"** to persist your edits.
