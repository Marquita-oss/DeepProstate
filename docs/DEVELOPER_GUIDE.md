# Developer Guide

## Development Workflow
0. - **Python**: version 3.11 recommended, for Qt, binary and library compatibility
1.  **Environment**: Always work within the virtual environment (`source venv/bin/activate`).
2.  **Code Style**: Follow PEP 8 guidelines.
3.  **Testing**: Run tests before committing changes:
    ```bash
    python -m unittest discover tests
    ```

## Adding a New Tool

To add a new interaction tool (e.g., an Angle Measurement tool):

1.  **Create the Tool Class**:
    Inherit from `deepprostate.frameworks.infrastructure.ui.tools.tool.Tool`.
    ```python
    from deepprostate.frameworks.infrastructure.ui.tools.tool import Tool

    class AngleTool(Tool):
        def handle_mouse_press(self, event, coords):
            # Implement logic
            return True
        # Implement other methods...
    ```
2.  **Register the Tool**:
    In `deepprostate/frameworks/infrastructure/ui/widgets/image_viewer_2d.py`:
    ```python
    self._tools = {
        # ... existing tools
        'angle': AngleTool(self)
    }
    ```
3.  **Add UI Control**:
    Add a button to the toolbar in `ImageViewer2D` that calls `self.set_tool('angle')`.

## Adding a New AI Model

1.  **Update Configuration**:
    Add the model details to `deepprostate/shared/config/ai_models_config.yaml`.
2.  **Define Analysis Type**:
    Add a new enum member to `deepprostate/core/domain/entities/ai_analysis.py` (`AIAnalysisType`).
3.  **Update UI**:
    Add the new type to `AnalysisTypeSelector` in `deepprostate/frameworks/infrastructure/ui/widgets/components/analysis_type_selector.py`.
4.  **Implement Logic**:
    Update `AIAnalysisOrchestrator` to handle the new analysis type and call the appropriate model inference service.

## Debugging

*   **Logging**: Use the `logging` module. Logs are printed to the console.
*   **Visual Debugging**: You can use `pdb` or an IDE debugger.
*   **Verification Script**: Use `tests/refactoring_verification.py` to check core component integrity.
