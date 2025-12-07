# DeepProstate Architecture

## Overview
DeepProstate is a desktop application for prostate cancer analysis using AI, built with Python and PyQt6. It follows **Clean Architecture** principles to ensure separation of concerns, testability, and maintainability.

## Architectural Layers

The application is structured into three main layers:

### 1. Domain Layer (`deepprostate/core/domain`)
This is the core of the application, containing business logic and entities independent of any framework or UI.

*   **Entities**: Core business objects (e.g., `MedicalImage`, `MedicalSegmentation`, `AIAnalysisRequest`).
*   **Services**: Domain logic that operates on entities (e.g., `ImageRenderingService`, `SegmentationConversionService`).
*   **Value Objects**: Immutable objects describing characteristics (e.g., `ValidationResult`).

### 2. Use Cases Layer (`deepprostate/use_cases`)
This layer orchestrates the flow of data to and from the entities, implementing specific application actions.

*   **Application Services**: High-level services that coordinate domain services (e.g., `AIAnalysisOrchestrator`, `AISegmentationService`).
*   **Interfaces**: Abstract base classes defining contracts for infrastructure components.

### 3. Infrastructure Layer (`deepprostate/frameworks/infrastructure`)
This layer contains details of the implementation, such as UI, file storage, and external libraries.

*   **UI**: PyQt6 widgets and windows (`ui/widgets`, `ui/main_window.py`).
*   **Data**: Repositories and data loaders (`storage/dicom_repository.py`).
*   **Coordination**: Adapters and handlers for external formats (`coordination/dicom_loader.py`).
*   **DI**: Dependency Injection container (`di/medical_service_container.py`).

## Key Design Patterns

### Dependency Injection
We use a centralized container (`MedicalServiceContainer`) to manage dependencies. This allows for easy swapping of implementations and simplifies testing.

### Strategy Pattern (Tools)
The `ImageViewer2D` uses the Strategy Pattern for user interactions.
*   **Interface**: `Tool` (abstract base class).
*   **Implementations**: `MeasurementTool`, `SegmentationTool`, `WindowLevelTool`.
*   **Benefit**: New tools can be added without modifying the viewer logic.

### Observer Pattern (Signals)
PyQt signals and slots are used extensively for communication between components, ensuring loose coupling (e.g., `CanvasManager` notifying `ImageViewer2D` of changes).

## Recent Refactoring (God Object Decomposition)

To improve maintainability, several large classes were decomposed:

*   **`ImageViewer2D`**:
    *   Rendering logic moved to `MedicalImageCanvas`.
    *   Canvas management moved to `CanvasManager`.
    *   Overlay management moved to `OverlayManager`.
    *   Interaction logic moved to `Tool` classes.
*   **`AIAnalysisPanel`**:
    *   Result display moved to `ResultVisualizer`.
    *   Input selection moved to `SequenceInputList`.
    *   Analysis type selection moved to `AnalysisTypeSelector`.

## Directory Structure
```
deepprostate/
├── core/
│   └── domain/          # Entities, Services
├── use_cases/           # Application Logic
├── frameworks/
│   └── infrastructure/  # UI, Storage, DI
├── resources/           # Icons, Images
└── shared/              # Config, Constants
```
