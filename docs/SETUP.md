# Setup Guide

## Prerequisites
*   **OS**: Linux (Ubuntu 20.04+ recommended)
*   **Python**: 3.10 or higher
*   **CUDA**: 11.7+ (for GPU acceleration with PyTorch)

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd DeepProstate
    ```

2.  **Create a Virtual Environment**:
    It is highly recommended to use a virtual environment to manage dependencies.
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This will install PyTorch, PyQt6, SimpleITK, and other required libraries.*

4.  **Install the Application**:
    Install the package in editable mode for development:
    ```bash
    pip install -e .
    ```

## Running the Application

To launch DeepProstate, simply run:

```bash
deepprostate
```

Or directly via Python:

```bash
python -m deepprostate
```

## Configuration

Configuration files are located in `deepprostate/shared/config/`:
*   `medical_imaging_config.yaml`: Settings for image processing, thresholds, and UI colors.
*   `ai_models_config.yaml`: Configuration for AI models (paths, types).

## Troubleshooting

*   **CUDA Errors**: Ensure your NVIDIA drivers are up to date and compatible with the installed PyTorch version.
*   **UI Issues**: If the UI looks incorrect, ensure you are not running with a conflicting Qt style/theme environment variable.
