import threading
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigService:
    _instance = None
    _singleton_lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = super(ConfigService, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._logger = logging.getLogger(__name__)
        self._config: Dict[str, Any] = {}
        self._config_path: Optional[Path] = None
        self._lock = threading.RLock()
        self._initialized = True

    def load_config(self, config_path: Path) -> bool:
        """Load configuration from a YAML file."""
        try:
            self._config_path = config_path
            if not config_path.exists():
                self._logger.error(f"Config file not found: {config_path}")
                return False

            with open(config_path, "r") as f:
                loaded = yaml.safe_load(f)

            with self._lock:
                self._config = loaded

            self._logger.info(f"Configuration loaded from {config_path}")
            return True
        except Exception as e:
            self._logger.error(f"Failed to load config: {e}")
            return False

    def load_from_dict(self, config: Dict[str, Any]) -> None:
        """Load configuration from a dictionary."""
        with self._lock:
            self._config = config
        self._logger.info("Configuration loaded from dictionary")

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by key (dot notation supported)."""
        keys = key.split(".")
        with self._lock:
            value = self._config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default

        return value

    def get_confidence_thresholds(self) -> Dict[str, float]:
        """Get confidence grading thresholds."""
        # Default thresholds if not in config
        defaults = {"very_low": 0.3, "low": 0.5, "moderate": 0.7, "high": 0.9}
        return self.get("ai_models.confidence_grading", defaults)

    def get_overlay_colors(self) -> Dict[str, Any]:
        """Get overlay colors for anatomical regions."""
        defaults = {
            "prostate_whole": [0.8, 0.6, 0.4, 0.7],
            "prostate_peripheral_zone": [0.4, 0.8, 0.4, 0.7],
            "prostate_transition_zone": [0.4, 0.4, 0.8, 0.7],
            "suspicious_lesion": [1.0, 0.8, 0.0, 0.7],
            "confirmed_cancer": [1.0, 0.2, 0.2, 0.7],
        }
        return self.get("visualization.overlay_colors", defaults)
