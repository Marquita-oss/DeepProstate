"""
LanguageManager — Qt Linguist-based runtime language switching.

How it works
------------
1. Source language in code: English (strings passed to self.tr()).
2. A compiled .qm file is loaded per language (e.g. deepprostate_es.qm).
3. QApplication.installTranslator() activates the translation; Qt automatically
   sends QEvent::LanguageChange to every top-level widget.
4. Each widget overrides changeEvent() and calls retranslateUi() on that event
   to refresh its displayed strings.

English is the fallback: if no translator is installed the source strings
(English) are shown as-is, so English needs no .qm file.

Usage
-----
    # At startup (in application.py):
    from deepprostate.frameworks.infrastructure.i18n import create_language_manager
    lm = create_language_manager(qt_app, translations_dir)
    lm.set_language("es")   # Spanish by default

    # In any widget (e.g. a language selector button):
    from deepprostate.frameworks.infrastructure.i18n import get_language_manager
    get_language_manager().set_language("en")

    # In widgets that need to refresh their strings:
    def changeEvent(self, event):
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslateUi()
        super().changeEvent(event)
"""

import logging
from pathlib import Path
from typing import Optional, Dict

from PyQt6.QtCore import QObject, pyqtSignal, QTranslator, QLibraryInfo
from PyQt6.QtWidgets import QApplication

logger = logging.getLogger(__name__)

# Module-level singleton — created once in application.py and reused everywhere.
_instance: Optional["LanguageManager"] = None


def get_language_manager() -> Optional["LanguageManager"]:
    """Return the global LanguageManager instance (None if not yet created)."""
    return _instance


def create_language_manager(
    app: QApplication, translations_dir: Path
) -> "LanguageManager":
    """Create and register the global LanguageManager singleton."""
    global _instance
    _instance = LanguageManager(app, translations_dir)
    return _instance


class LanguageManager(QObject):
    """Manage application language at runtime using Qt's QTranslator system."""

    language_changed = pyqtSignal(str)  # emits the new language code

    # Supported languages: code → display name
    LANGUAGES: Dict[str, str] = {
        "es": "Español",
        "en": "English",
    }
    DEFAULT = "es"

    def __init__(self, app: QApplication, translations_dir: Path):
        super().__init__()
        self._app = app
        self._translations_dir = Path(translations_dir)
        self._app_translator: Optional[QTranslator] = None
        self._qt_translator: Optional[QTranslator] = None
        self._current: str = ""

    # ── Public API ────────────────────────────────────────────────────────────

    def set_language(self, lang_code: str) -> bool:
        """Switch to *lang_code*.  Returns True on success.

        Switching to English removes the translator so native source strings
        (English) are displayed — no .qm file is required for English.
        Qt broadcasts QEvent::LanguageChange to all widgets automatically.
        """
        if lang_code == self._current:
            return True

        self._remove_translators()

        if lang_code == "en":
            # English = source language, no file needed.
            self._current = "en"
            self.language_changed.emit("en")
            logger.info("Language set to English (source)")
            return True

        # Load application translations
        qm = self._translations_dir / f"deepprostate_{lang_code}.qm"
        if not qm.exists():
            logger.error(f"Translation file not found: {qm}")
            return False

        app_tr = QTranslator(self)
        if not app_tr.load(str(qm)):
            logger.error(f"Failed to load translator from {qm}")
            return False

        self._app.installTranslator(app_tr)
        self._app_translator = app_tr

        # Also load Qt's own translations (dialog buttons, standard widgets)
        qt_tr = QTranslator(self)
        qt_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if qt_tr.load(f"qt_{lang_code}", qt_path):
            self._app.installTranslator(qt_tr)
            self._qt_translator = qt_tr

        self._current = lang_code
        self.language_changed.emit(lang_code)
        logger.info(f"Language set to {lang_code} ({self.LANGUAGES.get(lang_code, '?')})")
        return True

    def current_language(self) -> str:
        """Return the active language code (defaults to 'es' if not set yet)."""
        return self._current or self.DEFAULT

    def available_languages(self) -> Dict[str, str]:
        """Return a copy of the supported language map {code: display_name}."""
        return self.LANGUAGES.copy()

    def display_name(self, lang_code: str) -> str:
        """Human-readable name for a language code."""
        return self.LANGUAGES.get(lang_code, lang_code)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _remove_translators(self) -> None:
        if self._app_translator:
            self._app.removeTranslator(self._app_translator)
            self._app_translator = None
        if self._qt_translator:
            self._app.removeTranslator(self._qt_translator)
            self._qt_translator = None
