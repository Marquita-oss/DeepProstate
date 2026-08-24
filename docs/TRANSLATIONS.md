 Compile Qt translation sources (.ts) → binary (.qm) for all languages.

 Run from the project root:
   bash build/compile_translations.sh

 Requirements:
   lrelease  — from Qt (usually available as: apt install qttools5-dev-tools
                        or: brew install qt)
   pylupdate6 (optional) — to extract new tr() calls from Python source:
                        pip install pyqt6-tools

 Workflow for adding/updating translations:
   1. Wrap new UI strings in the code with  self.tr("English text")

Automatic add, not recommended, as current file has custom headers that get lost: 
   2.0 If using windows and git batch: Activate deep recursive search: `shopt -s globstar`
   2. Run: pylupdate6 deepprostate/**/*.py -ts deepprostate/resources/translations/deepprostate_es.ts

Manually edit the .ts file

   3. Run compile_translations.sh script to compile the .ts → .qm
   4. Restart the app to pick up the new translations

For windows: 
Download release from https://github.com/thurask/Qt-Linguist
Extract and move to some convenient folder (ej user folder or project folder), put the executable in build folder, run compile_translations.sh

