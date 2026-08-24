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
   2.0 If using windows and git batch: Activate deep recursive search: `shopt -s globstar`
   2. Run: pylupdate6 deepprostate/**/*.py -ts deepprostate/resources/translations/deepprostate_es.ts
      (or edit the .ts XML manually for small changes)
   3. Run compile_translations.sh script to compile the .ts → .qm
   4. Restart the app to pick up the new translations


El parser de pylupdate6 analiza el código fuente con una sintaxis más estricta que el propio intérprete de Python. Para evitar que falle, sigue estas 3 reglas:

    Nunca metas self.tr() dentro de un f-string:

        ❌ f"  {self.tr('Texto')}" (causa el fallo de pylupdate6)

        ✅ "  " + self.tr("Texto")

    Usa siempre comillas dobles " dentro de tr():

        ❌ self.tr('Texto')

        ✅ self.tr("Texto")

    Manten los literales limpios y directos: Evita operaciones matemáticas o concatenaciones complejas dentro de los argumentos de self.tr(). Pasa únicamente la cadena de texto base en inglés.