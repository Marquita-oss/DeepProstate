<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE TS>
<TS version="2.1" language="es_ES" sourcelanguage="en_US">

<!-- ═══════════════════════════════════════════════════════════════
     MedicalMainWindow — main window menus, dialogs, tooltips
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>MedicalMainWindow</name>

    <!-- Window title -->
    <message>
        <source>DeepProstate</source>
        <translation>DeepProstate</translation>
    </message>

    <!-- ── File menu ──────────────────────────────────────────── -->
    <message>
        <source>&amp;File</source>
        <translation>&amp;Archivo</translation>
    </message>
    <message>
        <source>Open &amp;Medical Image File(s)...</source>
        <translation>Abrir archivo(s) de &amp;imagen médica...</translation>
    </message>
    <message>
        <source>Open single or multiple medical image files (supports multi-modal studies)</source>
        <translation>Abrir uno o varios archivos de imagen médica (compatible con estudios multimodales)</translation>
    </message>
    <message>
        <source>Open Multi-Modal &amp;Study Directory...</source>
        <translation>Abrir directorio de &amp;estudio multimodal...</translation>
    </message>
    <message>
        <source>Open directory containing multi-modal study (CT, MRI sequences, etc.)</source>
        <translation>Abrir directorio con estudio multimodal (TC, secuencias de RM, etc.)</translation>
    </message>
    <message>
        <source>E&amp;xit</source>
        <translation>&amp;Salir</translation>
    </message>

    <!-- ── Analysis menu ──────────────────────────────────────── -->
    <message>
        <source>&amp;Analysis</source>
        <translation>&amp;Análisis</translation>
    </message>
    <message>
        <source>&amp;Run Full AI Analysis</source>
        <translation>&amp;Ejecutar análisis IA completo</translation>
    </message>

    <!-- ── View menu ──────────────────────────────────────────── -->
    <message>
        <source>&amp;View</source>
        <translation>&amp;Vista</translation>
    </message>
    <message>
        <source>AI &amp;Analysis</source>
        <translation>&amp;Análisis IA</translation>
    </message>
    <message>
        <source>&amp;Manual Editing</source>
        <translation>Edición &amp;manual</translation>
    </message>
    <message>
        <source>&amp;Quantitative Analysis</source>
        <translation>Análisis &amp;cuantitativo</translation>
    </message>
    <message>
        <source>&amp;Image Information</source>
        <translation>&amp;Información de imagen</translation>
    </message>
    <message>
        <source>Show Panel</source>
        <translation>Mostrar panel</translation>
    </message>
    <message>
        <source>&amp;Intensity Histogram (Quad View)</source>
        <translation>&amp;Histograma de intensidad (Vista cuádruple)</translation>
    </message>
    <message>
        <source>Show slice intensity histogram in the Quad View 4th quadrant</source>
        <translation>Mostrar histograma de intensidad del corte en el 4.º cuadrante de la vista cuádruple</translation>
    </message>
    <message>
        <source>&amp;Development View</source>
        <translation>Vista de &amp;desarrollo</translation>
    </message>

    <!-- ── Help menu ──────────────────────────────────────────── -->
    <message>
        <source>&amp;Help</source>
        <translation>A&amp;yuda</translation>
    </message>
    <message>
        <source>&amp;About</source>
        <translation>&amp;Acerca de</translation>
    </message>
    <message>
        <source>About DeepProstate</source>
        <translation>Acerca de DeepProstate</translation>
    </message>

    <!-- ── Close confirmation dialog ─────────────────────────── -->
    <message>
        <source>Active Medical Workflows</source>
        <translation>Flujos de trabajo médicos activos</translation>
    </message>
    <message>
        <source>There are %1 active medical workflows.

Closing now may interrupt medical processes.
Are you sure you want to exit?</source>
        <translation>Hay %1 flujo(s) de trabajo médico(s) activo(s).

Cerrar ahora puede interrumpir procesos médicos.
¿Está seguro de que desea salir?</translation>
    </message>
</context>




<!-- ═══════════════════════════════════════════════════════════════
     CustomMenuBar — window control button tooltips
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>CustomMenuBar</name>
    <message>
        <source>Minimize</source>
        <translation>Minimizar</translation>
    </message>
    <message>
        <source>Maximize</source>
        <translation>Maximizar</translation>
    </message>
    <message>
        <source>Restore</source>
        <translation>Restaurar</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Cerrar</translation>
    </message>
    <message>
        <source>Language / Idioma</source>
        <translation>Idioma / Language</translation>
    </message>
    <message>
        <source>Español</source>
        <translation>Español</translation>
    </message>
    <message>
        <source>English</source>
        <translation>English</translation>
    </message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     PatientTreeWidget — tree column headers and item text
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>PatientTreeWidget</name>
    <message><source>Name</source><translation>Nombre</translation></message>
    <message><source>Date</source><translation>Fecha</translation></message>
    <message><source>Modality/Sequence</source><translation>Modalidad/Secuencia</translation></message>
    <message><source>Description</source><translation>Descripción</translation></message>
    <message><source>%1 Associated Mask(s)</source><translation>%1 máscara(s) asociada(s)</translation></message>
    <message><source>Auto-detected</source><translation>Auto-detectado</translation></message>
    <message><source>MASK</source><translation>MÁSCARA</translation></message>
    <message><source>ℹ️ Info available in Image Information panel</source><translation>ℹ️ Info disponible en el panel de información de imagen</translation></message>
    <message><source>⚡ Load All Series</source><translation>⚡ Cargar todas las series</translation></message>
    <message><source>📁 Load Series</source><translation>📁 Cargar serie</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     PatientBrowserPanel — patient studies panel
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>PatientBrowserPanel</name>
    <message><source>Search &amp; Filters </source><translation>Búsqueda y filtros</translation></message>
    <message><source>Search:</source><translation>Buscar:</translation></message>
    <message><source>Patient name, ID, ...</source><translation>Nombre del paciente, ID, ...</translation></message>
    <message><source>Modality:</source><translation>Modalidad:</translation></message>
    <message><source>All</source><translation>Todos</translation></message>
    <message><source>Filter cases by imaging modality.\nNote: Single cases may contain multiple modalities/sequences\n(e.g., T1, T2, FLAIR, ADC for MRI studies)</source><translation>Filtrar casos por modalidad de imagen.\nNota: Un caso puede contener múltiples modalidades/secuencias\n(por ej. T1, T2, FLAIR, ADC para estudios de RM)</translation></message>
    <message><source> Clear</source><translation> Limpiar</translation></message>
    <message><source>Clear all search and filter criteria</source><translation>Limpiar todos los criterios de búsqueda y filtros</translation></message>
    <message><source> All cases shown</source><translation> Mostrando todos los casos</translation></message>
    <message><source> Cases may contain multiple modalities/sequences\n(e.g., MRI with T1, T2, FLAIR, ADC, DWI)</source><translation> Los casos pueden contener múltiples modalidades/secuencias\n(por ej. RM con T1, T2, FLAIR, ADC, DWI)</translation></message>
    <message><source> Refresh</source><translation> Actualizar</translation></message>
    <message><source>Patient Studies</source><translation>Estudios de pacientes</translation></message>
    <message><source> Clear All</source><translation> Limpiar todo</translation></message>
    <message><source>Clear all loaded cases</source><translation>Limpiar todos los casos cargados</translation></message>
    <message><source> Showing %1 of %2 patients</source><translation> Mostrando %1 de %2 pacientes</translation></message>
    <message><source>Clear All Cases</source><translation>Limpiar todos los casos</translation></message>
    <message><source>Are you sure you want to clear all loaded cases?\nThis will free memory but you'll need to reload cases.</source><translation>¿Está seguro de que desea limpiar todos los casos cargados?\nEsto liberará memoria, pero deberá volver a cargarlos.</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     ImageViewer2D — viewer toolbar and controls
     ═══════════════════════════════════════════════════════════════ -->
<!-- New strings added in complete pass -->
<context>
    <name>ImageViewer2D</name>
    <message>
        <source>Single View</source>
        <translation>Vista simple</translation>
    </message>
    <message>
        <source>Quad View</source>
        <translation>Vista cuádruple</translation>
    </message>
    <message>
        <source>3D View</source>
        <translation>Vista 3D</translation>
    </message>
    <message>
        <source>2D View</source>
        <translation>Vista 2D</translation>
    </message>
    <message>
        <source>Fit</source>
        <translation>Ajustar</translation>
    </message>
    <message>
        <source>Sync Cursors</source>
        <translation>Sincronizar cursores</translation>
    </message>
    <message>
        <source>Enable/Disable synchronized cross-hair cursors</source>
        <translation>Activar/desactivar cursores de cruz sincronizados</translation>
    </message>
    <message>
        <source>W/L:</source>
        <translation>V/N:</translation>
    </message>
    <message>
        <source>None</source>
        <translation>Ninguna</translation>
    </message>
    <message>
        <source>Axial</source>
        <translation>Axial</translation>
    </message>
    <message>
        <source>Sagittal</source>
        <translation>Sagital</translation>
    </message>
    <message>
        <source>Coronal</source>
        <translation>Coronal</translation>
    </message>
    <message>
        <source>Layout:</source>
        <translation>Disposición:</translation>
    </message>
    <message>
        <source>Display:</source>
        <translation>Mostrar:</translation>
    </message>
    <message>
        <source>Slice:</source>
        <translation>Corte:</translation>
    </message>
    <message>
        <source>Plane:</source>
        <translation>Plano:</translation>
    </message>
    <message>
        <source>Zoom:</source>
        <translation>Zoom:</translation>
    </message>
    <message>
        <source>Display: choose which segmentation overlay to show in the viewer.
Use the panel's Edit Target selector to choose what to paint on.</source>
        <translation>Mostrar: elige qué superposición de segmentación se muestra.
Usa el selector "Objetivo de edición" del panel para elegir dónde pintar.</translation>
    </message>
    <message>
        <source>Move mouse over image to see pixel information</source>
        <translation>Mueva el cursor sobre la imagen para ver la información de los píxeles</translation>
    </message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     MedicalMainWindow — sidebar panel names (used in CollapsibleSidebar)
     These strings are WITHOUT ampersand so they match self.tr() calls
     in add_panel() and retranslate_panel_names().
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>MedicalMainWindow</name>
    <message><source>AI Analysis</source><translation>Análisis IA</translation></message>
    <message><source>Manual Editing</source><translation>Edición manual</translation></message>
    <message><source>Quantitative Analysis</source><translation>Análisis cuantitativo</translation></message>
    <message><source>Image Information</source><translation>Información de imagen</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
    File Selection Dialog
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>DialogManager</name>
    <message><source>AI Analysis</source><translation>Análisis IA</translation></message>
    <message><source>Manual Editing</source><translation>Edición manual</translation></message>
    <message><source>Quantitative Analysis</source><translation>Análisis cuantitativo</translation></message>
    <message><source>Image Information</source><translation>Información de imagen</translation></message>
    <message>
        <source>Upload Medical Image</source>
        <translation>Cargar imagen médica</translation>
    </message>
    <message>
        <source>Select the type of load:</source>
        <translation>Seleccione el tipo de carga:</translation>
    </message>
    <message>
        <source>Individual Medical Image File</source>
        <translation>Archivo de imagen médica individual</translation>
    </message>
    <message>
        <source>Select a single medical image file (DICOM, NIfTI, MHA, NRRD...)</source>
        <translation>Seleccione un solo archivo de imagen médica (DICOM, NIfTI, MHA, NRRD...)</translation>
    </message>
    <message>
        <source>Folder with Medical Series</source>
        <translation>Carpeta con serie médica</translation>
    </message>
    <message>
        <source>Select folder containing a medical series</source>
        <translation>Seleccione una carpeta que contenga una serie médica</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>Cancelar</translation>
    </message>    

</context>


<!-- ═══════════════════════════════════════════════════════════════
     AnalysisTypeSelector — AI analysis type cards
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>AnalysisTypeSelector</name>
    <message><source>Prostate Gland</source><translation>Glándula prostática</translation></message>
    <message><source>Complete prostate segmentation</source><translation>Segmentación completa de la próstata</translation></message>
    <message><source>Prostate Zones</source><translation>Zonas de la próstata</translation></message>
    <message><source>Transition &amp; Peripheral zones</source><translation>Zonas de transición y periférica</translation></message>
    <message><source>csPCa Detection</source><translation>Detección de csPCa</translation></message>
    <message><source>Clinically significant cancer</source><translation>Cáncer clínicamente significativo</translation></message>
    <message><source>Req:</source><translation>Req:</translation></message>
</context>

<!-- NOTE: ManualEditingPanel and ImageInformationPanel section names
     (📏 Measurements, 🎨 Segmentation, 👤 Patient Demographics, etc.)
     are already in their respective context blocks above. -->

<!-- ═══════════════════════════════════════════════════════════════
     Common dialog buttons (supplement Qt's own qt_es.qm)
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>QPlatformTheme</name>
    <message>
        <source>OK</source>
        <translation>Aceptar</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>Cancelar</translation>
    </message>
    <message>
        <source>Yes</source>
        <translation>Sí</translation>
    </message>
    <message>
        <source>No</source>
        <translation>No</translation>
    </message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     AIAnalysisPanel
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>AIAnalysisPanel</name>
    <!-- Setup strings -->
    <message><source>AI models not loaded</source><translation>Modelos de IA no cargados</translation></message>
    <message><source>📁 Load AI Models Path</source><translation>📁 Cargar ruta de modelos IA</translation></message>
    <message><source>🚀 Run AI Analysis</source><translation>🚀 Ejecutar análisis IA</translation></message>
    <message><source>AI Analysis Type</source><translation>Tipo de análisis IA</translation></message>
    <!-- Analysis type names and descriptions -->
    <message><source>Prostate Gland Segmentation</source><translation>Segmentación de la glándula prostática</translation></message>
    <message><source>T2W single-label model (DICE: 95%)</source><translation>Modelo T2W de una etiqueta (DICE: 95%)</translation></message>
    <message><source>Single T2W sequence required</source><translation>Se requiere una secuencia T2W</translation></message>
    <message><source>Prostate Zones (TZ/PZ)</source><translation>Zonas prostáticas (TZ/ZP)</translation></message>
    <message><source>T2W dual-label model (DICE: 80%)</source><translation>Modelo T2W de dos etiquetas (DICE: 80%)</translation></message>
    <message><source>csPCa Detection</source><translation>Detección de csPCa</translation></message>
    <message><source>Multi-sequence model (DICE: 75%)</source><translation>Modelo multisecuencia (DICE: 75%)</translation></message>
    <message><source>T2W + ADC + HBV sequences required</source><translation>Se requieren secuencias T2W + ADC + HBV</translation></message>
    <!-- Sequences section -->
    <message><source>Required Image Sequences</source><translation>Secuencias de imagen requeridas</translation></message>
    <message><source>Select an analysis type to see requirements.</source><translation>Seleccione un tipo de análisis para ver los requisitos.</translation></message>
    <message><source>Add Sequence File...</source><translation>Agregar archivo de secuencia...</translation></message>
    <message><source>Remove Selected</source><translation>Eliminar seleccionado</translation></message>
    <!-- Execution section -->
    <message><source>Analysis Execution</source><translation>Ejecución del análisis</translation></message>
    <message><source>Apply post-processing refinement</source><translation>Aplicar refinamiento post-procesamiento</translation></message>
    <message><source>Keep temporary files</source><translation>Conservar archivos temporales</translation></message>
    <message><source>Cancel</source><translation>Cancelar</translation></message>
    <message><source>Ready - Select analysis type and add required sequences</source><translation>Listo - Seleccione tipo de análisis y agregue las secuencias requeridas</translation></message>
    <!-- Runtime status messages -->
    <message><source>Select analysis type</source><translation>Seleccione tipo de análisis</translation></message>
    <message><source>Ready to analyze</source><translation>Listo para analizar</translation></message>
    <message><source>Missing: %1</source><translation>Faltante: %1</translation></message>
    <message><source>🔄 Loading...</source><translation>🔄 Cargando...</translation></message>
    <message><source>Configuring environment and validating AI models...</source><translation>Configurando entorno y validando modelos de IA...</translation></message>
    <message><source>Models loaded - Ready for analysis</source><translation>Modelos cargados - Listo para análisis</translation></message>
    <message><source>Error loading models</source><translation>Error al cargar modelos</translation></message>
    <message><source>No medical image loaded from Patient Studies</source><translation>No hay imagen médica cargada desde Estudios de pacientes</translation></message>
    <message><source>Starting AI analysis...</source><translation>Iniciando análisis IA...</translation></message>
    <message><source>Running analysis...</source><translation>Ejecutando análisis...</translation></message>
    <message><source>Analysis cancelled by user</source><translation>Análisis cancelado por el usuario</translation></message>
    <message><source>Analysis completed in %1s - %2 structures found</source><translation>Análisis completado en %1s - %2 estructuras encontradas</translation></message>
    <message><source>Analysis failed: %1</source><translation>Análisis fallido: %1</translation></message>
    <message><source>No case selected from Patient Studies</source><translation>No hay caso seleccionado en Estudios de pacientes</translation></message>
    <message><source>Current case: %1</source><translation>Caso actual: %1</translation></message>
    <!-- Dialog titles and messages -->
    <message><source>Select AI Models Directory</source><translation>Seleccionar directorio de modelos IA</translation></message>
    <message><source>Environment Setup Warning</source><translation>Advertencia de configuración del entorno</translation></message>
    <message><source>Failed to configure nnUNet environment variables.\nModel loading may fail. Please check the logs for details.</source><translation>No se pudieron configurar las variables de entorno de nnUNet.\nLa carga del modelo puede fallar. Consulte los registros para más detalles.</translation></message>
    <message><source>Models Loaded Successfully</source><translation>Modelos cargados correctamente</translation></message>
    <message><source>Successfully loaded AI models from:\n%1\n\nAvailable models: %2/%3\n\nThe AI Analysis panel is now ready for use.</source><translation>Modelos de IA cargados correctamente desde:\n%1\n\nModelos disponibles: %2/%3\n\nEl panel de Análisis IA está listo para usar.</translation></message>
    <message><source>Invalid Model Directory</source><translation>Directorio de modelos inválido</translation></message>
    <message><source>The selected directory does not contain valid AI models:\n%1\n\nPlease ensure you have downloaded the correct model files from ZENODO and extracted them properly.\n\nExpected structure:\n• Dataset998_PICAI_Prostate/\n• Dataset600_PICAI_PZ_TZ_T2W/\n• Dataset500_PICAI_csPCa/</source><translation>El directorio seleccionado no contiene modelos IA válidos:\n%1\n\nAsegúrese de haber descargado los archivos de modelos correctos de ZENODO y haberlos extraído correctamente.\n\nEstructura esperada:\n• Dataset998_PICAI_Prostate/\n• Dataset600_PICAI_PZ_TZ_T2W/\n• Dataset500_PICAI_csPCa/</translation></message>
    <message><source>Error</source><translation>Error</translation></message>
    <message><source>An error occurred while loading models:\n%1</source><translation>Ocurrió un error al cargar los modelos:\n%1</translation></message>
    <message><source>Select Medical Image Sequence</source><translation>Seleccionar secuencia de imagen médica</translation></message>
    <message><source>Analysis Failed</source><translation>Análisis fallido</translation></message>
    <message><source>The AI analysis could not be completed:\n\n%1</source><translation>El análisis IA no pudo completarse:\n\n%1</translation></message>
    <message><source>No Case Selected</source><translation>Ningún caso seleccionado</translation></message>
    <message><source>Please select and load a case from Patient Studies before running AI analysis.</source><translation>Seleccione y cargue un caso desde Estudios de pacientes antes de ejecutar el análisis IA.</translation></message>
    <message><source>Confirm AI Analysis</source><translation>Confirmar análisis IA</translation></message>
    <message><source>Patient ID:</source><translation>ID del paciente:</translation></message>
    <message><source>Series:</source><translation>Serie:</translation></message>
    <message><source>Analysis Type:</source><translation>Tipo de análisis:</translation></message>
    <message><source>Do you want to proceed with AI analysis for this case?</source><translation>¿Desea proceder con el análisis IA para este caso?</translation></message>
    <message><source>No T2W sequences found in loaded cases</source><translation>No se encontraron secuencias T2W en los casos cargados</translation></message>
    <message><source>Select T2W sequence for analysis:</source><translation>Seleccione secuencia T2W para el análisis:</translation></message>
    <message><source>Error:</source><translation>Error:</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     ImageInformationPanel
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>ImageInformationPanel</name>
    <message><source>👤 Patient Demographics</source><translation>👤 Datos del paciente</translation></message>
    <message><source>Name:</source><translation>Nombre:</translation></message>
    <message><source>ID:</source><translation>ID:</translation></message>
    <message><source>Birth Date:</source><translation>Fecha de nacimiento:</translation></message>
    <message><source>Sex:</source><translation>Sexo:</translation></message>
    <message><source>Age:</source><translation>Edad:</translation></message>
    <message><source>📁 Study Information</source><translation>📁 Información del estudio</translation></message>
    <message><source>Description:</source><translation>Descripción:</translation></message>
    <message><source>Date:</source><translation>Fecha:</translation></message>
    <message><source>Time:</source><translation>Hora:</translation></message>
    <message><source>Study UID:</source><translation>UID del estudio:</translation></message>
    <message><source>Physician:</source><translation>Médico:</translation></message>
    <message><source>📄 Series Information</source><translation>📄 Información de la serie</translation></message>
    <message><source>Number:</source><translation>Número:</translation></message>
    <message><source>Series UID:</source><translation>UID de la serie:</translation></message>
    <message><source>Modality:</source><translation>Modalidad:</translation></message>
    <message><source>Sequence:</source><translation>Secuencia:</translation></message>
    <message><source>Body Part:</source><translation>Parte del cuerpo:</translation></message>
    <message><source>🖼️ Image Properties</source><translation>🖼️ Propiedades de la imagen</translation></message>
    <message><source>Dimensions:</source><translation>Dimensiones:</translation></message>
    <message><source>Spacing:</source><translation>Espaciado:</translation></message>
    <message><source>Slice Thickness:</source><translation>Grosor de corte:</translation></message>
    <message><source>Orientation:</source><translation>Orientación:</translation></message>
    <message><source>Data Type:</source><translation>Tipo de dato:</translation></message>
    <message><source>File Size:</source><translation>Tamaño de archivo:</translation></message>
    <message><source>🏥 DICOM Metadata</source><translation>🏥 Metadatos DICOM</translation></message>
    <message><source>No image loaded</source><translation>Sin imagen cargada</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     VolumeViewer3D
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>VolumeViewer3D</name>
    <message><source>Volume Rendering</source><translation>Renderizado volumétrico</translation></message>
    <message><source>Load Volume Data</source><translation>Cargar datos de volumen</translation></message>
    <message><source>ISO Surface Value</source><translation>Valor de superficie ISO</translation></message>
    <message><source>Rendering Mode</source><translation>Modo de renderizado</translation></message>
    <message><source>Surface Rendering</source><translation>Renderizado de superficie</translation></message>
    <message><source>Ray Cast Rendering</source><translation>Renderizado por trazado de rayos</translation></message>
    <message><source>Options</source><translation>Opciones</translation></message>
    <message><source>Real Time Updates</source><translation>Actualizaciones en tiempo real</translation></message>
    <message><source>Render</source><translation>Renderizar</translation></message>
    <message><source>Visualization</source><translation>Visualización</translation></message>
    <message><source>Show Volume</source><translation>Mostrar volumen</translation></message>
    <message><source>⟳ Camera</source><translation>⟳ Cámara</translation></message>
    <message><source>Clipping Plane</source><translation>Plano de corte</translation></message>
    <message><source>Enable</source><translation>Activar</translation></message>
    <message><source>Axis:</source><translation>Eje:</translation></message>
    <!-- Color schemes -->
    <message><source>Standard Medical</source><translation>Médico estándar</translation></message>
    <message><source>Bone/Tissue</source><translation>Hueso/Tejido</translation></message>
    <message><source>Angiography</source><translation>Angiografía</translation></message>
    <message><source>Rainbow Medical</source><translation>Arcoíris médico</translation></message>
    <message><source>Grayscale Enhanced</source><translation>Escala de grises mejorada</translation></message>
    <message><source>Hot Iron</source><translation>Hierro caliente</translation></message>
    <message><source>PET/CT</source><translation>PET/TC</translation></message>
    <message><source>Prostate Specific</source><translation>Específico de próstata</translation></message>
    <!-- Clip axis -->
    <message><source>Axial (Z)</source><translation>Axial (Z)</translation></message>
    <message><source>Sagittal (X)</source><translation>Sagital (X)</translation></message>
    <message><source>Coronal (Y)</source><translation>Coronal (Y)</translation></message>
    <!-- Errors -->
    <message><source>Failed to load volume data:\n%1</source><translation>Error al cargar datos del volumen:\n%1</translation></message>
    <message><source>Rendering Error</source><translation>Error de renderizado</translation></message>
    <message><source>Failed to render volume:\n%1</source><translation>Error al renderizar el volumen:\n%1</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     QuantitativeAnalysisPanel
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>QuantitativeAnalysisPanel</name>
    <message><source>Quantitative Analysis</source><translation>Análisis cuantitativo</translation></message>
    <message><source>📊 Image Metrics</source><translation>📊 Métricas de imagen</translation></message>
    <message><source>🎯 ROI Analysis</source><translation>🎯 Análisis de ROI</translation></message>
    <message><source>📈 Histograms</source><translation>📈 Histogramas</translation></message>
    <message><source>Segmentation Mask Information</source><translation>Información de máscara de segmentación</translation></message>
    <message><source>No mask selected</source><translation>Sin máscara seleccionada</translation></message>
    <message><source>Slice-by-Slice Analysis</source><translation>Análisis corte por corte</translation></message>
    <message><source>Slice#</source><translation>Corte#</translation></message>
    <message><source>Area (px²)</source><translation>Área (px²)</translation></message>
    <message><source>Mean Intensity</source><translation>Intensidad media</translation></message>
    <message><source>Std Dev</source><translation>Desv. estándar</translation></message>
    <message><source>SNR (dB)</source><translation>SNR (dB)</translation></message>
    <message><source>🔄 Refresh Analysis</source><translation>🔄 Actualizar análisis</translation></message>
    <message><source>💾 Export ROI Data</source><translation>💾 Exportar datos de ROI</translation></message>
    <message><source>Histogram Controls</source><translation>Controles de histograma</translation></message>
    <message><source>Bins:</source><translation>Divisiones:</translation></message>
    <message><source>Show Cumulative</source><translation>Mostrar acumulado</translation></message>
    <message><source>📈 Generate Histogram</source><translation>📈 Generar histograma</translation></message>
    <message><source>Analysis Results</source><translation>Resultados del análisis</translation></message>
    <message><source>Metric</source><translation>Métrica</translation></message>
    <message><source>Value</source><translation>Valor</translation></message>
    <message><source>Unit</source><translation>Unidad</translation></message>
    <message><source>Detailed analysis results will appear here...</source><translation>Los resultados detallados del análisis aparecerán aquí...</translation></message>
    <message><source>💾 Export CSV</source><translation>💾 Exportar CSV</translation></message>
    <message><source>📄 Export PDF</source><translation>📄 Exportar PDF</translation></message>
    <message><source>🗑️ Clear Results</source><translation>🗑️ Limpiar resultados</translation></message>
    <message><source>No mask selected</source><translation>Sin máscara seleccionada</translation></message>
    <message><source>None</source><translation>Ninguna</translation></message>
</context>

<!-- ═══════════════════════════════════════════════════════════════
     ManualEditingPanel
     ═══════════════════════════════════════════════════════════════ -->
<context>
    <name>ManualEditingPanel</name>
    <message><source>🛠️ Manual Editing Tools</source><translation>🛠️ Herramientas de edición manual</translation></message>
    <message><source>📏 Measurements</source><translation>📏 Mediciones</translation></message>
    <message><source>🎨 Segmentation</source><translation>🎨 Segmentación</translation></message>
    <message><source>📏 Distance</source><translation>📏 Distancia</translation></message>
    <message><source>📐 Angle</source><translation>📐 Ángulo</translation></message>
    <message><source>⬛ ROI</source><translation>⬛ ROI</translation></message>
    <message><source>Select a measurement tool above</source><translation>Seleccione una herramienta de medición</translation></message>
    <message><source>Show all slices</source><translation>Mostrar todos los cortes</translation></message>
    <message><source>⬇ Export CSV</source><translation>⬇ Exportar CSV</translation></message>
    <message><source>⏹️ Deactivate All</source><translation>⏹️ Desactivar todo</translation></message>
    <message><source>🗑️ Clear All</source><translation>🗑️ Limpiar todo</translation></message>
    <message><source>✏️ Edit Target</source><translation>✏️ Objetivo de edición</translation></message>
    <message><source>No segmentation loaded</source><translation>Sin segmentación cargada</translation></message>
    <message><source>➕ New Annotation</source><translation>➕ Nueva anotación</translation></message>
    <message><source>Create a new empty mask to draw on from scratch.
An image must be loaded first.</source><translation>Crear una nueva máscara vacía para dibujar desde cero.
Se debe cargar una imagen primero.</translation></message>
    <message><source>🛠️ Editing Tools</source><translation>🛠️ Herramientas de edición</translation></message>
    <message><source>🖌️ Brush</source><translation>🖌️ Pincel</translation></message>
    <message><source>🧽 Eraser</source><translation>🧽 Borrador</translation></message>
    <message><source>🪣 Fill</source><translation>🪣 Relleno</translation></message>
    <message><source>⚙️ Tool Settings</source><translation>⚙️ Configuración de herramienta</translation></message>
    <message><source>Size:</source><translation>Tamaño:</translation></message>
    <message><source>Opacity:</source><translation>Opacidad:</translation></message>
    <message><source>Overlay transparency for the selected segmentation</source><translation>Transparencia de superposición para la segmentación seleccionada</translation></message>
    <message><source>◯ Contour</source><translation>◯ Contorno</translation></message>
    <message><source>Show only the outline of the segmentation.
Toggle off to restore the filled view.</source><translation>Mostrar solo el contorno de la segmentación.
Desactive para restaurar la vista rellena.</translation></message>
    <message><source>🔄 Actions</source><translation>🔄 Acciones</translation></message>
    <message><source>Undo last edit</source><translation>Deshacer última edición</translation></message>
    <message><source>Redo last edit</source><translation>Rehacer última edición</translation></message>
    <message><source>✓ Apply</source><translation>✓ Aplicar</translation></message>
    <message><source>✗ Cancel</source><translation>✗ Cancelar</translation></message>
    <message><source>💾 Save</source><translation>💾 Guardar</translation></message>
    <message><source>Save current segmentation to file</source><translation>Guardar segmentación actual en archivo</translation></message>
    <message><source>📊 Live Info</source><translation>📊 Info en vivo</translation></message>
    <!-- Dynamic instruction labels -->
    <message><source>Click two points to measure distance</source><translation>Haga clic en dos puntos para medir distancia</translation></message>
    <message><source>Click three points to measure angle</source><translation>Haga clic en tres puntos para medir ángulo</translation></message>
    <message><source>Draw a region of interest on the image</source><translation>Dibuje una región de interés en la imagen</translation></message>
    <message><source>Tool active</source><translation>Herramienta activa</translation></message>
    <!-- Dialogs -->
    <message><source>Save Error</source><translation>Error al guardar</translation></message>
    <message><source>Failed to save segmentation:\n%1</source><translation>No se pudo guardar la segmentación:\n%1</translation></message>
    <message><source>Confirm Clear All</source><translation>Confirmar limpiar todo</translation></message>
    <message><source>⚠️ This will permanently delete ALL measurements and segmentation edits.\n\nThis action cannot be undone.\n\nAre you sure you want to continue?</source><translation>⚠️ Esto eliminará PERMANENTEMENTE todas las mediciones y ediciones de segmentación.\n\nEsta acción no se puede deshacer.\n\n¿Está seguro de que desea continuar?</translation></message>
    <message><source>Data Cleared</source><translation>Datos eliminados</translation></message>
    <message><source>✅ All measurements and segmentation edits have been cleared.</source><translation>✅ Todas las mediciones y ediciones de segmentación han sido eliminadas.</translation></message>
    <message><source>Export</source><translation>Exportar</translation></message>
    <message><source>Measurements exported to:\n%1</source><translation>Mediciones exportadas a:\n%1</translation></message>
    <message><source>Export Error</source><translation>Error de exportación</translation></message>
    <message><source>Failed to export measurements:\n%1</source><translation>No se pudieron exportar las mediciones:\n%1</translation></message>
    <!-- Runtime live info labels -->
    <message><source>Vol: %1 cm³</source><translation>Vol: %1 cm³</translation></message>
    <message><source>Voxels: %1</source><translation>Vóxeles: %1</translation></message>
    <message><source>Current</source><translation>Actual</translation></message>
    <!-- Toggle segmentation visibility/color -->
    <message><source>Toggle segmentation visibility</source><translation>Alternar visibilidad de segmentación</translation></message>
    <message><source>Change segmentation color</source><translation>Cambiar color de segmentación</translation></message>
</context>

</TS>
