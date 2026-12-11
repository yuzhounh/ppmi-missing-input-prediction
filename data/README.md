# PPMI input files

Register with the [PPMI data portal](https://www.ppmi-info.org/access-data-specimens/download-data)
and accept the PPMI Data Use Agreement (RRID:SCR_006431).

The pipeline uses the curated workbook PPMI_Curated_Data_Cut_Public_20260810.xlsx
and the registered clinical and documentation batch obtained on 29 September 2026.
The complete list of 37 required files, including filenames, byte counts and
content fingerprints for the frozen inputs, is in [input_manifest.csv](../input_manifest.csv).
Use the original files without opening and re-saving them. The curated workbook
is also used to obtain the expanded baseline predictors from sheet 20260810.

Place all listed files directly under the local data/raw/ directory, or set
PPMI_DATA_DIR to the directory containing them. The July 2026 cutoff is applied
by the analysis code. Local participant-level outputs are written to data/derived/.
