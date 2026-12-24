# Per-contrast count matrices

These files are NOT tracked in git: together they exceed 200 MB and are fully
derived. Regenerate them from the documented inputs with

    python3 revision/scale_b/21_keymaps_all.py
    python3 revision/scale_b/22_patient_identity.py
    python3 revision/scale_b/23_gse212861_patients.py
    python3 revision/scale_b/24_analysis_sets_geo.py
    python3 revision/scale_b/25_export_counts.py

Inputs: the GEO series matrices and raw count files under
/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/<GSE>/raw_data/.
The phenotype files (pheno_*.tsv) and all keymaps ARE tracked, so the sample
composition of every contrast is reproducible from the repository alone.
