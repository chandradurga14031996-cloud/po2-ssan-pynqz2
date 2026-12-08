# Pre-Submission Publication Checklist (IEEE Journal Submission)

Review and complete every item below before uploading to ScholarOne / IEEE Author Portal or Elsevier Editorial Manager.

---

## 1. Author Metadata & Declarations (Currently Placeholders)
- [ ] **Author Names & Order:** Replace `Authors Placeholder` in [`paper/main.tex`](paper/main.tex) (L34–38) and [`paper/main.docx`](paper/main.docx) (Header).
- [ ] **Affiliations & Corresponding Email:** Replace `Department of Electronics and Computer Engineering (Insert Author Affiliations Here)` and `author@institution.edu`.
- [ ] **ORCID iDs & Author Biographies / Photos:** Prepare ORCID links and short IEEE bios + headshots if targeting an IEEE Transactions / Sensors / JBHI / TBioCAS venue.
- [ ] **CRediT Authorship Contribution Statement** (Conceptualization, Methodology, Software, Hardware/Validation, Writing, Supervision).
- [ ] **Funding / Acknowledgments & Declaration of Competing Interest:** Confirm institutional grant numbers (if any) and no conflict of interest.
- [ ] **Data & Code Availability Statement:** Reference PhysioNet MIT-BIH Arrhythmia Database (publicly available, de-identified human ECG recordings) and the companion repository URL once hosted on GitHub/Zenodo.

---

## 2. Manuscript Deliverables Included in `paper/`
- [x] **Compiled LaTeX PDF (`15 pages`, 2-column IEEE format):** `paper/main.pdf` (`pdflatex`, 0 errors, 0 reference warnings).
- [x] **Editable Microsoft Word Manuscript:** `paper/main.docx` (`356 / 356` native editable OMML equations, `0` LaTeX leak tokens, Roman numeral tables `TABLE I`–`TABLE XIX`).
- [x] **Microsoft Word Verified PDF Export (`15 pages`):** `paper/main_word.pdf` (confirms all 356 OMML equations and inline symbols render visibly; use this rather than third-party `.docx` web previews).
- [x] **LaTeX Source & Bibliography:** `paper/main.tex` and `paper/references.bib` (`[1]`–`[40]` verified IEEE style).
- [x] **Publication Figures (`300 DPI`) & Editable Sources:** `paper/figures/*.png` and PowerPoint sources `paper/Po2_SSAN_IEEE_Editable.pptx`, `paper/Zero_DSP_RTL_IEEE_Editable.pptx`, `paper/PYNQ_Z2_SoC_IEEE_Editable.pptx`.

---

## 3. Journal Upload Package Summary
When submitting to an IEEE journal portal, typically upload:
1. **PDF Manuscript (for initial review):** `paper/main.pdf` (after filling author info and recompiling) OR `paper/main_word.pdf`.
2. **Source Archive (`.zip` for production / final):**
   - `main.tex`
   - `references.bib` (or inline bibliography already present in `main.tex`)
   - `figures/` (`diag1_po2_ssan_architecture.png`, `diag2_rtl_microarch.png`, `diag3_pynqz2_soc.png`, `fig1_training_validation_curves.png`, `fig2_test_confusion_matrix.png`, `fig3_base_paper_comparison.png`, `fig4_roc_curves.png`, `fig5_hardware_breakdown.png`)
   - Separate LaTeX `IEEEtran` or `article` double-column editable `.docx` (`paper/main.docx`) if requested by editorial office.
3. **Cover Letter + Highlights / Ethical Statement:** Public PhysioNet MIT-BIH dataset usage statement (no new human subjects recruitment).
4. **Physical PYNQ-Z2 Artifacts (if requested by reviewers):** Archive containing `rtl/ssan_accelerator_top.v`, `rtl/ssan_layer_params.vh`, `rtl/*.tcl`, `pynq_board/pynq_z2_tester.py`, `export_and_verify_cpu.py`, `run_ablations.py`, and pre-generated verification reports in `rtl/` and `results/`.
