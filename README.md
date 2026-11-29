# Election Booth Analysis — Form 20 PDF to Excel

Automated pipeline to extract booth-wise polling data from Election Commission of India (ECI) **Form 20 (Final Result Sheet)** PDFs into audited Excel workbooks (`Form20` and `Validation` sheets) using **PaddleOCR-VL** and **PyMuPDF**.

## Key Features
- **Hybrid Extraction Engine:** Direct text extraction fast-path for digital PDFs, paired with batched **PaddleOCR-VL** inference and adaptive DPI fallback for scanned sheets.
- **2D Vote Reconciliation:** Cross-checks candidate vote sums against Valid Votes, Rejected Votes, NOTA, Total Votes, and bottom-page printed EVM/Grand totals to auto-correct single-digit OCR slips and column shifts.
- **Structured Audit Output:** Generates a formatted `.xlsx` workbook with a clean `Form20` results sheet and a row-by-row `Validation` diagnostic sheet.
- **Clean Folder Routing:** Automatically reads source PDFs from `form20_ocr/input/` and writes Excel outputs and page caches to `form20_ocr/output/`.

### How It Works
- **Dual-Path Extraction:** Uses a fast **PyMuPDF** text parser for digital PDFs and automatically switches to batched **PaddleOCR-VL** vision-language OCR for scanned pages.
- **Adaptive DPI Fallback:** Re-renders low-confidence or misaligned scanned pages at fallback DPI settings (e.g., `175` → `140` DPI) and caches page-level OCR outputs to speed up re-runs.
- **2D Vote Reconciliation & Auto-Correction:** Verifies every polling booth row horizontally (Candidate Votes = Valid Votes; Valid + Rejected + NOTA = Total Votes) and vertically against printed page/EVM/Grand totals, automatically repairing single-digit OCR misreads and column shifts.
- **Audit-Ready Excel Output:** Exports a two-sheet `.xlsx` workbook per PDF:
  - **`Form20`**: Structured, booth-by-booth vote counts ready for downstream analysis.
  - **`Validation`**: Row-level audit log flagging reconciled fixes, mismatches, and confidence status.
- **Pipeline Versions:** Includes both `form20_to_excel_v1.py` (baseline extractor) and `form20_to_excel_v2.py` (optimized pipeline with 2D validation, auto-fix heuristics, and automatic `input/` → `output/` routing).

## Project Structure
```text
election-booth-analysis/
├── form20_ocr/
│   ├── input/                  # Place input Form 20 PDFs here
│   ├── output/                 # Generated .xlsx workbooks and page caches
│   ├── form20_to_excel_v1.py   # Baseline extraction pipeline
│   └── form20_to_excel_v2.py   # Optimized pipeline with 2D validation & auto-fix
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/meetdd/election-booth-analysis.git](https://github.com/meetdd/election-booth-analysis.git)
   cd election-booth-analysis
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install PaddlePaddle and dependencies:**
   ```powershell
   # For CPU:
   pip install paddlepaddle
   # For NVIDIA GPU (CUDA 12.6):
   # pip install paddlepaddle-gpu==3.2.1 -i [https://www.paddlepaddle.org.cn/packages/stable/cu126/](https://www.paddlepaddle.org.cn/packages/stable/cu126/)

   pip install -r requirements.txt
   ```

## Usage

Place your Form 20 PDF inside `form20_ocr/input/`, then run:

```powershell
cd form20_ocr
python form20_to_excel_v2.py "16Hin.pdf" --dpi 175 --fallback-dpis "140"
```

The resulting Excel file (`16Hin.xlsx`) will be saved inside `form20_ocr/output/`.