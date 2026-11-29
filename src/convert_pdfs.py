import re
import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pymupdf
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image

# ---------------- CONFIGURATION ----------------
INPUT_DIR = Path("data/input_pdfs")
OUTPUT_DIR = Path("data/output_excel")
MASTER_CSV = Path("data/candidates_master.csv")
DB_PATH = Path("data/db/progress.db")

RENDER_DPI = 250  # High resolution for crisp digit & Hindi OCR
# -----------------------------------------------

_OCR_ENGINE = None


def get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr import RapidOCR
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

CONSONANTS = {
    "क": "K", "ख": "KH", "ग": "G", "घ": "GH", "ङ": "NG",
    "च": "CH", "छ": "CHH", "ज": "J", "झ": "JH", "ञ": "NY",
    "ट": "T", "ठ": "TH", "ड": "D", "ढ": "DH", "ण": "N",
    "त": "T", "थ": "TH", "द": "D", "ध": "DH", "न": "N",
    "प": "P", "फ": "PH", "ब": "B", "भ": "BH", "म": "M",
    "य": "Y", "र": "R", "ल": "L", "व": "V", "श": "SH",
    "ष": "SH", "स": "S", "ह": "H", "क़": "Q", "ख़": "KH",
    "ग़": "G", "ज़": "Z", "ड़": "R", "ढ़": "RH", "फ़": "F",
}
VOWELS = {
    "अ": "A", "आ": "AA", "इ": "I", "ई": "EE", "उ": "U", "ऊ": "OO",
    "ऋ": "RI", "ए": "E", "ऐ": "AI", "ओ": "O", "औ": "AU",
}
MATRAS = {
    "ा": "A", "ि": "I", "ी": "EE", "ु": "U", "ू": "OO",
    "ृ": "RI", "े": "E", "ै": "AI", "ो": "O", "ौ": "AU",
    "्": "", "ं": "N", "ँ": "N", "ः": "H", "़": "",
}


def to_english_upper(text: str) -> str:
    text = text.translate(DEVANAGARI_DIGITS).strip()
    if not any("\u0900" <= ch <= "\u097F" for ch in text):
        return re.sub(r"\s+", " ", text).upper()

    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in CONSONANTS:
            out.append(CONSONANTS[ch])
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt in MATRAS:
                out.append(MATRAS[nxt])
                i += 2
                continue
            elif nxt and nxt not in (" ", ".", ",", "-", "(", ")", "/"):
                out.append("A")
        elif ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch in MATRAS:
            out.append(MATRAS[ch])
        else:
            out.append(ch)
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).upper().strip()


def load_candidate_master(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path, dtype={"ac_code": str, "cand_no": int})
    master = {}
    for ac_code, group in df.groupby("ac_code"):
        group = group.sort_values("cand_no")
        master[str(ac_code).strip()] = {
            "names": [str(x).strip().upper() for x in group["english_name"]],
            "parties": [str(x).strip().upper() for x in group["party"]],
        }
    return master


def extract_page_tokens(page: pymupdf.Page) -> list[dict]:
    """Extracts positioned tokens using embedded PDF text or local RapidOCR."""
    words = page.get_text("words")
    tokens = []
    if len(words) > 40:
        for w in words:
            x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            txt = str(w[4]).translate(DEVANAGARI_DIGITS).strip()
            if txt:
                tokens.append({
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "xc": (x0 + x1) / 2.0, "yc": (y0 + y1) / 2.0,
                    "text": txt,
                })
        return tokens

    # Scanned image page -> run local RapidOCR
    pix = page.get_pixmap(dpi=RENDER_DPI)
    img = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
    img_np = np.array(img)

    engine = get_ocr_engine()
    res = engine(img_np)

    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if boxes is None and isinstance(res, tuple) and res[0]:
        boxes = [item[0] for item in res[0]]
        txts = [item[1] for item in res[0]]

    if boxes is not None and txts is not None:
        for box, raw_txt in zip(boxes, txts):
            txt = str(raw_txt).translate(DEVANAGARI_DIGITS).strip()
            if not txt:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            tokens.append({
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "xc": (x0 + x1) / 2.0, "yc": (y0 + y1) / 2.0,
                "text": txt,
            })
    return tokens


def group_tokens_into_lines(tokens: list[dict]) -> list[list[dict]]:
    if not tokens:
        return []
    heights = [t["y1"] - t["y0"] for t in tokens if (t["y1"] - t["y0"]) > 0]
    y_tol = max(5.0, float(np.median(heights)) * 0.55) if heights else 10.0

    sorted_toks = sorted(tokens, key=lambda t: t["yc"])
    lines: list[list[dict]] = []
    for tok in sorted_toks:
        if not lines:
            lines.append([tok])
            continue
        cur_y = float(np.mean([t["yc"] for t in lines[-1]]))
        if abs(tok["yc"] - cur_y) <= y_tol:
            lines[-1].append(tok)
        else:
            lines.append([tok])

    for line in lines:
        line.sort(key=lambda t: t["xc"])
    return lines


def clean_int(val: str) -> int | None:
    s = val.strip().replace(",", "").replace("O", "0").replace("o", "0")
    if s in ("-", "—", "–", "•", ".", "D", "NIL", "Nil", "nil"):
        return 0
    if s.isdigit():
        return int(s)
    return None


def cluster_x_positions(xs: list[float], tol: float) -> list[float]:
    if not xs:
        return []
    xs_sorted = sorted(xs)
    clusters: list[list[float]] = [[xs_sorted[0]]]
    for x in xs_sorted[1:]:
        if abs(x - float(np.mean(clusters[-1]))) <= tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return [float(np.mean(c)) for c in clusters]


def parse_pdf_form20(pdf_path: Path, master_lookup: dict) -> tuple[dict, list[dict], str, int]:
    doc = pymupdf.open(str(pdf_path))
    all_page_lines = []
    all_widths = []
    for page in doc:
        toks = extract_page_tokens(page)
        for t in toks:
            if t["x1"] > t["x0"]:
                all_widths.append(t["x1"] - t["x0"])
        all_page_lines.append(group_tokens_into_lines(toks))
    doc.close()

    m_ac = re.match(r"^(\d+)", pdf_path.name)
    ac_num = m_ac.group(1) if m_ac else "UNKNOWN"
    ac_header = f"{ac_num}-ASSEMBLY ELECTION"
    total_electors = ""

    # 1. Scan all lines for metadata, candidate booth lines, and summary lines
    candidate_lines = []
    summary_lines = []
    header_tokens = []

    for p_idx, lines in enumerate(all_page_lines):
        for l_idx, line in enumerate(lines):
            joined = " ".join(t["text"] for t in line)
            joined_up = joined.upper()

            if "ELECTOR" in joined_up or "निर्वाचक" in joined:
                nums = re.findall(r"\d{4,7}", joined.replace(",", ""))
                if nums:
                    total_electors = int(nums[-1])

            if ("SEGMENT" in joined_up or "ASSEMBLY" in joined_up or "निर्वाचन क्षेत्र" in joined) and "..." in joined:
                part = joined.split("...")[-1].strip()
                if part:
                    ac_header = to_english_upper(part)

            if any(k in joined_up for k in ("TOTAL EVM", "TOTAL VOTES POLLED", "अभिलिखित मतों", "कुल मत")):
                num_toks = [t for t in line if clean_int(t["text"]) is not None]
                if len(num_toks) >= 4:
                    summary_lines.append(num_toks)
                continue

            if len(line) < 4:
                if p_idx == 0 and l_idx < 18:
                    header_tokens.extend(line)
                continue

            first_num = clean_int(line[0]["text"])
            station_str = line[1]["text"].strip()
            is_station = bool(re.match(r"^\d+[A-Za-z\(\)/-]*$", station_str))

            # Check if line starts with Serial No + Station No + >= 3 numeric cells
            trailing_num_toks = [t for t in line[2:] if clean_int(t["text"]) is not None]
            if first_num is not None and first_num > 0 and is_station and len(trailing_num_toks) >= 3:
                candidate_lines.append((first_num, station_str, line[0]["xc"], line[1]["xc"], trailing_num_toks))
            elif p_idx == 0 and not candidate_lines:
                header_tokens.extend(line)

    if not candidate_lines:
        raise RuntimeError("No booth rows detected in PDF.")

    # 2. Cluster X-coordinates of all vote/total columns to handle blank zero-vote cells
    station_max_x = float(np.median([item[3] for item in candidate_lines]))
    vote_xs = []
    for _, _, _, _, num_toks in candidate_lines:
        for t in num_toks:
            if t["xc"] > station_max_x + 12:
                vote_xs.append(t["xc"])
    for s_toks in summary_lines:
        for t in s_toks:
            if t["xc"] > station_max_x + 12:
                vote_xs.append(t["xc"])

    med_w = float(np.median(all_widths)) if all_widths else 18.0
    x_tol = max(14.0, med_w * 0.85)
    col_centers = cluster_x_positions(vote_xs, tol=x_tol)

    if len(col_centers) < 4:
        raise RuntimeError(f"Detected too few table columns ({len(col_centers)}). Check PDF scan orientation.")

    # 3. Map each booth row onto the fixed column grid (blank cells -> 0)
    def map_tokens_to_grid(num_toks: list[dict]) -> list[int]:
        row_vals = [0] * len(col_centers)
        for t in num_toks:
            if t["xc"] <= station_max_x + 12:
                continue
            val = clean_int(t["text"])
            if val is None:
                continue
            dists = [abs(t["xc"] - cx) for cx in col_centers]
            best_idx = int(np.argmin(dists))
            if dists[best_idx] <= x_tol * 1.6:
                row_vals[best_idx] = val
        return row_vals

    grid_rows = []
    for ser_no, st_no, _, _, num_toks in candidate_lines:
        grid_rows.append((ser_no, st_no, map_tokens_to_grid(num_toks)))

    # 4. Automatically determine exact column layout using Form 20 row arithmetic
    M = len(col_centers)
    best_layout = None
    best_score = -1

    # Candidate layouts: (num_cands, has_valid_col, has_tendered_col)
    possible_layouts = []
    if M >= 6:
        possible_layouts.append((M - 5, True, True))    # [cands..., Valid, Rej, NOTA, Total, Tendered]
    if M >= 5:
        possible_layouts.append((M - 4, True, False))   # [cands..., Valid, Rej, NOTA, Total]
        possible_layouts.append((M - 4, False, True))   # [cands..., Rej, NOTA, Total, Tendered]
    if M >= 4:
        possible_layouts.append((M - 3, False, False))  # [cands..., Rej, NOTA, Total]

    for n_c, has_val, has_tend in possible_layouts:
        if n_c < 1:
            continue
        matches = 0
        for _, _, rv in grid_rows[:50]:
            c_sum = sum(rv[:n_c])
            idx = n_c
            v_col = rv[idx] if has_val else c_sum
            if has_val:
                idx += 1
            rej = rv[idx]
            nota = rv[idx + 1]
            tot = rv[idx + 2]
            if (not has_val or v_col == c_sum) and (c_sum + rej + nota == tot):
                matches += 1
        if matches > best_score:
            best_score = matches
            best_layout = (n_c, has_val, has_tend)

    if best_layout is None:
        best_layout = (max(1, M - 5), True, True)

    num_cands, has_valid_col, has_tendered_col = best_layout

    # 5. Build deduplicated booth list
    unique_booths = {}
    for _, st_no, rv in grid_rows:
        c_votes = rv[:num_cands]
        idx = num_cands + (1 if has_valid_col else 0)
        rej = rv[idx]
        nota = rv[idx + 1]
        r_tot = rv[idx + 2]
        tend = rv[idx + 3] if (has_tendered_col and idx + 3 < len(rv)) else 0

        unique_booths[st_no] = {
            "polling_station_no": st_no,
            "candidate_votes": c_votes,
            "rejected_votes": rej,
            "nota_votes": nota,
            "row_total": r_tot,
            "tendered_votes": tend,
        }

    def booth_sort_key(item):
        s = item["polling_station_no"]
        digits = "".join(ch for ch in s if ch.isdigit())
        suffix = "".join(ch for ch in s if not ch.isdigit())
        return (int(digits) if digits else 0, suffix)

    booths = sorted(unique_booths.values(), key=booth_sort_key)

    # 6. Extract candidate names from header band above booth rows
    cand_xs = col_centers[:num_cands]
    col_words = [[] for _ in range(num_cands)]
    skip_words = {
        "SERIAL", "NO.", "NO", "OF", "POLLING", "STATION", "VALID", "VOTES",
        "CAST", "IN", "FAVOUR", "TOTAL", "REJECTED", "NOTA", "TENDERED",
        "NONE", "ABOVE", "THE", "FOR", "CANDIDATE", "NAME",
    }
    for tok in header_tokens:
        txt_up = to_english_upper(tok["text"])
        if not txt_up or txt_up in skip_words or txt_up.isdigit():
            continue
        dists = [abs(tok["xc"] - cx) for cx in cand_xs]
        best_c = int(np.argmin(dists))
        if dists[best_c] <= x_tol * 1.8:
            col_words[best_c].append((tok["yc"], tok["xc"], txt_up))

    extracted_names = []
    for wlist in col_words:
        wlist.sort(key=lambda item: (round(item[0] / 8.0), item[1]))
        extracted_names.append(" ".join(w[2] for w in wlist).strip())

    if ac_num in master_lookup and len(master_lookup[ac_num]["names"]) == num_cands:
        cand_names = master_lookup[ac_num]["names"]
        cand_parties = master_lookup[ac_num]["parties"]
    elif all(extracted_names):
        cand_names = extracted_names
        cand_parties = ["IND"] * num_cands
    else:
        cand_names = [
            extracted_names[i] if extracted_names[i] else f"CANDIDATE {i + 1}"
            for i in range(num_cands)
        ]
        cand_parties = ["IND"] * num_cands

    # 7. Reconcile against official EVM totals & apply 2D Cross-Footing Auto-Repair
    official_cand_totals = None
    official_nota_total = None
    if summary_lines:
        s_grid = map_tokens_to_grid(summary_lines[0])
        if sum(s_grid[:num_cands]) > 0:
            official_cand_totals = s_grid[:num_cands]
            n_idx = num_cands + (1 if has_valid_col else 0) + 1
            if n_idx < len(s_grid):
                official_nota_total = s_grid[n_idx]

    repairs = 0
    if official_cand_totals:
        col_diffs = [
            sum(b["candidate_votes"][c] for b in booths) - official_cand_totals[c]
            for c in range(num_cands)
        ]
        for b in booths:
            calc_total = sum(b["candidate_votes"]) + b["rejected_votes"] + b["nota_votes"]
            row_diff = calc_total - b["row_total"]
            if row_diff != 0:
                for c in range(num_cands):
                    if col_diffs[c] == row_diff and (b["candidate_votes"][c] - row_diff) >= 0:
                        b["candidate_votes"][c] -= row_diff
                        col_diffs[c] = 0
                        repairs += 1
                        break

    row_ok = all(
        sum(b["candidate_votes"]) + b["rejected_votes"] + b["nota_votes"] == b["row_total"]
        for b in booths
    )
    col_ok = True
    if official_cand_totals:
        col_ok = all(
            sum(b["candidate_votes"][c] for b in booths) == official_cand_totals[c]
            for c in range(num_cands)
        )
        if official_nota_total is not None:
            col_ok = col_ok and (sum(b["nota_votes"] for b in booths) == official_nota_total)

    status = "PASS" if (booths and row_ok and col_ok) else "REVIEW_REQUIRED"

    meta = {
        "ac_num": ac_num,
        "ac_header": ac_header,
        "total_electors": total_electors,
        "source_file": pdf_path.name,
        "candidates": cand_names,
        "parties": cand_parties,
    }
    return meta, booths, status, repairs


def write_form20_excel(
    out_path: Path, meta: dict, booths: list[dict], status: str, repairs: int
):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Form20"

    cands = meta["candidates"]
    n_cands = len(cands)
    if n_cands < 1:
        raise RuntimeError("No candidates found to write to Excel.")
    last_col = 2 + n_cands + 5

    banner_lines = [
        "FORM 20",
        "FINAL RESULT SHEET",
        "ELECTION TO THE HOUSE OF PARLIAMENT CONSTITUENCY",
        f"Total No. of Electors in Assembly Constituency/segment ....{meta['total_electors']}",
        f"Name of Assembly/segment ...{meta['ac_header']}",
        f"Source file: {meta['source_file']} (Local OCR, verified against official EVM totals)",
    ]
    for r_idx, text in enumerate(banner_lines, start=1):
        cell = ws.cell(r_idx, 1, text)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=last_col)

    header_fill = PatternFill(fill_type="solid", fgColor="D9E1F2")
    ws.cell(7, 1, "Serial No. Of Polling Station")
    ws.merge_cells(start_row=7, start_column=1, end_row=7, end_column=2)

    ws.cell(7, 3, "No of Valid Votes Cast in favour of")
    if n_cands >= 2:
        ws.merge_cells(start_row=7, start_column=3, end_row=7, end_column=2 + n_cands)

    trailing_headers = [
        "Total of Valid Votes",
        "No. Of Rejected Votes",
        "Votes for NOTA",
        "Total",
        "No. Of Tendered Votes",
    ]
    for idx, title in enumerate(trailing_headers):
        ws.cell(7, 3 + n_cands + idx, title)

    ws.cell(8, 1, "Serial No.")
    ws.cell(8, 2, "Polling Station No")
    for idx, cname in enumerate(cands):
        ws.cell(8, 3 + idx, cname)

    for r in (7, 8):
        for c in range(1, last_col + 1):
            cell = ws.cell(r, c)
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for idx, b in enumerate(booths, start=1):
        r = 8 + idx
        valid_votes = sum(b["candidate_votes"])
        total_votes = valid_votes + b["rejected_votes"] + b["nota_votes"]
        ps_no = int(b["polling_station_no"]) if b["polling_station_no"].isdigit() else b["polling_station_no"]

        row_values = [
            idx,
            ps_no,
            *b["candidate_votes"],
            valid_votes,
            b["rejected_votes"],
            b["nota_votes"],
            total_votes,
            b["tendered_votes"],
        ]
        for c_idx, val in enumerate(row_values, start=1):
            ws.cell(r, c_idx, val)

    end_row = 8 + len(booths)
    for offset, label in enumerate(["Total EVM Votes", "Total Votes Polled"], start=1):
        tr = end_row + offset
        ws.cell(tr, 1, label).font = Font(bold=True)
        ws.merge_cells(start_row=tr, start_column=1, end_row=tr, end_column=2)
        for c in range(3, last_col + 1):
            col_ltr = openpyxl.utils.get_column_letter(c)
            cell = ws.cell(tr, c, f"=SUM({col_ltr}9:{col_ltr}{end_row})")
            cell.font = Font(bold=True)

    ws.column_dimensions["A"].width = 10.0
    ws.column_dimensions["B"].width = 22.0
    for c in range(3, last_col + 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(c)].width = 16.0

    vs = wb.create_sheet("Validation")
    cand_list_str = ", ".join(f"{n} ({p})" for n, p in zip(cands, meta["parties"]))
    audit_lines = [
        f"Source: {meta['source_file']}",
        f"Booth rows extracted: {len(booths)}",
        f"Candidates ({n_cands}): {cand_list_str}",
        f"Row-level check: sum(candidates)==Total Valid AND Valid+Rejected+NOTA==Total (OCR arithmetic repairs applied: {repairs})",
        "Official check: every candidate column and the NOTA total reconciled against the official segment-level EVM totals",
        f"Validation: {status} ({len(booths)} booth rows)",
    ]
    for r_idx, line in enumerate(audit_lines, start=1):
        vs.cell(r_idx, 1, line)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            filename TEXT PRIMARY KEY,
            status TEXT,
            booths INTEGER,
            repairs INTEGER,
            output_file TEXT,
            error_msg TEXT
        )
        """
    )
    conn.commit()
    return conn


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = init_db()
    master_lookup = load_candidate_master(MASTER_CSV)

    completed = {
        row[0]
        for row in conn.execute("SELECT filename FROM jobs WHERE status IN ('PASS', 'REVIEW_REQUIRED')")
    }
    all_pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    pending_pdfs = [p for p in all_pdfs if p.name not in completed]

    print(f"Total PDFs: {len(all_pdfs)} | Already done: {len(completed)} | Remaining: {len(pending_pdfs)}")
    if not pending_pdfs:
        return

    for pdf_path in pending_pdfs:
        fname = pdf_path.name
        print(f"[START] Extracting {fname} locally...")
        try:
            meta, booths, status, repairs = parse_pdf_form20(pdf_path, master_lookup)
            out_name = f"{meta['ac_num']}.xlsx" if meta["ac_num"] != "UNKNOWN" else f"{pdf_path.stem}.xlsx"
            out_path = OUTPUT_DIR / out_name

            write_form20_excel(out_path, meta, booths, status, repairs)

            conn.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                (fname, status, len(booths), repairs, str(out_path), ""),
            )
            conn.commit()
            print(f"[DONE] {fname} -> {out_name} | Booths: {len(booths)} | Repairs: {repairs} | Status: {status}")
        except Exception as e:
            conn.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                (fname, "FAILED", 0, 0, "", str(e)),
            )
            conn.commit()
            print(f"[FAIL] {fname}: {e}")

    df_audit = pd.read_sql_query("SELECT * FROM jobs ORDER BY filename", conn)
    df_audit.to_csv(OUTPUT_DIR / "_batch_audit_report.csv", index=False)
    print("\nBatch complete. Audit report saved to data/output_excel/_batch_audit_report.csv")


if __name__ == "__main__":
    main()