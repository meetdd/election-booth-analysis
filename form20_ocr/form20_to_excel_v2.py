"""
ECI Form 20 PDF -> Audited & 2D Cross-Checked Excel Converter (PaddleOCR-VL)
- Automatically resolves bare input PDF names against input/ and saves all outputs in output/.
- Fast-path for digital PDFs with selectable text; PaddleOCR-VL for scanned pages.
- Optimized primary render at 175 DPI with whitespace auto-cropping & batched VLM inference.
- Smart single-step DPI fallback (140 DPI) only when VLM loops or >=3 CHECK rows occur.
- Writes 2 Excel sheets matching reference format: Form20, Validation.
"""

import argparse
import os
import re
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ==============================================================================
# 1. NUMBER & TEXT UTILITIES
# ==============================================================================
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SUMMARY_KEYWORDS = [
    "total", "grand", "postal", "evm", "votes polled", "polling station",
    "कुल", "योग", "महायोग", "सकल", "डाक", "पोस्टल", "ईवीएम", "ई.वी.एम",
]
POSTAL_KEYWORDS = ["postal", "डाक", "पोस्टल"]
HEADER_KEYWORDS = [
    "serial", "polling", "station", "candidate", "valid", "rejected", "nota",
    "tendered", "votes", "cast", "favour", "sl.", "sr.", "no.",
    "क्रमांक", "मतदान", "केन्द्र", "अभ्यर्थी", "वैध", "अस्वीकृत", "नोटा",
    "प्रदत्त", "निविदत्त", "मतों", "संख्या", "पक्ष",
]


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.translate(DEVANAGARI_DIGITS)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def trim_trailing_empty(row: List[str]) -> List[str]:
    out = [clean_text(c) for c in row]
    while out and out[-1] == "":
        out.pop()
    return out


def parse_int(val: str) -> Optional[int]:
    """Parse OCR integer string, normalizing Devanagari digits & common OCR typos."""
    s = clean_text(val)
    if not s or s in {"-", "--", "---", "—", "–", "nil", "Nil", "NIL", "o", "O"}:
        return 0
    s_clean = s.replace(",", "").replace(" ", "")
    s_clean = s_clean.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    if re.fullmatch(r"\d+", s_clean):
        return int(s_clean)
    m2 = re.fullmatch(r"[\(\[\.\s]*(\d+)[\)\]\.\s]*", s_clean)
    if m2:
        return int(m2.group(1))
    return None


def levenshtein(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


# ==============================================================================
# 2. HTML / MARKDOWN TABLE PARSER (supports rowspan & colspan)
# ==============================================================================
class HTMLTableExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._curr_table: List[List[Tuple[str, int, int]]] = []
        self._curr_row: List[Tuple[str, int, int]] = []
        self._curr_cell_text: List[str] = []
        self._curr_rowspan = 1
        self._curr_colspan = 1

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attr_dict = dict(attrs)
        if tag == "table":
            self._in_table = True
            self._curr_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._curr_row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._curr_cell_text = []
            try:
                self._curr_rowspan = max(1, int(attr_dict.get("rowspan", 1)))
            except ValueError:
                self._curr_rowspan = 1
            try:
                self._curr_colspan = max(1, int(attr_dict.get("colspan", 1)))
            except ValueError:
                self._curr_colspan = 1
        elif tag == "br" and self._in_cell:
            self._curr_cell_text.append(" ")

    def handle_data(self, data):
        if self._in_cell:
            self._curr_cell_text.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._in_cell:
            txt = clean_text("".join(self._curr_cell_text))
            self._curr_row.append((txt, self._curr_rowspan, self._curr_colspan))
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if self._curr_row:
                self._curr_table.append(self._curr_row)
            self._in_row = False
        elif tag == "table" and self._in_table:
            if self._curr_table:
                self.tables.append(self._expand_spans(self._curr_table))
            self._in_table = False

    @staticmethod
    def _expand_spans(raw_rows: List[List[Tuple[str, int, int]]]) -> List[List[str]]:
        grid: List[List[Optional[str]]] = []
        for r_idx, row in enumerate(raw_rows):
            while len(grid) <= r_idx:
                grid.append([])
            c_idx = 0
            for text, rspan, cspan in row:
                while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                    c_idx += 1
                for dr in range(rspan):
                    while len(grid) <= r_idx + dr:
                        grid.append([])
                    while len(grid[r_idx + dr]) < c_idx + cspan:
                        grid[r_idx + dr].append(None)
                    for dc in range(cspan):
                        grid[r_idx + dr][c_idx + dc] = text
                c_idx += cspan
        return [[(cell if cell is not None else "") for cell in r] for r in grid]


def extract_tables_from_markdown(md_text: str) -> List[List[List[str]]]:
    parser = HTMLTableExtractor()
    parser.feed(md_text)
    if parser.tables:
        return parser.tables

    tables: List[List[List[str]]] = []
    curr: List[List[str]] = []
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [clean_text(c) for c in s.strip("|").split("|")]
            if all(re.fullmatch(r"[-:\s]*", c) for c in cells):
                continue
            curr.append(cells)
        else:
            if curr:
                tables.append(curr)
                curr = []
    if curr:
        tables.append(curr)
    return tables


# ==============================================================================
# 3. ROW CLASSIFICATION, HEADER DETECTION & SMART COLUMN ALIGNMENT
# ==============================================================================
def is_summary_row(cells: List[str]) -> bool:
    row = trim_trailing_empty(cells)
    if not row:
        return False
    joined_left = " ".join(row[:3]).lower()
    joined_all = " ".join(row).lower()
    num_hits = sum(1 for c in row[1:] if c != "" and parse_int(c) is not None)
    if any(k in joined_left for k in SUMMARY_KEYWORDS) and num_hits >= 4:
        return True
    if any(
        k in joined_all
        for k in ("grand total", "total evm", "total votes polled", "कुल योग", "महायोग", "डाक मतपत्र")
    ) and num_hits >= 4:
        return True
    return False


def is_postal_row(cells: List[str]) -> bool:
    joined = " ".join(cells[:4]).lower()
    return any(k in joined for k in POSTAL_KEYWORDS)


def is_header_or_number_row(cells: List[str]) -> bool:
    row = trim_trailing_empty(cells)
    non_empty = [c for c in row if c]
    if not non_empty:
        return True
    joined = " ".join(non_empty).lower()
    num_count = sum(1 for c in row if c != "" and parse_int(c) is not None)
    if num_count < max(3, len(row) // 3):
        return True
    if any(k in joined for k in HEADER_KEYWORDS) and not is_summary_row(row):
        return True
    ints = [parse_int(c) for c in non_empty]
    if all(x is not None for x in ints) and len(ints) >= 5:
        diffs = [ints[i + 1] - ints[i] for i in range(len(ints) - 1)]
        if diffs.count(1) >= len(ints) - 3 and ints[0] in (1, 2):
            return True
    return False


def is_booth_label(s: str) -> bool:
    s = clean_text(s)
    if not s:
        return False
    if any(k in s.lower() for k in SUMMARY_KEYWORDS):
        return False
    return bool(re.fullmatch(r"\d{1,4}\s*([A-Za-zअ-ह]|[\(\/\-][A-Za-z0-9अ-ह]+[\)]?)?", s))


def check_row_math(vals: List[int], num_cands: int) -> Tuple[int, int]:
    cands = vals[:num_cands]
    valid, rej, nota, tot, _ = vals[num_cands : num_cands + 5]
    return sum(cands) - valid, (valid + rej + nota) - tot


def smart_align_nums(nums: List[int], num_cands: int) -> Tuple[List[int], Optional[str]]:
    expected = num_cands + 5
    if len(nums) == expected:
        return list(nums), None

    if len(nums) == expected - 1:
        cand_app = list(nums) + [0]
        if check_row_math(cand_app, num_cands) == (0, 0):
            return cand_app, "ALIGN_APPEND_TENDERED_0"
        for pos, label in [(num_cands + 1, "ALIGN_INSERT_REJ_0"), (num_cands + 2, "ALIGN_INSERT_NOTA_0")]:
            cand_ins = list(nums[:pos]) + [0] + list(nums[pos:])
            if check_row_math(cand_ins, num_cands) == (0, 0):
                return cand_ins, label
        if len(nums) >= 6:
            valid, rej, nota, tot, tend = nums[-5], nums[-4], nums[-3], nums[-2], nums[-1]
            if valid + rej + nota == tot:
                missing_cand = valid - sum(nums[:-5])
                if missing_cand >= 0:
                    cand_ins = list(nums[:-5]) + [missing_cand, valid, rej, nota, tot, tend]
                    return cand_ins, "ALIGN_INSERT_MISSING_CAND"
        return cand_app, "ALIGN_PAD_END_0"

    if len(nums) == expected + 1:
        matches = []
        for k in range(len(nums)):
            cand = nums[:k] + nums[k + 1 :]
            if check_row_math(cand, num_cands) == (0, 0):
                matches.append((cand, f"ALIGN_DROP_COL_{k}"))
        for k in range(len(nums) - 1):
            merged_val = int(f"{nums[k]}{nums[k + 1]}")
            cand = nums[:k] + [merged_val] + nums[k + 2 :]
            if check_row_math(cand, num_cands) == (0, 0):
                matches.append((cand, f"ALIGN_MERGE_COLS_{k}_{k + 1}"))
        if matches:
            return matches[0]

    if len(nums) > expected:
        for v in range(num_cands, len(nums) - 3):
            valid, rej, nota, tot = nums[v], nums[v + 1], nums[v + 2], nums[v + 3]
            tend = nums[v + 4] if v + 4 < len(nums) else 0
            if valid + rej + nota == tot:
                left = nums[:v]
                if len(left) == num_cands and sum(left) == valid:
                    return left + [valid, rej, nota, tot, tend], f"ALIGN_TAIL_ANCHOR_V{v}"
                if len(left) == num_cands + 1:
                    for k in range(len(left)):
                        sub = left[:k] + left[k + 1 :]
                        if sum(sub) == valid:
                            return sub + [valid, rej, nota, tot, tend], f"ALIGN_TAIL_DROP_{k}"
        return nums[:num_cands] + nums[-5:], "ALIGN_TRUNCATE_FALLBACK"

    padded = list(nums) + [0] * (expected - len(nums))
    return padded, "ALIGN_PAD_SHORT"


def extract_candidate_headers(tables: List[List[List[str]]], num_cands: int) -> List[str]:
    default_names = [f"Candidate_{i + 1}" for i in range(num_cands)]
    if not tables:
        return default_names
    for table in tables[:2]:
        for raw_row in table[:6]:
            cleaned = trim_trailing_empty(raw_row)
            if len(cleaned) >= num_cands + 3:
                for start_col in (2, 1):
                    if start_col + num_cands > len(cleaned):
                        continue
                    slice_c = cleaned[start_col : start_col + num_cands]
                    non_num = [x for x in slice_c if x and parse_int(x) is None and len(x) >= 2]
                    if len(set(non_num)) >= max(2, num_cands // 2) and len(set(slice_c)) >= max(3, num_cands // 2):
                        return [x if x else f"Candidate_{i + 1}" for i, x in enumerate(slice_c)]
    return default_names


def infer_num_candidates(tables_all: List[List[List[str]]]) -> int:
    widths = []
    candidate_rows_nums: List[List[int]] = []

    for table in tables_all:
        for raw_row in table:
            row = trim_trailing_empty(raw_row)
            if not row or is_header_or_number_row(row):
                continue
            if is_summary_row(row):
                num_vals = []
                seen = False
                for c in row:
                    p = parse_int(c) if c != "" else None
                    if not seen and p is None:
                        continue
                    seen = True
                    num_vals.append(0 if p is None else p)
                if len(num_vals) >= 6:
                    widths.append(len(num_vals))
                    candidate_rows_nums.append(num_vals)
                continue

            booth_id = row[0]
            num_cells = row[1:]
            if not is_booth_label(booth_id) and len(row) > 2 and is_booth_label(row[1]):
                booth_id = row[1]
                num_cells = row[2:]
            if is_booth_label(booth_id):
                nums = [0 if parse_int(c) is None else parse_int(c) for c in num_cells]
                if len(nums) >= 6:
                    widths.append(len(nums))
                    candidate_rows_nums.append(nums)

    if not widths:
        return 12

    modal_w = Counter(widths).most_common(1)[0][0]
    best_guess = max(1, modal_w - 5)
    best_hits = -1
    for cand_guess in range(max(1, modal_w - 7), modal_w - 2):
        hits = 0
        for nums in candidate_rows_nums:
            test_nums = list(nums)
            if len(test_nums) == cand_guess + 6 and is_booth_label(str(test_nums[0])):
                test_nums = test_nums[1:]
            aligned, _ = smart_align_nums(test_nums, cand_guess)
            if len(aligned) == cand_guess + 5 and check_row_math(aligned, cand_guess) == (0, 0):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_guess = cand_guess
    return best_guess


def parse_page_markdown(
    md_text: str, page_num: int, num_cands: int
) -> Tuple[List[Dict], List[Dict], List[Tuple]]:
    tables = extract_tables_from_markdown(md_text)
    booth_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    align_fixes: List[Tuple] = []

    for table in tables:
        for raw_row in table:
            row = trim_trailing_empty(raw_row)
            if not row:
                continue

            if is_summary_row(row):
                label_parts = []
                num_vals = []
                seen_first_num = False
                for c in row:
                    p = parse_int(c) if c != "" else None
                    if not seen_first_num and p is None:
                        if c:
                            label_parts.append(c)
                    else:
                        seen_first_num = True
                        num_vals.append(0 if p is None else p)
                if len(num_vals) >= num_cands + 3:
                    aligned, note = smart_align_nums(num_vals, num_cands)
                    summary_rows.append({
                        "page": page_num,
                        "label": " ".join(label_parts) or "Total",
                        "is_postal": is_postal_row(row),
                        "vals": aligned,
                        "align_note": note,
                        "raw_cells": row,
                    })
                continue

            if is_header_or_number_row(row):
                continue

            booth_id = row[0]
            num_cells = row[1:]
            if not is_booth_label(booth_id) and len(row) > 2 and is_booth_label(row[1]):
                booth_id = row[1]
                num_cells = row[2:]
            if not is_booth_label(booth_id):
                continue

            parsed_nums = [parse_int(c) if c != "" else 0 for c in num_cells]
            if sum(1 for x in parsed_nums if x is not None) < num_cands + 2:
                continue
            nums = [0 if x is None else x for x in parsed_nums]

            if len(nums) in (num_cands + 6, num_cands + 5) and is_booth_label(num_cells[0]):
                cand_sub, _ = smart_align_nums(nums[1:], num_cands)
                if check_row_math(cand_sub, num_cands) == (0, 0):
                    booth_id = num_cells[0]
                    nums = nums[1:]

            aligned, align_note = smart_align_nums(nums, num_cands)
            if align_note:
                align_fixes.append((
                    page_num, booth_id, "ROW_ALIGNMENT",
                    f"len={len(nums)}", f"len={len(aligned)}", align_note,
                    "Auto-aligned columns using horizontal math",
                ))
            booth_rows.append({
                "page": page_num,
                "booth": booth_id,
                "vals": aligned,
                "align_note": align_note,
            })

    return booth_rows, summary_rows, align_fixes


def detect_vlm_repetition_loop(booth_rows: List[Dict], num_cands: int) -> bool:
    if len(booth_rows) < 4:
        return False
    sigs = [tuple(r["vals"][: min(5, num_cands)] + [r["vals"][num_cands]]) for r in booth_rows]
    for i in range(len(sigs) - 2):
        if sigs[i] == sigs[i + 1] == sigs[i + 2] and sum(sigs[i]) > 0:
            return True
    if Counter(sigs).most_common(1)[0][1] >= 4:
        return True
    return False


# ==============================================================================
# 4. BOTTOM-OF-LAST-PAGE PRINTED TOTAL SELECTOR
# ==============================================================================
def select_printed_totals(
    all_summary_rows: List[Dict], booth_rows: List[Dict], num_cands: int, total_pages: int
) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict]]:
    if not all_summary_rows or not booth_rows:
        return None, None, None

    TOT = num_cands + 3
    booth_tot_sum = sum(r["vals"][TOT] for r in booth_rows)

    last_page_rows = [s for s in all_summary_rows if s["page"] == total_pages]
    if not last_page_rows:
        last_page_rows = [s for s in all_summary_rows if s["page"] >= total_pages - 1]
    if not last_page_rows:
        last_page_rows = all_summary_rows[-3:]

    postal_row = None
    non_postal = []
    for s in last_page_rows:
        if s["is_postal"]:
            postal_row = s
        else:
            non_postal.append(s)

    if not non_postal:
        return None, postal_row, None

    if total_pages > 1 and booth_tot_sum > 0:
        big_totals = [s for s in non_postal if s["vals"][TOT] >= 0.4 * booth_tot_sum]
        if big_totals:
            non_postal = big_totals

    non_postal_sorted = sorted(non_postal, key=lambda s: abs(s["vals"][TOT] - booth_tot_sum))
    evm_total_row = non_postal_sorted[0]

    grand_total_row = None
    if len(non_postal) >= 2:
        others = [s for s in non_postal if s is not evm_total_row]
        if postal_row is not None:
            expected_grand = evm_total_row["vals"][TOT] + postal_row["vals"][TOT]
            others.sort(key=lambda s: abs(s["vals"][TOT] - expected_grand))
            grand_total_row = others[0]
        else:
            grand_total_row = others[-1]

    return evm_total_row, postal_row, grand_total_row


# ==============================================================================
# 5. 2D HORIZONTAL + VERTICAL CROSS-CHECK & AUTO-CORRECTION ENGINE
# ==============================================================================
def reconcile_2d(
    rows: List[Dict],
    num_cands: int,
    col_names: List[str],
    printed_evm: Optional[List[int]],
    printed_postal: Optional[List[int]] = None,
    printed_grand: Optional[List[int]] = None,
) -> Tuple[List[Dict], List[Tuple], Optional[List[int]], bool]:
    fixes: List[Tuple] = []
    V = num_cands
    REJ = num_cands + 1
    NOTA = num_cands + 2
    TOT = num_cands + 3
    n_cols = num_cands + 5

    pt = list(printed_evm) if (printed_evm and len(printed_evm) == n_cols) else None
    pt_verified = False

    if pt is not None:
        ev, et = check_row_math(pt, num_cands)
        if ev == 0 and et == 0:
            pt_verified = True
        else:
            if (
                printed_postal and len(printed_postal) == n_cols
                and printed_grand and len(printed_grand) == n_cols
                and check_row_math(printed_postal, num_cands) == (0, 0)
                and check_row_math(printed_grand, num_cands) == (0, 0)
            ):
                implied_evm = [printed_grand[c] - printed_postal[c] for c in range(n_cols)]
                if all(x >= 0 for x in implied_evm) and check_row_math(implied_evm, num_cands) == (0, 0):
                    for c in range(n_cols):
                        if pt[c] != implied_evm[c]:
                            fixes.append((
                                "LAST_PAGE", "PRINTED_EVM_TOTAL", col_names[c],
                                pt[c], implied_evm[c], "PT_FROM_GRAND_MINUS_POSTAL",
                                "Printed EVM cell fixed via verified Grand - Postal",
                            ))
                    pt = implied_evm
                    pt_verified = True

            if not pt_verified:
                cand_sum = sum(pt[:V])
                implied_v = pt[TOT] - pt[REJ] - pt[NOTA]
                if cand_sum == implied_v and pt[V] != cand_sum:
                    old = pt[V]
                    pt[V] = cand_sum
                    fixes.append((
                        "LAST_PAGE", "PRINTED_EVM_TOTAL", col_names[V], old, cand_sum,
                        "PT_DOUBLE_LOCK_VALID", "sum(cands)==Total-Rej-NOTA",
                    ))
                    pt_verified = True

            if not pt_verified and ev == 0 and et != 0:
                old = pt[TOT]
                new_t = pt[V] + pt[REJ] + pt[NOTA]
                booth_tot_sum = sum(r["vals"][TOT] for r in rows)
                if abs(new_t - booth_tot_sum) < abs(old - booth_tot_sum):
                    pt[TOT] = new_t
                    fixes.append((
                        "LAST_PAGE", "PRINTED_EVM_TOTAL", col_names[TOT], old, new_t,
                        "PT_CALC_TOTAL", "Valid verified; Total matches booth sum closer",
                    ))
                    pt_verified = True

            if not pt_verified and et == 0 and ev != 0:
                col_sums = [sum(r["vals"][c] for r in rows) for c in range(n_cols)]
                cands_matching = [c for c in range(V) if (pt[c] - col_sums[c]) == ev]
                if len(cands_matching) == 1:
                    c = cands_matching[0]
                    old = pt[c]
                    pt[c] -= ev
                    fixes.append((
                        "LAST_PAGE", "PRINTED_EVM_TOTAL", col_names[c], old, pt[c],
                        "PT_MATCH_BOOTH_SUM", "Printed total candidate cell disagreed with both row & booth sum",
                    ))
                    pt_verified = True

    def get_col_diffs() -> Optional[List[int]]:
        if not pt_verified or pt is None:
            return None
        return [sum(r["vals"][c] for r in rows) - pt[c] for c in range(n_cols)]

    if pt_verified:
        seen_idx: Dict[str, int] = {}
        to_remove = set()
        for idx, r in enumerate(rows):
            b = r["booth"]
            if b in seen_idx:
                prev_r = rows[seen_idx[b]]
                if prev_r["vals"] == r["vals"]:
                    cd = get_col_diffs()
                    if cd and sum(abs(cd[c] - r["vals"][c]) for c in range(TOT + 1)) < sum(abs(cd[c]) for c in range(TOT + 1)):
                        to_remove.add(idx)
                        fixes.append((
                            r["page"], b, "WHOLE_ROW", "DUPLICATE", "REMOVED",
                            "DEDUP_IDENTICAL_BOOTH", "Exact duplicate booth row reduced column total error",
                        ))
            else:
                seen_idx[b] = idx
        if to_remove:
            rows = [r for i, r in enumerate(rows) if i not in to_remove]

    for _ in range(40):
        changed = False
        cd = get_col_diffs()

        for r in rows:
            vals = r["vals"]
            cand_sum = sum(vals[:V])
            implied_v = vals[TOT] - vals[REJ] - vals[NOTA]
            if cand_sum == implied_v and vals[V] != cand_sum:
                old = vals[V]
                if cd is None or abs(cd[V] - (old - cand_sum)) <= abs(cd[V]):
                    vals[V] = cand_sum
                    fixes.append((
                        r["page"], r["booth"], col_names[V], old, cand_sum,
                        "ROW_DOUBLE_LOCK_VALID", f"sum(cands)==Tot-Rej-NOTA=={cand_sum}",
                    ))
                    changed = True
                    cd = get_col_diffs()

        for r in rows:
            vals = r["vals"]
            ev, et = check_row_math(vals, num_cands)
            if et != 0 and (ev == 0 or (cd is not None and cd[V] == 0)):
                expected_tot = vals[V] + vals[REJ] + vals[NOTA]
                old = vals[TOT]
                diff_tot = old - expected_tot
                if cd is not None:
                    if cd[TOT] == diff_tot or (cd[REJ] == 0 and cd[NOTA] == 0 and cd[V] == 0):
                        vals[TOT] = expected_tot
                        fixes.append((
                            r["page"], r["booth"], col_names[TOT], old, expected_tot,
                            "2D_EXACT_TOTAL", f"Valid locked; col_diff[Tot]={cd[TOT]}",
                        ))
                        changed = True
                        cd = get_col_diffs()
                elif ev == 0 and levenshtein(str(old), str(expected_tot)) == 1:
                    vals[TOT] = expected_tot
                    fixes.append((
                        r["page"], r["booth"], col_names[TOT], old, expected_tot,
                        "ROW_OCR1_TOTAL", "Valid locked; 1-digit OCR slip on Total",
                    ))
                    changed = True

        if not pt_verified:
            if not changed:
                break
            continue

        for r in rows:
            vals = r["vals"]
            ev, et = check_row_math(vals, num_cands)
            cd = get_col_diffs()
            if ev != 0 and (et == 0 or cd[V] == 0):
                matches = [c for c in range(V) if cd[c] == ev and vals[c] - ev >= 0]
                chosen = None
                method = ""
                if len(matches) == 1:
                    chosen = matches[0]
                    method = "2D_EXACT_INTERSECTION_CAND"
                elif len(matches) > 1:
                    ed1 = [c for c in matches if levenshtein(str(vals[c]), str(vals[c] - ev)) == 1]
                    if len(ed1) == 1:
                        chosen = ed1[0]
                        method = "2D_EXACT_INTERSECTION_CAND_OCR1"
                if chosen is not None:
                    old = vals[chosen]
                    vals[chosen] = old - ev
                    fixes.append((
                        r["page"], r["booth"], col_names[chosen], old, vals[chosen],
                        method, f"row_diff==col_diff=={ev}",
                    ))
                    changed = True

        for r in rows:
            vals = r["vals"]
            ev, et = check_row_math(vals, num_cands)
            cd = get_col_diffs()
            if et != 0 and (ev == 0 or (cd[V] == 0 and cd[TOT] == 0)):
                if cd[REJ] == et and cd[NOTA] == 0 and vals[REJ] - et >= 0:
                    old = vals[REJ]
                    vals[REJ] = old - et
                    fixes.append((
                        r["page"], r["booth"], col_names[REJ], old, vals[REJ],
                        "2D_EXACT_INTERSECTION_REJ", f"tot_diff==col_diff[Rej]=={et}",
                    ))
                    changed = True
                elif cd[NOTA] == et and cd[REJ] == 0 and vals[NOTA] - et >= 0:
                    old = vals[NOTA]
                    vals[NOTA] = old - et
                    fixes.append((
                        r["page"], r["booth"], col_names[NOTA], old, vals[NOTA],
                        "2D_EXACT_INTERSECTION_NOTA", f"tot_diff==col_diff[NOTA]=={et}",
                    ))
                    changed = True

        cd = get_col_diffs()
        bad_cand_cols = [c for c in range(V) if cd[c] != 0]
        if len(bad_cand_cols) == 1:
            c = bad_cand_cols[0]
            for r in rows:
                vals = r["vals"]
                ev, et = check_row_math(vals, num_cands)
                if ev != 0 and (et == 0 or cd[V] == 0) and vals[c] - ev >= 0:
                    if (ev > 0 and cd[c] > 0 and ev <= cd[c]) or (ev < 0 and cd[c] < 0 and ev >= cd[c]):
                        old = vals[c]
                        vals[c] = old - ev
                        fixes.append((
                            r["page"], r["booth"], col_names[c], old, vals[c],
                            "2D_UNIQUE_ERR_COL", f"Only {col_names[c]} has col_diff={cd[c]}",
                        ))
                        changed = True
                        cd = get_col_diffs()

        cd = get_col_diffs()
        bad_rows = [
            r for r in rows
            if check_row_math(r["vals"], num_cands)[0] != 0
            and (check_row_math(r["vals"], num_cands)[1] == 0 or cd[V] == 0)
        ]
        if len(bad_rows) == 1:
            r = bad_rows[0]
            vals = r["vals"]
            ev, _ = check_row_math(vals, num_cands)
            if sum(cd[c] for c in range(V)) == ev:
                if all(vals[c] - cd[c] >= 0 for c in range(V) if cd[c] != 0):
                    for c in range(V):
                        if cd[c] != 0:
                            old = vals[c]
                            vals[c] = old - cd[c]
                            fixes.append((
                                r["page"], r["booth"], col_names[c], old, vals[c],
                                "2D_UNIQUE_ERR_ROW", f"Only remaining bad row; exact col_diff={cd[c]}",
                            ))
                            changed = True

        if not changed:
            cd = get_col_diffs()
            pos_cols = [c for c in range(V) if cd[c] > 0]
            neg_cols = [c for c in range(V) if cd[c] < 0]
            for c1 in pos_cols:
                for c2 in neg_cols:
                    if cd[c1] == -cd[c2] and abs(c1 - c2) == 1:
                        d = cd[c1]
                        cand_rows = [
                            r for r in rows
                            if check_row_math(r["vals"], num_cands) == (0, 0)
                            and (r["vals"][c1] - r["vals"][c2]) == d
                        ]
                        if len(cand_rows) == 1:
                            r = cand_rows[0]
                            old1, old2 = r["vals"][c1], r["vals"][c2]
                            r["vals"][c1], r["vals"][c2] = old2, old1
                            fixes.append((
                                r["page"], r["booth"], f"{col_names[c1]}<->{col_names[c2]}",
                                f"{old1},{old2}", f"{old2},{old1}", "2D_ADJACENT_SWAP",
                                f"Unique row swap fixing col_diffs +{d}/-{d}",
                            ))
                            changed = True
                            break
                if changed:
                    break

        if not changed:
            cd = get_col_diffs()
            for r in rows:
                vals = r["vals"]
                ev, et = check_row_math(vals, num_cands)
                if ev != 0 and (et == 0 or cd[V] == 0):
                    candidates = []
                    for c in range(V):
                        if cd[c] != 0 and (
                            (ev > 0 and cd[c] > 0 and ev <= cd[c])
                            or (ev < 0 and cd[c] < 0 and ev >= cd[c])
                        ):
                            new_val = vals[c] - ev
                            if new_val >= 0 and levenshtein(str(vals[c]), str(new_val)) == 1:
                                candidates.append(c)
                    if len(candidates) == 1:
                        c = candidates[0]
                        old = vals[c]
                        vals[c] = old - ev
                        fixes.append((
                            r["page"], r["booth"], col_names[c], old, vals[c],
                            "2D_OCR_DIGIT_MATCH", f"Unique 1-digit OCR fix; ev={ev}, col_diff={cd[c]}",
                        ))
                        changed = True
                        break

        if not changed:
            break

    if pt_verified:
        cd = get_col_diffs()
        if (
            cd is not None
            and any(x < 0 for x in cd)
            and all(x <= 0 for x in cd)
            and all(check_row_math(r["vals"], num_cands) == (0, 0) for r in rows)
        ):
            missing_vals = [-x for x in cd]
            if check_row_math(missing_vals, num_cands) == (0, 0) and missing_vals[TOT] > 0:
                int_booths = sorted({int(r["booth"]) for r in rows if r["booth"].isdigit()})
                if int_booths:
                    gaps = [b for b in range(int_booths[0], int_booths[-1] + 1) if b not in int_booths]
                    if len(gaps) == 1:
                        missing_b = str(gaps[0])
                        insert_pos = len(rows)
                        for idx, r in enumerate(rows):
                            if r["booth"].isdigit() and int(r["booth"]) > gaps[0]:
                                insert_pos = idx
                                break
                        est_page = rows[max(0, insert_pos - 1)]["page"]
                        rows.insert(insert_pos, {
                            "page": est_page,
                            "booth": missing_b,
                            "vals": missing_vals,
                            "align_note": "RECONSTRUCTED_MISSING_BOOTH",
                        })
                        fixes.append((
                            est_page, missing_b, "WHOLE_ROW", "MISSING",
                            f"Total={missing_vals[TOT]}", "2D_RECONSTRUCT_MISSING_BOOTH",
                            "Single gap in booth sequence matched exact -col_diff horizontally & vertically",
                        ))

    return rows, fixes, pt, pt_verified


# ==============================================================================
# 6. FAST DIGITAL TEXT EXTRACTOR + BATCHED PADDLEOCR-VL WITH SMART FALLBACK
# ==============================================================================
def try_extract_digital_page_markdown(doc, page_idx: int) -> Optional[str]:
    """
    Fast-path (<0.05s/page): if the PDF page contains embedded digital text with
    enough numeric table rows, reconstruct an HTML table directly without OCR.
    Returns None for scanned/image-only pages so PaddleOCR-VL handles them.
    """
    if doc is None:
        return None
    page = doc[page_idx]
    words = page.get_text("words")
    if len(words) < 40:
        return None

    words_sorted = sorted(words, key=lambda w: ((w[1] + w[3]) * 0.5, w[0]))
    lines: List[List[Tuple[float, str]]] = []
    curr_line: List[Tuple[float, str]] = []
    curr_y: Optional[float] = None
    for x0, y0, x1, y1, txt, *_ in words_sorted:
        yc = (y0 + y1) * 0.5
        if curr_y is None or abs(yc - curr_y) <= 4.5:
            curr_line.append((x0, txt))
            curr_y = yc if curr_y is None else (curr_y * 0.7 + yc * 0.3)
        else:
            lines.append(sorted(curr_line, key=lambda t: t[0]))
            curr_line = [(x0, txt)]
            curr_y = yc
    if curr_line:
        lines.append(sorted(curr_line, key=lambda t: t[0]))

    numeric_rows = 0
    for ln in lines:
        nums = sum(1 for _, w in ln if parse_int(w) is not None)
        if nums >= 6:
            numeric_rows += 1
    if numeric_rows < 5:
        return None

    top_lines = []
    html_rows = ["<table>"]
    in_table = False
    for ln in lines:
        nums = sum(1 for _, w in ln if parse_int(w) is not None)
        if not in_table and nums < 4:
            top_lines.append(" ".join(w for _, w in ln))
            continue
        in_table = True
        merged_cells: List[str] = []
        last_x: Optional[float] = None
        for x0, w in ln:
            if last_x is not None and (x0 - last_x) < 10.0 and parse_int(w) is None and parse_int(merged_cells[-1]) is None:
                merged_cells[-1] += " " + w
            else:
                merged_cells.append(w)
            last_x = x0 + len(w) * 4.2
        tds = "".join(f"<td>{c}</td>" for c in merged_cells)
        html_rows.append(f"<tr>{tds}</tr>")
    html_rows.append("</table>")
    return "\n".join(top_lines) + "\n\n" + "\n".join(html_rows)


def _open_pdf(pdf_path: Path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    return fitz.open(str(pdf_path))


def _fitz_module():
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    return fitz


def render_page_png(doc, page_idx: int, dpi: int, out_png: Path) -> Path:
    """Render page to PNG and auto-crop outer white margins to cut VLM tokens/time."""
    fitz = _fitz_module()
    page = doc[page_idx]
    rect = page.rect
    margin_x = rect.width * 0.025
    margin_y = rect.height * 0.02
    clip = fitz.Rect(margin_x, margin_y, rect.width - margin_x, rect.height - margin_y)
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
    pix.save(str(out_png))
    return out_png


def _res_to_markdown(res) -> str:
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        return md.get("markdown_texts", "")
    if isinstance(md, str):
        return md
    return str(res)


def run_ocr_on_image(pipeline, img_path: Path) -> str:
    output = pipeline.predict(str(img_path))
    return "\n\n".join(_res_to_markdown(res) for res in output)


def prefetch_pages_batched(
    doc,
    pipeline,
    pages: List[int],
    dpi: int,
    cache_dir: Path,
    from_cache: bool,
    use_digital_text: bool,
    batch_size: int = 4,
) -> Dict[int, str]:
    """Resolve all primary pages via cache, digital text fast-path, or batched PaddleOCR-VL."""
    results: Dict[int, str] = {}
    to_ocr: List[Tuple[int, Path, Path]] = []

    for p in pages:
        dpi_cache = cache_dir / f"page_{p:03d}_dpi{dpi}.md"
        legacy_cache = cache_dir / f"page_{p:03d}.md"

        if dpi_cache.exists():
            results[p] = dpi_cache.read_text(encoding="utf-8")
            continue
        if from_cache:
            if legacy_cache.exists():
                results[p] = legacy_cache.read_text(encoding="utf-8")
            else:
                print(f"  [WARN] Missing cache for page {p}")
            continue

        if use_digital_text:
            digital_md = try_extract_digital_page_markdown(doc, p - 1)
            if digital_md:
                dpi_cache.write_text(digital_md, encoding="utf-8")
                results[p] = digital_md
                print(f"  [FAST-TEXT] Page {p}/{len(doc)} extracted directly from PDF text (0.0s)")
                continue

        img_path = cache_dir / f"page_{p:03d}_dpi{dpi}.png"
        render_page_png(doc, p - 1, dpi, img_path)
        to_ocr.append((p, img_path, dpi_cache))

    if to_ocr and pipeline is not None:
        for i in range(0, len(to_ocr), batch_size):
            chunk = to_ocr[i : i + batch_size]
            img_strs = [str(item[1]) for item in chunk]
            p_labels = [str(item[0]) for item in chunk]
            print(f"  [OCR-BATCH] Pages {', '.join(p_labels)} @ {dpi} DPI...")
            t0 = time.time()
            try:
                outputs = list(pipeline.predict(img_strs))
            except Exception:
                outputs = [run_ocr_on_image(pipeline, item[1]) for item in chunk]
            dt = time.time() - t0

            if len(outputs) == len(chunk):
                for (p, _, dpi_cache), out in zip(chunk, outputs):
                    md_text = out if isinstance(out, str) else _res_to_markdown(out)
                    dpi_cache.write_text(md_text, encoding="utf-8")
                    results[p] = md_text
            else:
                for p, img_path, dpi_cache in chunk:
                    md_text = run_ocr_on_image(pipeline, img_path)
                    dpi_cache.write_text(md_text, encoding="utf-8")
                    results[p] = md_text
            print(f"    -> Batch done in {dt:.1f}s ({dt / len(chunk):.1f}s/page)")

    return results


def get_page_markdown(
    doc,
    pipeline,
    page_num: int,
    dpi: int,
    cache_dir: Path,
    from_cache: bool,
) -> Optional[str]:
    dpi_cache = cache_dir / f"page_{page_num:03d}_dpi{dpi}.md"
    legacy_cache = cache_dir / f"page_{page_num:03d}.md"

    if dpi_cache.exists():
        return dpi_cache.read_text(encoding="utf-8")
    if from_cache:
        if legacy_cache.exists():
            return legacy_cache.read_text(encoding="utf-8")
        return None

    img_path = cache_dir / f"page_{page_num:03d}_dpi{dpi}.png"
    render_page_png(doc, page_num - 1, dpi, img_path)
    t0 = time.time()
    md_text = run_ocr_on_image(pipeline, img_path)
    dt = time.time() - t0
    dpi_cache.write_text(md_text, encoding="utf-8")
    print(f"    [OCR] Page {page_num} @ {dpi} DPI done in {dt:.1f}s")
    return md_text


def merge_with_fallback(
    primary_rows: List[Dict],
    primary_summaries: List[Dict],
    fb_rows: List[Dict],
    fb_summaries: List[Dict],
    num_cands: int,
    page_num: int,
    fb_dpi: int,
) -> Tuple[List[Dict], List[Dict], List[Tuple], str]:
    fixes: List[Tuple] = []
    p_loop = detect_vlm_repetition_loop(primary_rows, num_cands)
    f_loop = detect_vlm_repetition_loop(fb_rows, num_cands)
    p_pass = sum(1 for r in primary_rows if check_row_math(r["vals"], num_cands) == (0, 0))
    f_pass = sum(1 for r in fb_rows if check_row_math(r["vals"], num_cands) == (0, 0))

    best_summaries = primary_summaries
    p_sum_ok = any(check_row_math(s["vals"], num_cands) == (0, 0) for s in primary_summaries)
    f_sum_ok = any(check_row_math(s["vals"], num_cands) == (0, 0) for s in fb_summaries)
    if (not p_sum_ok and f_sum_ok) or (not primary_summaries and fb_summaries):
        best_summaries = fb_summaries

    if (p_loop and not f_loop) or (not f_loop and f_pass > p_pass + 1):
        fixes.append((
            page_num, "WHOLE_PAGE", "PAGE_OCR",
            f"PASS={p_pass}/{len(primary_rows)} (loop={p_loop})",
            f"PASS={f_pass}/{len(fb_rows)} @ {fb_dpi} DPI",
            f"DPI_FALLBACK_PAGE_{fb_dpi}",
            "Replaced primary page due to VLM loop or higher PASS count",
        ))
        return fb_rows, best_summaries, fixes, f"REPLACED_BY_{fb_dpi}DPI"

    fb_by_booth = {r["booth"]: r for r in fb_rows if check_row_math(r["vals"], num_cands) == (0, 0)}
    patched_rows = []
    patched_cnt = 0
    for r in primary_rows:
        if check_row_math(r["vals"], num_cands) == (0, 0):
            patched_rows.append(r)
        elif r["booth"] in fb_by_booth:
            fb_r = fb_by_booth[r["booth"]]
            fixes.append((
                page_num, r["booth"], "WHOLE_ROW",
                f"Total={r['vals'][num_cands + 3]}", f"Total={fb_r['vals'][num_cands + 3]}",
                f"DPI_FALLBACK_ROW_PATCH_{fb_dpi}",
                f"Primary CHECK row patched with PASS row from {fb_dpi} DPI",
            ))
            patched_rows.append(fb_r)
            patched_cnt += 1
        else:
            patched_rows.append(r)

    status = f"PATCHED_{patched_cnt}_ROWS_FROM_{fb_dpi}DPI" if patched_cnt else "KEPT_PRIMARY"
    return patched_rows, best_summaries, fixes, status


# ==============================================================================
# 7. EXCEL GENERATOR (REFERENCE FORMAT: Form20 + Validation ONLY)
# ==============================================================================
def extract_header_metadata(first_page_md: str) -> Tuple[str, str, str]:
    election_title = "ELECTION TO THE HOUSE OF PARLIAMENT CONSTITUENCY"
    electors_text = ""
    assembly_text = ""

    if not first_page_md:
        return election_title, electors_text, assembly_text

    top_text = re.split(r"<table|\n\|", first_page_md, maxsplit=1, flags=re.IGNORECASE)[0]
    lines = [clean_text(line) for line in top_text.splitlines() if clean_text(line)]

    for line in lines:
        low = line.lower()
        if "election to" in low and len(line) > 12:
            election_title = line.strip(" .:-_")
        m_elec = re.search(
            r"(?:electors|मतदाताओं)[^0-9]{0,60}?([0-9][0-9,\s]{2,12})",
            line,
            flags=re.IGNORECASE,
        )
        if m_elec and not electors_text:
            electors_text = re.sub(r"[\s,]+", "", m_elec.group(1))

        m_asm = re.search(
            r"(?:name\s+of\s+assembly(?:/segment)?|assembly\s+constituency(?:/segment)?|विधानसभा\s+निर्वाचन\s+क्षेत्र)[\s\.\-:_]*(.+)",
            line,
            flags=re.IGNORECASE,
        )
        if m_asm and not assembly_text:
            candidate = m_asm.group(1).strip(" .:-_")
            if candidate and not re.fullmatch(r"[\d,\s]+", candidate):
                assembly_text = candidate

    return election_title, electors_text, assembly_text


def write_excel(
    out_xlsx: Path,
    source_pdf: Path,
    rows: List[Dict],
    cand_names: List[str],
    printed_evm: Optional[List[int]],
    pt_verified: bool,
    printed_postal: Optional[List[int]],
    printed_grand: Optional[List[int]],
    first_page_md: str = "",
):
    wb = Workbook()
    num_cands = len(cand_names)
    n_num_cols = num_cands + 5

    ws = wb.active
    ws.title = "Form20"

    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.freeze_panes = "A9"

    first_cand_col = 3
    last_cand_col = 2 + num_cands
    valid_col = last_cand_col + 1
    rej_col = last_cand_col + 2
    nota_col = last_cand_col + 3
    tot_col = last_cand_col + 4
    tend_col = last_cand_col + 5
    max_col = tend_col

    last_col_letter = get_column_letter(max_col)
    last_cand_letter = get_column_letter(last_cand_col)
    pdf_name = source_pdf.name

    election_title, electors_text, assembly_text = extract_header_metadata(first_page_md)

    font_title_lg = Font(size=12, bold=True)
    font_title_sm = Font(size=10, bold=True)
    font_header = Font(size=10, bold=True)
    font_data = Font(size=10, bold=False)

    fill_blue = PatternFill(fill_type="solid", start_color="00D9E1F2", end_color="00D9E1F2")
    fill_yellow = PatternFill(fill_type="solid", start_color="00FFF2CC", end_color="00FFF2CC")
    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    thin = Side(style="thin", color="000000")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

    banners = [
        (1, "FORM 20", font_title_lg, 22.0),
        (2, "FINAL RESULT SHEET", font_title_lg, 22.0),
        (3, election_title, font_title_sm, 18.0),
        (4, f"Total No. of Electors in Assembly Constituency/segment ....{electors_text}", font_title_sm, 18.0),
        (5, f"Name of Assembly/segment ...{assembly_text}", font_title_sm, 18.0),
        (6, f"Source file: {pdf_name}", font_title_sm, 18.0),
    ]
    for r, text, fnt, height in banners:
        ws.merge_cells(f"A{r}:{last_col_letter}{r}")
        cell = ws.cell(r, 1, text)
        cell.font = fnt
        cell.alignment = align_center
        ws.row_dimensions[r].height = height

    ws.row_dimensions[7].height = 30.0
    ws.row_dimensions[8].height = 45.0

    ws.merge_cells("A7:B7")
    ws.cell(7, 1, "Serial No. Of Polling Station")

    ws.merge_cells(f"C7:{last_cand_letter}7")
    ws.cell(7, 3, "No of Valid Votes Cast in favour of")

    ws.cell(7, valid_col, "Total of Valid Votes")
    ws.cell(7, rej_col, "No. Of Rejected Votes")
    ws.cell(7, nota_col, "Votes for NOTA")
    ws.cell(7, tot_col, "Total")
    ws.cell(7, tend_col, "No. Of Tendered Votes")

    ws.cell(8, 1, "Serial No.")
    ws.cell(8, 2, "Polling Station No. / Name")
    for idx, cname in enumerate(cand_names):
        ws.cell(8, first_cand_col + idx, cname)

    for r in (7, 8):
        for c in range(1, max_col + 1):
            cell = ws.cell(r, c)
            cell.font = font_header
            cell.fill = fill_blue
            cell.alignment = align_center
            cell.border = border_all

    start_row = 9
    col_sums = [0] * n_num_cols
    row_mismatches = 0

    for idx, row in enumerate(rows, start=1):
        excel_r = start_row + idx - 1
        ws.row_dimensions[excel_r].height = 15.0

        booth_raw = str(row["booth"]).strip()
        booth_val = int(booth_raw) if booth_raw.isdigit() else booth_raw
        vals = [int(v) for v in row["vals"][:n_num_cols]]

        if check_row_math(vals, num_cands) != (0, 0):
            row_mismatches += 1
        for j, v in enumerate(vals):
            col_sums[j] += v

        row_values = [idx, booth_val, *vals]
        for c, val in enumerate(row_values, start=1):
            cell = ws.cell(excel_r, c, val)
            cell.font = font_data
            cell.alignment = align_center
            cell.border = border_all

    evm_vals = (
        [int(v) for v in printed_evm[:n_num_cols]]
        if printed_evm is not None and len(printed_evm) >= n_num_cols
        else list(col_sums)
    )
    if printed_grand is not None and len(printed_grand) >= n_num_cols:
        polled_vals = [int(v) for v in printed_grand[:n_num_cols]]
    elif printed_postal is not None and len(printed_postal) >= n_num_cols:
        polled_vals = [evm_vals[j] + int(printed_postal[j]) for j in range(n_num_cols)]
    else:
        polled_vals = list(evm_vals)

    evm_row = start_row + len(rows)
    polled_row = evm_row + 1

    for r, label, vals, fill in [
        (evm_row, "Total EVM Votes", evm_vals, fill_yellow),
        (polled_row, "Total Votes Polled", polled_vals, fill_blue),
    ]:
        ws.merge_cells(f"A{r}:B{r}")
        ws.cell(r, 1, label)
        for j, v in enumerate(vals):
            ws.cell(r, 3 + j, v)
        for c in range(1, max_col + 1):
            cell = ws.cell(r, c)
            cell.font = font_header
            cell.fill = fill
            cell.alignment = align_center
            cell.border = border_all

    ws.column_dimensions["A"].width = 10.0
    ws.column_dimensions["B"].width = 22.0
    for c in range(first_cand_col, last_cand_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16.0
    ws.column_dimensions[get_column_letter(valid_col)].width = 13.0
    ws.column_dimensions[get_column_letter(rej_col)].width = 12.0
    ws.column_dimensions[get_column_letter(nota_col)].width = 10.0
    ws.column_dimensions[get_column_letter(tot_col)].width = 10.0
    ws.column_dimensions[get_column_letter(tend_col)].width = 12.0

    ws_val = wb.create_sheet("Validation")
    ws_val.column_dimensions["A"].width = 130.0
    n_rows = len(rows)
    evm_match = (col_sums == evm_vals) if printed_evm is not None else True

    ws_val["A1"] = f"Source: {pdf_name}"
    ws_val["A2"] = f"Booth rows extracted: {n_rows}"
    ws_val["A3"] = f"Candidates ({num_cands}): {', '.join(cand_names)}"
    ws_val["A4"] = "Row-level check: sum(candidates)==Total Valid AND Valid+Rejected+NOTA==Total"
    ws_val["A5"] = "EVM-total check: sum(booth rows) per column vs Total EVM row (if present)"

    if row_mismatches == 0 and evm_match:
        ws_val["A6"] = f"Validation: PASS ({n_rows} booth rows, all row-sums + EVM totals match)"
        status_color = "00006100"
    else:
        ws_val["A6"] = (
            f"Validation: CHECK ({n_rows} booth rows, "
            f"row_mismatches={row_mismatches}, evm_totals_match={evm_match})"
        )
        status_color = "009C0006"

    for r in range(1, 6):
        ws_val.cell(r, 1).font = Font(size=10, bold=False)
    ws_val["A6"].font = Font(size=11, bold=True, color=status_color)

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_xlsx))


# ==============================================================================
# 8. MAIN CLI
# ==============================================================================
def main():
    t_start = time.time()
    ap = argparse.ArgumentParser(description="Form 20 PDF -> 100% Cross-Checked Excel Converter")
    ap.add_argument("pdf", help="Path to Form 20 PDF (also checks input/ folder automatically)")
    ap.add_argument("-o", "--output", default="", help="Output .xlsx path (defaults to output/<pdf_name>.xlsx)")
    ap.add_argument("--dpi", type=int, default=175, help="Primary render DPI (default: 175 for fast VLM)")
    ap.add_argument(
        "--fallback-dpis",
        default="140",
        help="Comma-separated fallback DPIs for pages with VLM loops or >=3 CHECK rows (default: 140; '' to disable)",
    )
    ap.add_argument("--batch-size", type=int, default=4, help="Pages per PaddleOCR-VL predict batch (default: 4)")
    ap.add_argument("--no-digital-text", action="store_true", help="Force OCR even if PDF has embedded text")
    ap.add_argument("--no-layout", action="store_true", help="Disable layout detection for faster single-pass VLM")
    ap.add_argument("--pages", default="", help="Optional page range e.g. '1-3' or '1,2,13'")
    ap.add_argument("--cache-dir", default="", help="Cache folder for rendered PNGs & OCR Markdown")
    ap.add_argument("--from-cache", action="store_true", help="Skip OCR and re-parse from cached .md files")
    ap.add_argument("--num-candidates", type=int, default=0, help="Override candidate count (0 = auto-detect)")
    ap.add_argument(
        "--printed-totals",
        default="",
        help="Optional comma-separated override for Printed EVM Total row (c1,c2,...,valid,rej,nota,total,tend)",
    )
    args = ap.parse_args()

    raw_pdf = Path(args.pdf)
    if raw_pdf.exists():
        pdf_path = raw_pdf
    elif (Path("input") / raw_pdf).exists():
        pdf_path = Path("input") / raw_pdf
    else:
        pdf_path = raw_pdf

    if args.output:
        raw_out = Path(args.output)
        out_path = (Path("output") / raw_out) if raw_out.parent == Path(".") else raw_out
    else:
        out_path = Path("output") / f"{pdf_path.stem}.xlsx"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_path.parent / f"{pdf_path.stem}_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fallback_dpis = [int(x.strip()) for x in args.fallback_dpis.split(",") if x.strip() and int(x.strip()) != args.dpi]

    doc = None
    if not args.from_cache:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at '{raw_pdf}' or 'input/{raw_pdf.name}'")
        doc = _open_pdf(pdf_path)
        total_pdf_pages = len(doc)
    else:
        if pdf_path.exists():
            try:
                doc = _open_pdf(pdf_path)
                total_pdf_pages = len(doc)
            except ImportError:
                doc = None
        if doc is None:
            pg_nums = [
                int(m.group(1))
                for p in cache_dir.glob("page_*.md")
                if (m := re.search(r"page_(\d+)", p.name))
            ]
            total_pdf_pages = max(pg_nums) if pg_nums else 0

    if args.pages:
        selected_pages = []
        for part in args.pages.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-")
                selected_pages.extend(range(int(a), int(b) + 1))
            elif part:
                selected_pages.append(int(part))
        selected_pages = sorted(set(p for p in selected_pages if 1 <= p <= total_pdf_pages))
    else:
        selected_pages = list(range(1, total_pdf_pages + 1))

    if not selected_pages:
        raise SystemExit("No valid pages selected (check --pages or cache directory).")

    needs_ocr = False
    if not args.from_cache:
        for p in selected_pages:
            dpi_cache = cache_dir / f"page_{p:03d}_dpi{args.dpi}.md"
            if dpi_cache.exists():
                continue
            if not args.no_digital_text and try_extract_digital_page_markdown(doc, p - 1) is not None:
                continue
            needs_ocr = True
            break

    pipeline = None
    if needs_ocr:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
        from paddleocr import PaddleOCRVL
        print(f"Loading PaddleOCR-VL pipeline (primary DPI={args.dpi}, fallbacks={fallback_dpis}, batch={args.batch_size})...")
        pipeline = PaddleOCRVL(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_layout_detection=(not args.no_layout),
        )

    primary_mds = prefetch_pages_batched(
        doc=doc,
        pipeline=pipeline,
        pages=selected_pages,
        dpi=args.dpi,
        cache_dir=cache_dir,
        from_cache=args.from_cache,
        use_digital_text=(not args.no_digital_text),
        batch_size=max(1, args.batch_size),
    )

    all_tables_for_infer: List[List[List[str]]] = []
    for p in selected_pages:
        if p in primary_mds and len(all_tables_for_infer) < 4:
            all_tables_for_infer.extend(extract_tables_from_markdown(primary_mds[p]))

    num_cands = args.num_candidates if args.num_candidates > 0 else infer_num_candidates(all_tables_for_infer)
    cand_names = extract_candidate_headers(all_tables_for_infer, num_cands)
    print(f"\nDetected {num_cands} candidates: {cand_names}")

    all_rows: List[Dict] = []
    all_summaries: List[Dict] = []
    all_fixes: List[Tuple] = []

    for p in selected_pages:
        md = primary_mds.get(p, "")
        p_rows, p_sums, p_align_fixes = parse_page_markdown(md, p, num_cands)
        fb_action = "NONE"

        p_loop = detect_vlm_repetition_loop(p_rows, num_cands)
        p_checks = sum(1 for r in p_rows if check_row_math(r["vals"], num_cands) != (0, 0))
        is_last = (p == selected_pages[-1])
        need_last_total = is_last and not any(check_row_math(s["vals"], num_cands) == (0, 0) for s in p_sums)

        if (p_loop or p_checks >= 3 or need_last_total) and fallback_dpis:
            print(f"  [AUTO-CHECK] Page {p}: loop={p_loop}, CHECK={p_checks}, need_last_total={need_last_total} -> trying fallback DPIs...")
            for fb_dpi in fallback_dpis:
                fb_md = get_page_markdown(doc, pipeline, p, fb_dpi, cache_dir, args.from_cache)
                if not fb_md:
                    continue
                fb_rows, fb_sums, _ = parse_page_markdown(fb_md, p, num_cands)
                p_rows, p_sums, fb_fixes, fb_action = merge_with_fallback(
                    p_rows, p_sums, fb_rows, fb_sums, num_cands, p, fb_dpi
                )
                all_fixes.extend(fb_fixes)
                rem_checks = sum(1 for r in p_rows if check_row_math(r["vals"], num_cands) != (0, 0))
                last_ok = (not is_last) or any(check_row_math(s["vals"], num_cands) == (0, 0) for s in p_sums)
                if rem_checks < 3 and not detect_vlm_repetition_loop(p_rows, num_cands) and last_ok:
                    break

        pass_cnt = sum(1 for r in p_rows if check_row_math(r["vals"], num_cands) == (0, 0))
        chk_cnt = len(p_rows) - pass_cnt
        print(f"  Page {p:2d}: {len(p_rows):2d} rows | PASS={pass_cnt} CHECK={chk_cnt} | Fallback={fb_action}")
        all_rows.extend(p_rows)
        all_summaries.extend(p_sums)
        all_fixes.extend(p_align_fixes)

    evm_row, postal_row, grand_row = select_printed_totals(all_summaries, all_rows, num_cands, selected_pages[-1])
    printed_evm = evm_row["vals"] if evm_row else None
    printed_postal = postal_row["vals"] if postal_row else None
    printed_grand = grand_row["vals"] if grand_row else None

    if args.printed_totals:
        manual_pt = [int(x.strip()) for x in args.printed_totals.split(",") if x.strip()]
        if len(manual_pt) == num_cands + 5:
            printed_evm = manual_pt
            print("\nUsing manually supplied --printed-totals as ground truth.")
        else:
            print(f"[WARN] --printed-totals expected {num_cands + 5} ints, got {len(manual_pt)}; ignoring.")

    all_col_names = cand_names + ["Total_Valid_Votes", "Rejected_Votes", "NOTA", "Total_Votes", "Tendered_Votes"]
    fixed_rows, recon_fixes, verified_pt, pt_ok = reconcile_2d(
        all_rows, num_cands, all_col_names, printed_evm, printed_postal, printed_grand
    )
    all_fixes.extend(recon_fixes)

    final_pass = sum(1 for r in fixed_rows if check_row_math(r["vals"], num_cands) == (0, 0))
    print("\n" + "=" * 68)
    print(f"FINAL AUDIT: {final_pass}/{len(fixed_rows)} rows PASS | Auto-Fixes Applied: {len(all_fixes)}")
    if verified_pt is not None:
        col_diffs = [sum(r["vals"][c] for r in fixed_rows) - verified_pt[c] for c in range(num_cands + 5)]
        non_zero = [(all_col_names[i], col_diffs[i]) for i in range(len(col_diffs)) if col_diffs[i] != 0]
        print(f"Bottom-Page Printed EVM Total Verified: {pt_ok}")
        if not non_zero:
            print("BOTTOM TOTALS CROSS-CHECK: 100% EXACT MATCH ACROSS ALL COLUMNS (0 DIFF)!")
        else:
            print(f"REMAINING COLUMN DIFFS ({len(non_zero)}): {non_zero}")
    else:
        print("Bottom-Page Printed EVM Total: Not found in selected pages (horizontal check only).")
    print("=" * 68)

    first_page_md = primary_mds.get(selected_pages[0], "") if selected_pages else ""
    write_excel(
        out_path, pdf_path, fixed_rows, cand_names,
        verified_pt, pt_ok, printed_postal, printed_grand,
        first_page_md=first_page_md,
    )

    if doc is not None:
        doc.close()

    print(f"Saved Excel -> {out_path} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()