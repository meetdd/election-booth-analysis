import base64
import json
import os
import re
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import openpyxl
import pandas as pd
import pymupdf
from google import genai
from google.genai import types
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image
from pydantic import BaseModel, Field

# ---------------- CONFIGURATION ----------------
INPUT_DIR = Path("data/input_pdfs")
OUTPUT_DIR = Path("data/output_excel")
REVIEW_CROPS_DIR = OUTPUT_DIR / "review_crops"
REVIEW_QUEUE_CSV = OUTPUT_DIR / "_review_queue.csv"
TEMP_PAGES_DIR = Path("data/temp_pages")
MASTER_CSV = Path("data/candidates_master.csv")
DB_PATH = Path("data/db/progress.db")

RENDER_DPI = 250
SCAN_ALL_PAGES_WITH_VISION = True  # Ensures every page is scanned by the AI cascade

GEMINI_MODEL_CHAIN = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_MODEL", "maternion/LightOnOCR-2")
# -----------------------------------------------

_OCR_ENGINE = None


def get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr import RapidOCR
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


class HeaderExtraction(BaseModel):
    assembly_name_en: str = Field(description="Assembly constituency/segment number and name in UPPERCASE English")
    total_electors: Optional[int] = Field(default=None, description="Total number of electors if visible")
    candidate_names_en: List[str] = Field(
        description="All candidate names in exact column order, transliterated/translated to UPPERCASE English"
    )


class BoothRow(BaseModel):
    polling_station_no: str = Field(description="Polling station number/ID in English (e.g., '1', '101A')")
    candidate_votes: List[int] = Field(description="Vote counts for each candidate in column order; 0 if blank")
    valid_votes: int = Field(description="Total valid votes column; 0 if blank")
    rejected_votes: int = Field(description="Rejected votes column; 0 if blank")
    nota_votes: int = Field(description="NOTA votes column; 0 if blank")
    total_votes: int = Field(description="Total votes column; 0 if blank")
    tendered_votes: int = Field(description="Tendered votes column; 0 if blank")


class PageExtraction(BaseModel):
    candidate_names_en: List[str] = Field(
        default_factory=list,
        description="Candidate names in UPPERCASE English if visible on this page",
    )
    booths: List[BoothRow] = Field(
        default_factory=list,
        description="All polling station data rows on this page (exclude Total EVM / Total Votes Polled summary rows)",
    )
    evm_totals: Optional[List[int]] = Field(
        default=None,
        description="Official EVM candidate totals (and trailing summary columns) if present on this page",
    )


def _prepare_api_image(image_path: str, max_side: int = 1600) -> str:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return image_path
    h, w = img.shape
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    opt_path = str(Path(image_path).with_suffix(".opt.png"))
    cv2.imwrite(opt_path, img)
    return opt_path


def _encode_image_b64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _extract_json_block(raw_text: str) -> str:
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s


def _call_groq_structured(image_path: str, prompt: str, schema_cls):
    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    b64 = _encode_image_b64(image_path)
    schema_hint = json.dumps(schema_cls.model_json_schema())
    payload = {
        "model": GROQ_VISION_MODEL,
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{prompt}\nReturn ONLY valid JSON matching this schema:\n{schema_hint}",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = _extract_json_block(body["choices"][0]["message"]["content"])
    return schema_cls.model_validate_json(content)


def _call_ollama_structured(image_path: str, prompt: str, schema_cls):
    b64 = _encode_image_b64(image_path)
    schema_hint = json.dumps(schema_cls.model_json_schema())
    payload = {
        "model": OLLAMA_VISION_MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "user",
                "content": f"{prompt}\nReturn ONLY valid JSON matching this schema:\n{schema_hint}",
                "images": [b64],
            }
        ],
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = _extract_json_block(body["message"]["content"])
    return schema_cls.model_validate_json(content)


def call_vision_cascade(image_path: str, prompt: str, schema_cls):
    """Tries Gemini -> Groq -> Ollama in order, switching immediately on error."""
    opt_img_path = _prepare_api_image(image_path)
    last_err = None

    # 1. Tier 1: Gemini (primary + secondary model)
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        client = genai.Client(api_key=gemini_key)
        img = Image.open(opt_img_path)
        for g_model in GEMINI_MODEL_CHAIN:
            for attempt in range(2):
                try:
                    resp = client.models.generate_content(
                        model=g_model,
                        contents=[img, prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_json_schema=schema_cls.model_json_schema(),
                        ),
                    )
                    return schema_cls.model_validate_json(resp.text), f"gemini:{g_model}"
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                        print(f"    [SWITCH] Gemini ({g_model}) unavailable/rate-limited -> trying next...")
                        break
                    time.sleep(2 * (attempt + 1))

    # 2. Tier 2: Groq Vision API
    if os.environ.get("GROQ_API_KEY"):
        for attempt in range(2):
            try:
                print(f"    [GROQ] Calling {GROQ_VISION_MODEL}...")
                res = _call_groq_structured(opt_img_path, prompt, schema_cls)
                time.sleep(2.5)  # Gentle pacing for Groq free-tier TPM limits
                return res, f"groq:{GROQ_VISION_MODEL}"
            except Exception as e:
                last_err = e
                print(f"    [SWITCH] Groq error ({str(e)[:60]}) -> trying next...")
                time.sleep(3)

    # 3. Tier 3: Local Ollama Vision
    try:
        print(f"    [OLLAMA] Calling local {OLLAMA_VISION_MODEL}...")
        res = _call_ollama_structured(opt_img_path, prompt, schema_cls)
        return res, f"ollama:{OLLAMA_VISION_MODEL}"
    except Exception as e:
        last_err = e
        print(f"    [WARN] Ollama unavailable ({str(e)[:60]})")

    raise last_err or RuntimeError("All vision models (Gemini, Groq, Ollama) failed.")


def vision_extract_headers(image_path: str, expected_cands: int) -> tuple[HeaderExtraction, str]:
    prompt = (
        f"You are reading the top header of a scanned ECI Form 20 election sheet (may be in Hindi/Devanagari "
        f"and may have vertical or rotated candidate name columns). "
        f"Extract the Assembly Constituency/Segment name in UPPERCASE English, total electors if shown, "
        f"and the exact list of {expected_cands} candidate names in column order in clean UPPERCASE English. "
        f"Do NOT include 'Total Valid Votes', 'Rejected', 'NOTA', 'Total', or 'Tendered' as candidate names."
    )
    return call_vision_cascade(image_path, prompt, HeaderExtraction)


def vision_extract_page(image_path: str, expected_cands: int) -> tuple[PageExtraction, str]:
    prompt = (
        f"Extract this scanned ECI Form 20 page into English. There are {expected_cands} candidate vote columns "
        f"between Polling Station No. and Total Valid Votes. "
        f"Convert any Devanagari digits (०-९) to 0-9, treat blank/dash cells as 0, "
        f"and return exact integers for all vote columns. Put booth rows in 'booths' and, if this page has "
        f"a 'Total EVM Votes' / summary row at the bottom, put those totals in 'evm_totals' (do not put summary rows inside 'booths')."
    )
    return call_vision_cascade(image_path, prompt, PageExtraction)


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
        cleaned = re.sub(r"[^\x20-\x7E]", " ", text)
        return re.sub(r"\s+", " ", cleaned).upper().strip()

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
    cleaned = re.sub(r"[^\x20-\x7E]", " ", "".join(out))
    return re.sub(r"\s+", " ", cleaned).upper().strip()


def headers_look_garbled(names: list[str]) -> bool:
    if not names:
        return True
    bad = 0
    for n in names:
        s = (n or "").strip()
        if (
            not s
            or s.startswith("CANDIDATE ")
            or len(s) < 3
            or any(ord(ch) > 127 for ch in s)
            or sum(ch.isalpha() for ch in s) < 2
        ):
            bad += 1
    return bad >= max(1, len(names) // 3)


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


def get_page_image_gray(page: pymupdf.Page) -> np.ndarray:
    imgs = page.get_images(full=True)
    if len(imgs) == 1:
        xref = imgs[0][0]
        base = page.parent.extract_image(xref)
        if base and base.get("image"):
            arr = np.frombuffer(base["image"], np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if decoded is not None and decoded.shape[1] >= 1500:
                return decoded

    pix = page.get_pixmap(dpi=RENDER_DPI)
    arr = np.frombuffer(pix.tobytes("png"), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def deskew_image(gray: np.ndarray) -> np.ndarray:
    H, W = gray.shape
    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    lines = cv2.HoughLinesP(
        bin_inv, 1, np.pi / 1800, threshold=200, minLineLength=W // 4, maxLineGap=15
    )
    angles = []
    if lines is not None:
        for ln in lines:
            x1, y1, x2, y2 = np.ravel(ln)[:4]
            dx, dy = float(x2 - x1), float(y2 - y1)
            if abs(dx) > abs(dy) * 5:
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if abs(ang) < 5.0:
                    angles.append(ang)
    skew = float(np.median(angles)) if angles else 0.0
    if abs(skew) > 0.03:
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), skew, 1.0)
        gray = cv2.warpAffine(
            gray, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return gray


def group_1d(coords: np.ndarray, gap: int = 10) -> list[int]:
    if len(coords) == 0:
        return []
    groups = [[int(coords[0])]]
    for c in coords[1:]:
        if int(c) - groups[-1][-1] <= gap:
            groups[-1].append(int(c))
        else:
            groups.append([int(c)])
    return [int(np.mean(g)) for g in groups]


def detect_table_geometry(gray: np.ndarray, header_y_band: tuple[int, int] | None = None):
    gray = deskew_image(gray)
    H, W = gray.shape
    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    h_close = cv2.morphologyEx(
        bin_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
    )
    v_close = cv2.morphologyEx(
        bin_inv, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
    )

    h_lines_img = cv2.morphologyEx(
        h_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 16, 1))
    )
    v_lines_img = cv2.morphologyEx(
        v_close, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 14))
    )

    h_proj = np.sum(h_lines_img > 0, axis=1)
    y_lines = group_1d(np.where(h_proj > W * 0.30)[0], gap=10)

    v_proj_full = np.sum(v_lines_img > 0, axis=0)
    full_v = group_1d(np.where(v_proj_full > H * 0.18)[0], gap=12)

    true_x_lines = []
    if header_y_band is not None:
        hy0, hy1 = header_y_band
        hdr_strip = v_close[hy0 + 4 : hy1 - 4, :]
        hdr_h = max(1, hdr_strip.shape[0])
        hdr_proj = np.sum(hdr_strip > 0, axis=0)
        true_x_lines = group_1d(np.where(hdr_proj > hdr_h * 0.65)[0], gap=12)

    return gray, bin_inv, y_lines, full_v, true_x_lines


def run_standard_ocr(img_gray: np.ndarray) -> list[tuple[float, float, str]]:
    rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    engine = get_ocr_engine()
    res = engine(rgb)

    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if boxes is None and isinstance(res, tuple) and res[0]:
        boxes = [item[0] for item in res[0]]
        txts = [item[1] for item in res[0]]

    items = []
    if boxes is not None and txts is not None:
        for box, raw_txt in zip(boxes, txts):
            txt = str(raw_txt).translate(DEVANAGARI_DIGITS).strip()
            if not txt:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            items.append(((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, txt))
    return items


def ocr_page_cells_in_strips(
    gray: np.ndarray,
    bin_inv: np.ndarray,
    row_bands: list[tuple[int, int]],
    col_edges: list[int],
    batch_rows: int = 10,
) -> list[list[str]]:
    n_rows = len(row_bands)
    n_cols = len(col_edges) - 1
    grid_texts = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    if n_rows == 0 or n_cols <= 0:
        return grid_texts

    SLOT_W = 140
    SLOT_H = 56

    for start_r in range(0, n_rows, batch_rows):
        chunk_bands = row_bands[start_r : start_r + batch_rows]
        chunk_n = len(chunk_bands)
        canvas_h = chunk_n * SLOT_H + 30
        canvas_w = n_cols * SLOT_W + 30
        canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)

        has_any_ink = False
        for local_r, (y0, y1) in enumerate(chunk_bands):
            pad_y = 4 if (y1 - y0) > 18 else 2
            cy0, cy1 = max(0, y0 + pad_y), min(gray.shape[0], y1 - pad_y)
            if cy1 <= cy0:
                continue

            for c_idx in range(n_cols):
                x0, x1 = col_edges[c_idx], col_edges[c_idx + 1]
                pad_x = 5 if (x1 - x0) > 18 else 2
                cx0, cx1 = max(0, x0 + pad_x), min(gray.shape[1], x1 - pad_x)
                if cx1 <= cx0:
                    continue

                ink_crop = bin_inv[cy0:cy1, cx0:cx1]
                if float(np.mean(ink_crop > 0)) < 0.012:
                    continue

                cell_gray = gray[cy0:cy1, cx0:cx1]
                scale = min(
                    1.65,
                    (SLOT_W - 24) / max(1, cell_gray.shape[1]),
                    (SLOT_H - 16) / max(1, cell_gray.shape[0]),
                )
                scale = max(1.0, scale)
                up = cv2.resize(cell_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                uh, uw = up.shape

                px = c_idx * SLOT_W + 15
                py = local_r * SLOT_H + 15
                canvas[py : py + uh, px : px + uw] = up
                has_any_ink = True

        if not has_any_ink:
            continue

        hits = run_standard_ocr(canvas)
        slot_buckets: dict[tuple[int, int], list[tuple[float, str]]] = {}
        for xc, yc, txt in hits:
            c = int(xc // SLOT_W)
            lr = int(yc // SLOT_H)
            if 0 <= lr < chunk_n and 0 <= c < n_cols:
                slot_buckets.setdefault((start_r + lr, c), []).append((xc, txt))

        for (r, c), items in slot_buckets.items():
            items.sort(key=lambda x: x[0])
            grid_texts[r][c] = " ".join(it[1] for it in items).strip()

    return grid_texts


def ocr_header_box(gray: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> str:
    cy0, cy1 = max(0, y0 + 3), min(gray.shape[0], y1 - 3)
    cx0, cx1 = max(0, x0 + 3), min(gray.shape[1], x1 - 3)
    if cy1 <= cy0 or cx1 <= cx0:
        return ""
    crop = gray[cy0:cy1, cx0:cx1]
    up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)

    hits = run_standard_ocr(padded)
    hits.sort(key=lambda item: (round(item[1] / 14.0), item[0]))
    raw = " ".join(to_english_upper(item[2]) for item in hits if item[2].strip())
    return re.sub(r"\s+", " ", raw).strip()


SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789")


def parse_cell_int(raw: str) -> int:
    if not raw:
        return 0
    s = raw.translate(DEVANAGARI_DIGITS).translate(SUPERSCRIPT_DIGITS).strip().replace(",", "").replace(" ", "")
    if s in ("-", "—", "–", "•", ".", "D", "O", "o", "Q", "°", "NIL", "Nil", "nil"):
        return 0
    s_num = (
        s.replace("O", "0")
        .replace("o", "0")
        .replace("D", "0")
        .replace("Q", "0")
        .replace("l", "1")
        .replace("I", "1")
        .replace("|", "1")
        .replace("S", "5")
        .replace("B", "8")
    )
    digits = "".join(ch for ch in s_num if "0" <= ch <= "9")
    return int(digits) if digits else 0


def clean_station_id(c0: str, c1: str) -> str:
    for raw in (c1, c0):
        norm = raw.translate(DEVANAGARI_DIGITS).translate(SUPERSCRIPT_DIGITS).strip()
        m = re.search(r"\b([0-9]{1,4}[A-Za-z]?)\b", norm)
        if m:
            return m.group(1).upper()
    norm_all = (c1 or c0).translate(DEVANAGARI_DIGITS).translate(SUPERSCRIPT_DIGITS)
    digits = "".join(ch for ch in norm_all if "0" <= ch <= "9")
    return digits


def is_index_subheader_row(cells: list[str]) -> bool:
    nums = [parse_cell_int(c) for c in cells if parse_cell_int(c) > 0]
    if len(nums) < 8:
        return False
    inc_pairs = sum(1 for a, b in zip(nums, nums[1:]) if b - a in (1, 2))
    return inc_pairs >= len(nums) - 2 and nums[0] <= 5 and nums[-1] <= 35


def _page_rows_need_vision(page_booths: list[dict]) -> bool:
    if SCAN_ALL_PAGES_WITH_VISION:
        return True
    if not page_booths:
        return True
    for b in page_booths:
        c_sum = sum(b["candidate_votes"])
        calc_total = c_sum + b["rejected_votes"] + b["nota_votes"]
        if b["row_total"] > 0 and calc_total != b["row_total"]:
            return True
        if b["valid_col"] > 0 and c_sum != b["valid_col"]:
            return True
        if not b["polling_station_no"] or not re.match(r"^\d{1,4}[A-Z]?$", str(b["polling_station_no"])):
            return True
    return False


def parse_pdf_form20(pdf_path: Path, master_lookup: dict) -> tuple[dict, list[dict], str, int, list[dict]]:
    doc = pymupdf.open(str(pdf_path))
    m_ac = re.match(r"^(\d+)", pdf_path.name)
    ac_num = m_ac.group(1) if m_ac else "UNKNOWN"
    ac_header = f"{ac_num}-ASSEMBLY ELECTION"
    total_electors = ""

    p1_gray_raw = get_page_image_gray(doc[0])
    p1_gray, p1_bin, p1_yl, p1_full_v, _ = detect_table_geometry(p1_gray_raw)

    row_heights = [p1_yl[i + 1] - p1_yl[i] for i in range(len(p1_yl) - 1)]
    med_h = float(np.median(row_heights)) if row_heights else 24.0
    data_indices = [i for i, h in enumerate(row_heights) if abs(h - med_h) <= 6]
    first_data_idx = data_indices[0] if data_indices else 2
    cand_hdr_band = (p1_yl[max(0, first_data_idx - 1)], p1_yl[first_data_idx])

    p1_gray, p1_bin, p1_yl, p1_full_v, template_x_cols = detect_table_geometry(
        p1_gray_raw, header_y_band=cand_hdr_band
    )
    if len(template_x_cols) < 6:
        template_x_cols = p1_full_v

    p1_x_left, p1_x_right = template_x_cols[0], template_x_cols[-1]
    p1_x_span = max(1.0, float(p1_x_right - p1_x_left))
    rel_x_ratios = [(x - p1_x_left) / p1_x_span for x in template_x_cols]

    top_crop = p1_gray[: max(10, p1_yl[0] - 5), :]
    top_hits = run_standard_ocr(top_crop)
    for _, _, raw_t in top_hits:
        up = to_english_upper(raw_t)
        if "ELECTOR" in up:
            nums = re.findall(r"\d{4,7}", up.replace(",", ""))
            if nums:
                total_electors = int(nums[-1])
        if ("SEGMENT" in up or "ASSEMBLY" in up or "CONSTITUNCY" in up) and "-" in up:
            m_seg = re.search(r"(\d+\s*-\s*[A-Z\s]+)", up)
            if m_seg:
                ac_header = f"{m_seg.group(1).strip()} ASSEMBLY ELECTION"

    num_total_cols = len(template_x_cols) - 1
    num_cands = max(1, num_total_cols - 7)
    extracted_names = []
    for c in range(2, 2 + num_cands):
        cname = ocr_header_box(
            p1_gray, cand_hdr_band[0], cand_hdr_band[1], template_x_cols[c], template_x_cols[c + 1]
        )
        extracted_names.append(cname if cname else f"CANDIDATE {c - 1}")

    if ac_num in master_lookup and len(master_lookup[ac_num]["names"]) == num_cands:
        cand_names = master_lookup[ac_num]["names"]
        cand_parties = master_lookup[ac_num]["parties"]
    else:
        cand_names = extracted_names
        cand_parties = ["IND"] * num_cands

        if headers_look_garbled(cand_names) or SCAN_ALL_PAGES_WITH_VISION:
            hdr_png = TEMP_PAGES_DIR / ac_num / "page1_header.png"
            hdr_png.parent.mkdir(parents=True, exist_ok=True)
            hdr_crop = p1_gray[: min(p1_gray.shape[0], cand_hdr_band[1] + 25), :]
            cv2.imwrite(str(hdr_png), hdr_crop)
            print(f"  [VISION-HEADERS] Extracting clean English candidate names for {pdf_path.name}...")
            try:
                hdr_data, used_provider = vision_extract_headers(str(hdr_png), num_cands)
                print(f"    -> Headers extracted via {used_provider}")
                if hdr_data.assembly_name_en:
                    ac_header = hdr_data.assembly_name_en.strip().upper()
                if hdr_data.total_electors and not total_electors:
                    total_electors = hdr_data.total_electors
                if hdr_data.candidate_names_en:
                    clean_names = [n.strip().upper() for n in hdr_data.candidate_names_en[:num_cands]]
                    while len(clean_names) < num_cands:
                        clean_names.append(f"CANDIDATE {len(clean_names) + 1}")
                    cand_names = clean_names
            except Exception as exc:
                print(f"  [VISION-HEADERS-WARN] Header cascade failed: {exc}")

    page_images: dict[int, np.ndarray] = {}
    per_page_raw_rows: dict[int, list[tuple[list[str], tuple[int, int, int, int]]]] = {}
    official_summary_row = None

    for p_idx in range(len(doc)):
        page_no = p_idx + 1
        print(f"  [GRID-OCR] Processing page {page_no}/{len(doc)}...")
        gray_raw = p1_gray_raw if p_idx == 0 else get_page_image_gray(doc[p_idx])
        gray, bin_inv, yl, full_v, _ = detect_table_geometry(gray_raw)
        page_images[page_no] = gray

        if len(yl) < 2:
            per_page_raw_rows[page_no] = []
            continue

        if len(full_v) >= 2:
            cur_left, cur_right = full_v[0], full_v[-1]
        else:
            cur_left, cur_right = p1_x_left, p1_x_right
        cur_span = max(1.0, float(cur_right - cur_left))
        page_x_cols = [int(round(cur_left + r * cur_span)) for r in rel_x_ratios]

        r_heights = [yl[i + 1] - yl[i] for i in range(len(yl) - 1)]
        if p_idx < len(doc) - 1:
            uniform_indices = [i for i, h in enumerate(r_heights) if abs(h - med_h) <= 6]
            data_row_indices = uniform_indices[1:] if len(uniform_indices) > 1 else uniform_indices
        else:
            data_row_indices = [i for i in range(3, len(r_heights)) if r_heights[i] >= 16]

        row_bands = [(yl[i], yl[i + 1]) for i in data_row_indices]
        page_grid = ocr_page_cells_in_strips(gray, bin_inv, row_bands, page_x_cols, batch_rows=10)
        page_entries = []
        for band_idx, cell_texts in enumerate(page_grid):
            y0, y1 = row_bands[band_idx]
            page_entries.append((cell_texts, (y0, y1, page_x_cols[0], page_x_cols[-1])))
        per_page_raw_rows[page_no] = page_entries

    doc.close()

    per_page_booths: dict[int, list[dict]] = {}
    for page_no, entries in per_page_raw_rows.items():
        p_booths = []
        for cells, crop_rect in entries:
            if is_index_subheader_row(cells):
                continue

            c0_up = to_english_upper(cells[0])
            c1_up = to_english_upper(cells[1])
            row_label = f"{c0_up} {c1_up}"

            if any(k in row_label for k in ("TOTAL", "EVM", "POSTAL", "POLLED", "RECORDED")):
                vals = [parse_cell_int(cells[c]) for c in range(2, num_total_cols)]
                if sum(vals[:num_cands]) > 0 and ("EVM" in row_label or official_summary_row is None):
                    official_summary_row = vals
                continue

            st_id = clean_station_id(cells[0], cells[1])
            if not st_id:
                continue

            num_vals = [parse_cell_int(cells[c]) for c in range(2, num_total_cols)]
            c_votes = num_vals[:num_cands]
            valid_col = num_vals[num_cands]
            rej_col = num_vals[num_cands + 1]
            nota_col = num_vals[num_cands + 2]
            tot_col = num_vals[num_cands + 3]
            tend_col = num_vals[num_cands + 4] if (num_cands + 4) < len(num_vals) else 0

            if sum(c_votes) > 15000:
                if official_summary_row is None:
                    official_summary_row = num_vals
                continue

            p_booths.append({
                "page_no": page_no,
                "crop_rect": crop_rect,
                "polling_station_no": st_id,
                "candidate_votes": c_votes,
                "valid_col": valid_col,
                "rejected_votes": rej_col,
                "nota_votes": nota_col,
                "row_total": tot_col,
                "tendered_votes": tend_col,
            })
        per_page_booths[page_no] = p_booths

    # Scan EVERY page through Gemini -> Groq -> Ollama cascade
    models_used = set()
    for page_no in sorted(page_images.keys()):
        if _page_rows_need_vision(per_page_booths.get(page_no, [])):
            page_png = TEMP_PAGES_DIR / ac_num / f"page_{page_no}.png"
            page_png.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(page_png), page_images[page_no])
            print(f"  [VISION-SCAN] Scanning page {page_no}/{len(page_images)} of {pdf_path.name}...")
            try:
                gem_data, used_provider = vision_extract_page(str(page_png), num_cands)
                models_used.add(used_provider)
                print(f"    -> Page {page_no} completed via {used_provider} ({len(gem_data.booths)} rows)")

                if gem_data.evm_totals and len(gem_data.evm_totals) >= num_cands:
                    official_summary_row = [int(x) for x in gem_data.evm_totals]

                if gem_data.booths:
                    h_img, w_img = page_images[page_no].shape
                    replaced = []
                    for gb in gem_data.booths:
                        votes = [int(v) for v in gb.candidate_votes[:num_cands]]
                        if len(votes) < num_cands:
                            votes.extend([0] * (num_cands - len(votes)))
                        replaced.append({
                            "page_no": page_no,
                            "crop_rect": (0, h_img, 0, w_img),
                            "polling_station_no": str(gb.polling_station_no).strip(),
                            "candidate_votes": votes,
                            "valid_col": int(gb.valid_votes),
                            "rejected_votes": int(gb.rejected_votes),
                            "nota_votes": int(gb.nota_votes),
                            "row_total": int(gb.total_votes),
                            "tendered_votes": int(gb.tendered_votes),
                        })
                    per_page_booths[page_no] = replaced
            except Exception as exc:
                print(f"  [VISION-WARN] Page {page_no} failed across all models: {exc}")

    booths: list[dict] = []
    for page_no in sorted(per_page_booths.keys()):
        booths.extend(per_page_booths[page_no])

    # 2D Cross-Footing Auto-Repair
    repairs = 0
    official_cand_totals = official_summary_row[:num_cands] if official_summary_row else None
    official_nota_total = (
        official_summary_row[num_cands + 2]
        if (official_summary_row and len(official_summary_row) > num_cands + 2)
        else None
    )

    if official_cand_totals:
        col_diffs = [
            sum(b["candidate_votes"][c] for b in booths) - official_cand_totals[c]
            for c in range(num_cands)
        ]
        for b in booths:
            c_sum = sum(b["candidate_votes"])
            row_diff = (
                c_sum - b["valid_col"]
                if b["valid_col"] > 0
                else ((c_sum + b["rejected_votes"] + b["nota_votes"]) - b["row_total"])
            )
            if row_diff != 0:
                for c in range(num_cands):
                    if col_diffs[c] == row_diff and (b["candidate_votes"][c] - row_diff) >= 0:
                        b["candidate_votes"][c] -= row_diff
                        col_diffs[c] = 0
                        repairs += 1
                        break

    # Flag suspicious / failed rows and export cropped images
    seen_ids = set()
    flagged_rows = []
    ac_crop_dir = REVIEW_CROPS_DIR / ac_num

    for idx, b in enumerate(booths, start=1):
        calc_valid = sum(b["candidate_votes"])
        calc_total = calc_valid + b["rejected_votes"] + b["nota_votes"]
        reasons = []

        if b["row_total"] > 0 and calc_total != b["row_total"]:
            reasons.append(f"Total mismatch (calc={calc_total}, sheet={b['row_total']})")
        if b["valid_col"] > 0 and calc_valid != b["valid_col"]:
            reasons.append(f"Valid mismatch (calc={calc_valid}, sheet={b['valid_col']})")
        if b["polling_station_no"] in seen_ids:
            reasons.append(f"Duplicate booth ID {b['polling_station_no']}")
        seen_ids.add(b["polling_station_no"])

        if reasons:
            ac_crop_dir.mkdir(parents=True, exist_ok=True)
            pno = b["page_no"]
            y0, y1, x0, x1 = b["crop_rect"]
            crop_path = ""
            if pno in page_images:
                p_img = page_images[pno]
                pad_top = max(0, y0 - 18)
                pad_bot = min(p_img.shape[0], y1 + 18)
                pad_left = max(0, x0 - 10)
                pad_right = min(p_img.shape[1], x1 + 10)
                row_crop = p_img[pad_top:pad_bot, pad_left:pad_right]
                if row_crop.size > 0:
                    crop_file = ac_crop_dir / f"p{pno}_row{idx}_booth{b['polling_station_no']}.png"
                    cv2.imwrite(str(crop_file), row_crop)
                    crop_path = str(crop_file)

            flagged_rows.append({
                "source_file": pdf_path.name,
                "ac_num": ac_num,
                "excel_row": 8 + idx,
                "booth_id": b["polling_station_no"],
                "page_no": pno,
                "reasons": " | ".join(reasons),
                "calc_valid": calc_valid,
                "calc_total": calc_total,
                "sheet_total": b["row_total"],
                "crop_image": crop_path,
            })

    row_ok = all(
        sum(b["candidate_votes"]) + b["rejected_votes"] + b["nota_votes"] == b["row_total"]
        for b in booths
    )
    col_diffs_summary = []
    col_ok = True
    if official_cand_totals:
        for c in range(num_cands):
            extracted_sum = sum(b["candidate_votes"][c] for b in booths)
            diff = extracted_sum - official_cand_totals[c]
            if diff != 0:
                col_ok = False
                col_diffs_summary.append(
                    f"{cand_names[c]}: extracted={extracted_sum}, official={official_cand_totals[c]} (diff={diff:+d})"
                )
        if official_nota_total is not None:
            ext_nota = sum(b["nota_votes"] for b in booths)
            if ext_nota != official_nota_total:
                col_ok = False
                col_diffs_summary.append(
                    f"NOTA: extracted={ext_nota}, official={official_nota_total} (diff={ext_nota - official_nota_total:+d})"
                )

    status = "PASS" if (booths and row_ok and col_ok and not flagged_rows) else "REVIEW_REQUIRED"

    meta = {
        "ac_num": ac_num,
        "ac_header": ac_header,
        "total_electors": total_electors,
        "source_file": pdf_path.name,
        "candidates": cand_names,
        "parties": cand_parties,
        "col_diffs": col_diffs_summary,
        "models_used": ", ".join(sorted(models_used)) if models_used else "local-rapidocr",
    }
    return meta, booths, status, repairs, flagged_rows


def write_form20_excel(
    out_path: Path, meta: dict, booths: list[dict], status: str, repairs: int, flagged_rows: list[dict]
):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Form20"

    cands = meta["candidates"]
    n_cands = len(cands)
    last_col = 2 + n_cands + 5

    thin = Side(border_style="thin", color="BFBFBF")
    grid_border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(fill_type="solid", fgColor="D9E1F2")
    total_fill = PatternFill(fill_type="solid", fgColor="EDEDED")
    flag_fill = PatternFill(fill_type="solid", fgColor="FCE4D6")

    banner_lines = [
        "FORM 20",
        "FINAL RESULT SHEET",
        "ELECTION TO THE HOUSE OF PARLIAMENT CONSTITUENCY",
        f"Total No. of Electors in Assembly Constituency/segment .... {meta['total_electors']}",
        f"Name of Assembly/segment ... {meta['ac_header']}",
        f"Source file: {meta['source_file']} | Status: {status}",
    ]
    for r_idx, text in enumerate(banner_lines, start=1):
        cell = ws.cell(r_idx, 1, text)
        cell.font = Font(bold=True, size=12 if r_idx <= 2 else 10)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=last_col)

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
        col_i = 3 + n_cands + idx
        ws.cell(7, col_i, title)
        ws.merge_cells(start_row=7, start_column=col_i, end_row=8, end_column=col_i)

    ws.cell(8, 1, "Serial No.")
    ws.cell(8, 2, "Polling Station No")
    for idx, cname in enumerate(cands):
        ws.cell(8, 3 + idx, cname)

    ws.row_dimensions[7].height = 24
    ws.row_dimensions[8].height = 38
    for r in (7, 8):
        for c in range(1, last_col + 1):
            cell = ws.cell(r, c)
            cell.font = Font(bold=True, size=10)
            cell.fill = header_fill
            cell.border = grid_border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    flagged_excel_rows = {f["excel_row"] for f in flagged_rows}

    for idx, b in enumerate(booths, start=1):
        r = 8 + idx
        valid_votes = sum(b["candidate_votes"])
        total_votes = valid_votes + b["rejected_votes"] + b["nota_votes"]
        ps_no = int(b["polling_station_no"]) if str(b["polling_station_no"]).isdigit() else b["polling_station_no"]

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
        is_row_flagged = r in flagged_excel_rows
        for c_idx, val in enumerate(row_values, start=1):
            cell = ws.cell(r, c_idx, val)
            cell.border = grid_border
            if c_idx <= 2:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")
                cell.number_format = "#,##0"
            if is_row_flagged:
                cell.fill = flag_fill

    end_row = 8 + len(booths)
    for offset, label in enumerate(["Total EVM Votes", "Total Votes Polled"], start=1):
        tr = end_row + offset
        ws.cell(tr, 1, label).font = Font(bold=True)
        ws.merge_cells(start_row=tr, start_column=1, end_row=tr, end_column=2)
        ws.cell(tr, 1).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(tr, 1).fill = total_fill
        ws.cell(tr, 1).border = grid_border
        ws.cell(tr, 2).fill = total_fill
        ws.cell(tr, 2).border = grid_border

        for c in range(3, last_col + 1):
            col_ltr = openpyxl.utils.get_column_letter(c)
            cell = ws.cell(tr, c, f"=SUM({col_ltr}9:{col_ltr}{end_row})")
            cell.font = Font(bold=True)
            cell.fill = total_fill
            cell.border = grid_border
            cell.alignment = Alignment(horizontal="right", vertical="center")
            cell.number_format = "#,##0"

    ws.freeze_panes = "C9"
    ws.column_dimensions["A"].width = 10.0
    ws.column_dimensions["B"].width = 18.0
    for c in range(3, last_col + 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(c)].width = 15.0

    vs = wb.create_sheet("Validation")
    cand_list_str = ", ".join(f"{n} ({p})" for n, p in zip(cands, meta["parties"]))
    flagged_summary = (
        ", ".join(f"Row {f['excel_row']} (Booth {f['booth_id']})" for f in flagged_rows[:30])
        if flagged_rows
        else "None"
    )
    col_diff_text = " | ".join(meta["col_diffs"]) if meta.get("col_diffs") else "All matched (or no official summary row)"
    audit_lines = [
        f"Source: {meta['source_file']}",
        f"Vision models used: {meta.get('models_used', 'N/A')}",
        f"Booth rows extracted: {len(booths)}",
        f"Candidates ({n_cands}): {cand_list_str}",
        f"Row-level check: sum(candidates)==Total Valid AND Valid+Rejected+NOTA==Total (OCR repairs: {repairs})",
        f"Column-level reconciliation: {col_diff_text}",
        f"Flagged rows ({len(flagged_rows)}): {flagged_summary}",
        f"Validation: {status} ({len(booths)} booth rows)",
    ]
    for r_idx, line in enumerate(audit_lines, start=1):
        vs.cell(r_idx, 1, line)
    vs.column_dimensions["A"].width = 120.0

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
        for row in conn.execute("SELECT filename FROM jobs WHERE status = 'PASS'")
    }
    all_pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    pending_pdfs = [p for p in all_pdfs if p.name not in completed]

    print(f"Total PDFs: {len(all_pdfs)} | Passed: {len(completed)} | Remaining: {len(pending_pdfs)}")
    if not pending_pdfs:
        return

    all_flagged = []
    for pdf_path in pending_pdfs:
        fname = pdf_path.name
        print(f"[START] Extracting {fname}...")
        try:
            meta, booths, status, repairs, flagged_rows = parse_pdf_form20(pdf_path, master_lookup)
            out_name = f"{meta['ac_num']}.xlsx" if meta["ac_num"] != "UNKNOWN" else f"{pdf_path.stem}.xlsx"
            out_path = OUTPUT_DIR / out_name

            write_form20_excel(out_path, meta, booths, status, repairs, flagged_rows)
            all_flagged.extend(flagged_rows)

            conn.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                (fname, status, len(booths), repairs, str(out_path), ""),
            )
            conn.commit()
            print(
                f"[DONE] {fname} -> {out_name} | Booths: {len(booths)} | "
                f"Flagged: {len(flagged_rows)} | Repairs: {repairs} | Status: {status}"
            )
        except Exception as e:
            conn.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
                (fname, "FAILED", 0, 0, "", str(e)),
            )
            conn.commit()
            print(f"[FAIL] {fname}: {e}")

    if all_flagged:
        df_flags = pd.DataFrame(all_flagged)
        if REVIEW_QUEUE_CSV.exists():
            df_prev = pd.read_csv(REVIEW_QUEUE_CSV)
            df_flags = pd.concat([df_prev, df_flags], ignore_index=True).drop_duplicates(
                subset=["source_file", "excel_row", "reasons"]
            )
        df_flags.to_csv(REVIEW_QUEUE_CSV, index=False)
        print(f"Flagged rows saved to {REVIEW_QUEUE_CSV} (crops in {REVIEW_CROPS_DIR})")

    df_audit = pd.read_sql_query("SELECT * FROM jobs ORDER BY filename", conn)
    df_audit.to_csv(OUTPUT_DIR / "_batch_audit_report.csv", index=False)
    print("\nBatch complete. Audit report saved to data/output_excel/_batch_audit_report.csv")


if __name__ == "__main__":
    main()