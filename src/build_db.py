import re
from pathlib import Path
import duckdb
import openpyxl
import pandas as pd

EXCEL_DIR = Path("data/output_excel")
DB_FILE = Path("data/db/election_booths.duckdb")


def parse_party_map(validation_ws) -> dict[str, str]:
    val_text = str(validation_ws.cell(3, 1).value or "")
    if ":" not in val_text:
        return {}
    entries = val_text.split(":", 1)[1].split(",")
    party_map = {}
    for entry in entries:
        m = re.match(r"^\s*(.+?)\s*\(([^)]+)\)\s*$", entry)
        if m:
            party_map[m.group(1).strip().upper()] = m.group(2).strip().upper()
    return party_map


def parse_workbook(xlsx_path: Path) -> tuple[list[dict], list[dict]]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["Form20"]
    party_map = parse_party_map(wb["Validation"]) if "Validation" in wb.sheetnames else {}

    raw_ac = str(ws.cell(5, 1).value or "")
    ac_name = raw_ac.split("...")[-1].strip() if "..." in raw_ac else xlsx_path.stem
    m = re.match(r"^(\d+)", ac_name)
    ac_code = m.group(1) if m else xlsx_path.stem

    headers = [str(ws.cell(8, c).value or "").strip() for c in range(1, ws.max_column + 1)]
    valid_idx = headers.index("Total of Valid Votes")
    candidates = [h.upper() for h in headers[2:valid_idx]]

    booths_rows, votes_rows = [], []

    for r in range(9, ws.max_row + 1):
        first_cell = ws.cell(r, 1).value
        if first_cell is None or str(first_cell).startswith("Total"):
            break

        booth_no = str(ws.cell(r, 2).value).strip()
        cand_votes = [int(ws.cell(r, 3 + i).value or 0) for i in range(len(candidates))]
        valid_votes = int(ws.cell(r, valid_idx + 1).value or 0)
        rejected_votes = int(ws.cell(r, valid_idx + 2).value or 0)
        nota_votes = int(ws.cell(r, valid_idx + 3).value or 0)
        total_votes = int(ws.cell(r, valid_idx + 4).value or 0)

        ranked = sorted(zip(candidates, cand_votes), key=lambda x: x[1], reverse=True)
        winner_cand, winner_votes = ranked[0] if ranked else ("", 0)
        runner_votes = ranked[1][1] if len(ranked) > 1 else 0
        margin = winner_votes - runner_votes
        margin_pct = round((margin / valid_votes * 100), 2) if valid_votes > 0 else 0.0

        booths_rows.append({
            "ac_code": ac_code,
            "ac_name": ac_name,
            "booth_no": booth_no,
            "valid_votes": valid_votes,
            "rejected_votes": rejected_votes,
            "nota_votes": nota_votes,
            "total_votes": total_votes,
            "winner_candidate": winner_cand,
            "winner_party": party_map.get(winner_cand, "IND"),
            "margin": margin,
            "margin_pct": margin_pct,
        })

        for cname, v in zip(candidates, cand_votes):
            share_pct = round((v / valid_votes * 100), 2) if valid_votes > 0 else 0.0
            votes_rows.append({
                "ac_code": ac_code,
                "ac_name": ac_name,
                "booth_no": booth_no,
                "candidate_name": cname,
                "party": party_map.get(cname, "IND"),
                "votes": v,
                "vote_share_pct": share_pct,
            })

    return booths_rows, votes_rows


def main():
    all_booths, all_votes = [], []
    xlsx_files = sorted(EXCEL_DIR.glob("*.xlsx"))
    if not xlsx_files:
        print("No .xlsx files found in data/output_excel/")
        return

    print(f"Ingesting {len(xlsx_files)} Excel files into DuckDB...")
    for f in xlsx_files:
        b_rows, v_rows = parse_workbook(f)
        all_booths.extend(b_rows)
        all_votes.extend(v_rows)

    df_booths = pd.DataFrame(all_booths)
    df_votes = pd.DataFrame(all_votes)

    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_FILE))
    con.execute("CREATE OR REPLACE TABLE booths AS SELECT * FROM df_booths")
    con.execute("CREATE OR REPLACE TABLE booth_votes AS SELECT * FROM df_votes")
    con.execute("CREATE INDEX idx_booths_ac ON booths(ac_code)")
    con.execute("CREATE INDEX idx_votes_ac_party ON booth_votes(ac_code, party)")
    con.close()

    print(f"Done! Loaded {len(df_booths):,} booths and {len(df_votes):,} candidate-booth rows into {DB_FILE}")


if __name__ == "__main__":
    main()