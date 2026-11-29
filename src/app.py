import time
import duckdb
import streamlit as st
from dotenv import load_dotenv
from google import genai

load_dotenv()
DB_FILE = "data/db/election_booths.duckdb"
client = genai.Client()

st.set_page_config(page_title="Election Booth Analysis", layout="wide")
st.title("Election Booth Analysis — Fast Q&A")


@st.cache_resource
def get_db():
    return duckdb.connect(DB_FILE, read_only=True)


con = get_db()

stats = con.execute(
    "SELECT COUNT(DISTINCT ac_code) AS acs, COUNT(*) AS booths, SUM(total_votes) AS votes FROM booths"
).fetchone()
c1, c2, c3 = st.columns(3)
c1.metric("Constituencies Loaded", f"{stats[0]:,}")
c2.metric("Total Polling Booths", f"{stats[1]:,}")
c3.metric("Total Votes Polled", f"{stats[2]:,}")

SCHEMA_CONTEXT = """
Database: DuckDB (SQL dialect)
Tables:
1. booths(ac_code VARCHAR, ac_name VARCHAR, booth_no VARCHAR, valid_votes INT, rejected_votes INT, nota_votes INT, total_votes INT, winner_candidate VARCHAR, winner_party VARCHAR, margin INT, margin_pct DOUBLE)
2. booth_votes(ac_code VARCHAR, ac_name VARCHAR, booth_no VARCHAR, candidate_name VARCHAR, party VARCHAR, votes INT, vote_share_pct DOUBLE)

Rules:
- ac_code is a string like '103' or '204'.
- ac_name is uppercase like '103-ALIGANJ ASSEMBLY ELECTION'.
- Use ILIKE for partial text matching on ac_name, candidate_name, or party.
- Return ONLY a valid read-only DuckDB SELECT query without markdown fences or explanations.
"""


def generate_sql(question: str) -> str:
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{SCHEMA_CONTEXT}\n\nUser Question: {question}\nSQL Query:",
        config={"temperature": 0.0},
    )
    sql = resp.text.strip().removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
    if not sql.upper().startswith(("SELECT", "WITH")):
        raise ValueError("Only read-only SELECT queries are permitted.")
    return sql


with st.form("qa_form"):
    question = st.text_input(
        "Ask any question across all constituencies and booths:",
        placeholder="e.g., In AC 103, show top 15 booths by winning margin where total_votes > 500",
    )
    submitted = st.form_submit_button("Run Analysis")

if submitted and question:
    try:
        t0 = time.perf_counter()
        sql_query = generate_sql(question)
        df_res = con.execute(sql_query).df()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        st.success(f"Completed in {elapsed_ms:.0f} ms ({len(df_res):,} rows returned)")
        st.dataframe(df_res, use_container_width=True)

        csv_bytes = df_res.to_csv(index=False).encode("utf-8")
        st.download_button("Download Result as CSV", csv_bytes, "query_result.csv", "text/csv")

        with st.expander("View Generated SQL"):
            st.code(sql_query, language="sql")
    except Exception as e:
        st.error(f"Query error: {e}")