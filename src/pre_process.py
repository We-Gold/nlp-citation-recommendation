# Instructions:
# $ uv run src/pre_process.py
# 
# 1. Generates the cleaned parquet files for works.parquet, work_related.parquet, and work_references.parquet
# 2. Places them in full_dataset/clean
# 3. Tokenizes title and abstract from each work using the TOKENIZER_NAME (Using on that is supposed to be better SPECTER2 embedding later)
# 4. Saved tokenized works in the same clean folder
#
# HuggingFace downloaded stuff for tokenizing is saved to C:\Users\<you>\.cache\huggingface on Windows automatically


from pathlib import Path
import duckdb
from datasets import Dataset
from transformers import AutoTokenizer

# ---------------- Settings ----------------
DATA_PATH = Path("data/processed/full_dataset")   # folder holding the original tables
OUT_PATH = DATA_PATH / "clean"                    # where cleaned files are written
FILTER_CITING_SIDE = True   # also drop rows where the citing work_id isn't in works,
                            # and recount cited_by_count from the cleaned references
                            # I assume this isnt needed but just incase its here
TOKENIZER_NAME = "allenai/specter2_base"
MAX_LENGTH = 512
NUM_PROC = 8

OUT_PATH.mkdir(parents=True, exist_ok=True)

def src(name):  # input file path, in the form DuckDB expects
    return (DATA_PATH / name).as_posix()

def dst(name):  # output file path
    return (OUT_PATH / name).as_posix()

WORKS = src("works.parquet")
REFS = src("work_references.parquet")
RELATED = src("work_related.parquet")

WORKS_CLEAN = dst("works_clean.parquet")
REFS_CLEAN = dst("work_references_clean.parquet")
RELATED_CLEAN = dst("work_related_clean.parquet")
TOKENIZED = dst("works_tokenized.parquet")



def clean_data():
    # 1. Clean reference and related tables
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")

    citing_filter = f"SEMI JOIN read_parquet('{WORKS}') w2 ON r.work_id = w2.work_id" if FILTER_CITING_SIDE else ""

    con.execute(f"""
        COPY (
            SELECT r.*
            FROM read_parquet('{REFS}') r
            SEMI JOIN read_parquet('{WORKS}') w ON r.referenced_work_id = w.work_id
            {citing_filter}
        ) TO '{REFS_CLEAN}' (FORMAT parquet)
    """)

    con.execute(f"""
        COPY (
            SELECT r.*
            FROM read_parquet('{RELATED}') r
            SEMI JOIN read_parquet('{WORKS}') w ON r.related_work_id = w.work_id
            {citing_filter}
        ) TO '{RELATED_CLEAN}' (FORMAT parquet)
    """)

    # 2. Update counts in works (values only, schema unchanged)
    types = dict(con.execute(f"""
        SELECT column_name, column_type
        FROM (DESCRIBE SELECT * FROM read_parquet('{WORKS}'))
    """).fetchall())
    ref_type = types["referenced_works_count"]
    cb_type = types["cited_by_count"]

    replace_parts = [f"CAST(coalesce(c.n, 0) AS {ref_type}) AS referenced_works_count"]
    cited_by_join = ""
    if FILTER_CITING_SIDE:
        replace_parts.append(f"CAST(coalesce(cb.n, 0) AS {cb_type}) AS cited_by_count")
        cited_by_join = f"""
            LEFT JOIN (
                SELECT referenced_work_id AS work_id, count(DISTINCT work_id) AS n
                FROM read_parquet('{REFS_CLEAN}')
                GROUP BY 1
            ) cb ON w.work_id = cb.work_id
        """
    replace_clause = ", ".join(replace_parts)

    con.execute(f"""
        COPY (
            SELECT w.* REPLACE ({replace_clause})
            FROM read_parquet('{WORKS}') w
            LEFT JOIN (
                SELECT work_id, count(DISTINCT referenced_work_id) AS n
                FROM read_parquet('{REFS_CLEAN}')
                GROUP BY work_id
            ) c ON w.work_id = c.work_id
            {cited_by_join}
        ) TO '{WORKS_CLEAN}' (FORMAT parquet)
    """)

    # 3. Sanity checks for what changed in the cleaned dataset
    print("References: before vs after")
    con.sql(f"""
        SELECT
        (SELECT count(*) FROM read_parquet('{REFS}'))       AS refs_before,
        (SELECT count(*) FROM read_parquet('{REFS_CLEAN}')) AS refs_after
    """).show()

    print("Related: before vs after")
    con.sql(f"""
        SELECT
        (SELECT count(*) FROM read_parquet('{RELATED}'))       AS related_before,
        (SELECT count(*) FROM read_parquet('{RELATED_CLEAN}')) AS related_after
    """).show()

    print("Count changes vs the original works table:")
    con.sql(f"""
        SELECT
        count(*) FILTER (WHERE n.referenced_works_count IS DISTINCT FROM o.referenced_works_count) AS referenced_works_count_changed,
        count(*) FILTER (WHERE n.cited_by_count IS DISTINCT FROM o.cited_by_count)                 AS cited_by_count_changed,
        count(*) FILTER (WHERE n.referenced_works_count = 0)                                       AS works_with_zero_refs
        FROM read_parquet('{WORKS_CLEAN}') n
        JOIN read_parquet('{WORKS}') o USING (work_id)
    """).show()

    con.close()

def tokenize_data():
    # Tokenize (title + abstract) with the SPECTER2 tokenizer ----------------
    
    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    ds = Dataset.from_parquet(WORKS_CLEAN, columns=["work_id", "title", "abstract"])

    def encode(batch):
        texts = [f"{t or ''}{tok.sep_token}{a or ''}" for t, a in zip(batch["title"], batch["abstract"])]
        out = tok(texts, truncation=True, max_length=MAX_LENGTH)
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"]}

    ds = ds.map(encode, batched=True, batch_size=1000, num_proc=NUM_PROC)
    ds.to_parquet(TOKENIZED)
    print(ds)

#Inspect a certain number of rows in the dataset (0 index), limiting tokens shown to a certain amount
def inspect_rows(start, end, path=TOKENIZED, preview_tokens=15):
    ids_expr = f"input_ids[1:{preview_tokens}]"
    mask_expr = f"attention_mask[1:{preview_tokens}]"

    rows = duckdb.execute(f"""
        SELECT work_id,
               left(title, 80)    AS title,
               len(input_ids)     AS n_tokens,
               {ids_expr}         AS input_ids,
               {mask_expr}        AS attention_mask
        FROM read_parquet('{path}')
        LIMIT {end - start} OFFSET {start}
    """).fetchall()

    cols = ["work_id", "title", "n_tokens", "token_ids", "attention_mask"]
    for i, row in enumerate(rows, start=start):
        print(f"--- row {i} ---")
        for c, v in zip(cols, row):
            print(f"{c}: {v}")
        print()

    return rows


def main():
    #clean_data() #only needed to call once
    #tokenize_data() #only needed to call once
    inspect_rows(0, 3)


if __name__ == "__main__":
    main()