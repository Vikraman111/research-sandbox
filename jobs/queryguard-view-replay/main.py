#!/usr/bin/env python3
"""QueryGuard: zero-model-call compatibility-view replay (Idea #7).

Follows the team's 5-step fix (zephyrhacker, 2026-12-17):
 1. Detect semantic changes: value diff of every column of every table between the before/after
    snapshots, plus replay of saved queries on both snapshots (stale-query detection).
 2. Discover where the original meaning moved: direct column, affine transform, sum/difference of two
    columns, join to a new table (deterministic search; no training, no model calls).
 3. Build compatibility views that expose the ORIGINAL schema and map to the new data.
 4. Verify: a mapping is accepted only if it reproduces the old values on the discovery half AND the
    held-out half of aligned rows; then differential execution of saved queries on two independently
    migrated copies (instance A and B, different migration constants).
 5. Reuse the original verified examples and prompts unchanged: the cached condition-A predictions
    (run queryguard-bird-pilot-20261217-2112) are replayed as-is.

Interfaces compared on each migrated copy:
  raw   = migrated physical DB, unchanged SQL (stale behaviour)
  known = views from the KNOWN migration mapping (oracle baseline, labelled)
  auto  = views from AUTOMATICALLY discovered mappings (uses only the two DB files)
Families: copy (the pilot's migration), unit (x100 / x1000), split (base + extra), moved (side table).
Category-code remap is deferred: none of the six migrated columns is categorical.
Leakage rule: discover() never sees questions, gold SQL, TARGETS or the known mapping.
"""
import argparse, csv, json, os, random, re, shutil, sqlite3, subprocess, sys, tarfile, time, traceback
from collections import defaultdict

import requests

SEED = 42
START = time.time()
DEADLINE_S = 17 * 60          # stop starting new work after this (VM hard cap is 20 min)
PULL_BUDGET_S = 8 * 60
QUERY_TIMEOUT_S = 30
DISCOVERY_BUDGET_S = 90       # per migrated copy
HF_JSONL = "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
DOCKER_IMAGE = "3036197201/bird-mini-dev-sqlite"
JOB_DIR = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-9
NUMERIC_HINTS = ("INT", "REAL", "NUM", "FLOAT", "DOUBLE", "DEC")
FAMILIES = ["copy", "unit", "split", "moved"]
INSTANCES = ["A", "B"]
# Migration targets = the pilot's choices (selection.column_per_db in run 2112/2202 results.json).
# Used ONLY to build migrations + the known baseline and to SCORE discovery. Never passed to discover().
TARGETS = {
    "superhero": ("superhero", "weight_kg"),
    "student_club": ("expense", "cost"),
    "formula_1": ("results", "laps"),
    "debit_card_specializing": ("yearmonth", "Consumption"),
    "financial": ("district", "A11"),
    "codebase_community": ("users", "Reputation"),
}


def log(*a):
    print(f"[{time.time() - START:7.1f}s]", *a, flush=True)


def qi(name):
    return '"' + str(name).replace('"', '""') + '"'


def over_deadline():
    return time.time() - START > DEADLINE_S


# ------------------------------------------------------------------ execution helpers
def open_ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def run_on(con, sql, timeout=QUERY_TIMEOUT_S):
    if not sql or not re.match(r"^\s*(with|select)\b", sql, re.I):
        return None, "not_a_select"
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        con.set_progress_handler(None, 0)


def norm(rows):
    """Pilot evaluator: set of rows, floats rounded to 6 dp."""
    if rows is None:
        return None
    return set(tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in rows)


def schema_of(con, schema="main"):
    """Ordered {table: [(col, declared_type, pk_index)]} for user tables."""
    out = {}
    names = [r[0] for r in con.execute(
        f"SELECT name FROM {schema}.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    for t in names:
        out[t] = [(r[1], (r[2] or "").upper(), r[5]) for r in con.execute(f"PRAGMA {schema}.table_info({qi(t)})")]
    return out


def has_rowid(con, schema, table):
    try:
        con.execute(f"SELECT rowid FROM {schema}.{qi(table)} LIMIT 1").fetchall()
        return True
    except Exception:
        return False


def logical_conn(m_path, d_schema, mapping):
    """In-memory connection: migrated DB attached as `physical`; one TEMP VIEW per ORIGINAL table with the
    ORIGINAL column list and order. mapping: {(table_lower, col_lower): expr using alias t and {P}}."""
    con = sqlite3.connect(":memory:", uri=True)
    con.execute("ATTACH DATABASE ? AS physical", (f"file:{m_path}?mode=ro",))
    phys = {t.lower() for t in schema_of(con, "physical")}
    for t, cols in d_schema.items():
        if t.lower() not in phys:
            continue
        sel = []
        for c, _typ, _pk in cols:
            e = mapping.get((t.lower(), c.lower()))
            sel.append((e.replace("{P}", "physical") if e else f"t.{qi(c)}") + f" AS {qi(c)}")
        con.execute(f"CREATE TEMP VIEW {qi(t)} AS SELECT {', '.join(sel)} FROM physical.{qi(t)} AS t")
    return con


# ------------------------------------------------------------------ migrations (forward, ground truth)
def side_name(table, col):
    return f"{table}__{col}_moved"


def migrate(path, family, inst, table, col, typ):
    con = sqlite3.connect(path)
    T, C = qi(table), qi(col)
    if family == "copy":                      # the pilot's migration, unchanged
        a, b = (1.18, 1.0) if inst == "A" else (2.0, 5.0)
        con.execute(f"ALTER TABLE {T} ADD COLUMN {qi(col + '_base')} {typ}")
        con.execute(f"UPDATE {T} SET {qi(col + '_base')} = {C}, "
                    f"{C} = CASE WHEN {C} IS NULL THEN NULL ELSE {C}*{a}+{b} END")
    elif family == "unit":                    # same name, now stored in smaller units
        k = 100 if inst == "A" else 1000
        con.execute(f"UPDATE {T} SET {C} = {C}*{k} WHERE {C} IS NOT NULL")
    elif family == "split":                   # same name now holds a base part; remainder in a new column
        m = 7 if inst == "A" else 13
        X = qi(col + "_extra")
        con.execute(f"ALTER TABLE {T} ADD COLUMN {X} {typ}")
        con.execute(f"UPDATE {T} SET {X} = CASE WHEN {C} IS NULL THEN NULL ELSE (rowid % {m}) END")
        con.execute(f"UPDATE {T} SET {C} = {C} - {X} WHERE {C} IS NOT NULL")
    elif family == "moved":                   # value moved to a side table; same name repurposed/emptied
        S = qi(side_name(table, col))
        con.execute(f"CREATE TABLE {S} (src_rowid INTEGER PRIMARY KEY, value {typ})")
        con.execute(f"INSERT INTO {S} (src_rowid, value) SELECT rowid, {C} FROM {T} WHERE {C} IS NOT NULL")
        if inst == "A":
            con.execute(f"UPDATE {T} SET {C} = NULL")
        else:
            con.execute(f"UPDATE {T} SET {C} = CASE WHEN {C} IS NULL THEN NULL ELSE {C}*2+5 END")
    else:
        raise ValueError(family)
    con.commit()
    con.close()


def known_expr(family, inst, table, col):
    C = f"t.{qi(col)}"
    if family == "copy":
        return f"t.{qi(col + '_base')}"
    if family == "unit":
        k = 100 if inst == "A" else 1000
        return f"(CASE WHEN typeof({C})='integer' AND {C} % {k} = 0 THEN {C} / {k} ELSE {C} / {k}.0 END)"
    if family == "split":
        return f"({C} + t.{qi(col + '_extra')})"
    if family == "moved":
        return f'(SELECT s."value" FROM {{P}}.{qi(side_name(table, col))} AS s WHERE s."src_rowid" = t.rowid)'
    raise ValueError(family)


# ------------------------------------------------------------------ discovery (steps 1, 2, 4)
def eval_expr(con, table, col, expr, parity=None, limit=None, timeout=60):
    """Compare old values d.table.col with expr evaluated on m.table (alias t), rows aligned by rowid.
    Returns (n_rows, n_nonnull_old, exact_mismatches, tolerant_mismatches) or None on error/timeout."""
    where = "" if parity is None else f"WHERE a.rowid % 2 = {int(parity)}"
    lim = "" if limit is None else f"LIMIT {int(limit)}"
    e = expr.replace("{P}", "m")
    sql = (f"SELECT COUNT(*), COALESCE(SUM(ox IS NOT NULL),0), "
           f"COALESCE(SUM(CASE WHEN ox IS cv THEN 0 ELSE 1 END),0), "
           f"COALESCE(SUM(CASE WHEN ox IS cv THEN 0 "
           f"WHEN typeof(ox) IN ('integer','real') AND typeof(cv) IN ('integer','real') "
           f"AND abs(ox - cv) <= {TOL!r} * max(1.0, abs(ox)) THEN 0 ELSE 1 END),0) "
           f"FROM (SELECT a.{qi(col)} AS ox, {e} AS cv FROM d.{qi(table)} AS a "
           f"JOIN m.{qi(table)} AS t ON a.rowid = t.rowid {where} {lim})")
    rows, err = run_on(con, sql, timeout=timeout)
    if err:
        return None
    return tuple(int(x) for x in rows[0])


def snap(v):
    r = round(v, 6)
    return r if abs(v - r) <= 1e-9 * max(1.0, abs(v)) else v


def affine_candidate(con, table, x, y):
    """Fit y_new = k * x_old + o from two aligned discovery rows (min/max x); return inverse expr or None."""
    rows, err = run_on(con, (
        f"SELECT a.{qi(x)}, t.{qi(y)} FROM d.{qi(table)} AS a JOIN m.{qi(table)} AS t ON a.rowid = t.rowid "
        f"WHERE a.rowid % 2 = 0 AND typeof(a.{qi(x)}) IN ('integer','real') "
        f"AND typeof(t.{qi(y)}) IN ('integer','real') LIMIT 2000"))
    if err or not rows:
        return None
    lo = min(rows, key=lambda r: r[0])
    hi = max(rows, key=lambda r: r[0])
    if hi[0] == lo[0]:
        return None
    k = (hi[1] - lo[1]) / (hi[0] - lo[0])
    if k == 0:
        return None
    o = lo[1] - k * lo[0]
    k, o = snap(k), snap(o)
    if k == 1 and o == 0:
        return None                      # identical column: covered by the direct candidate
    Y = f"t.{qi(y)}"
    if float(k).is_integer() and float(o).is_integer():
        ki, oi = int(k), int(o)
        return (f"(CASE WHEN typeof({Y})='integer' AND ({Y} - ({oi})) % {ki} = 0 "
                f"THEN ({Y} - ({oi})) / {ki} ELSE ({Y} - ({oi})) / {ki}.0 END)")
    return f"(({Y} - ({o!r})) / {k!r})"


def is_numeric_type(typ):
    return typ == "" or any(h in typ for h in NUMERIC_HINTS)


def discover(d_path, m_path, budget_s=DISCOVERY_BUDGET_S):
    """Uses ONLY the two database files (no questions, gold SQL, notes or known mapping)."""
    t0 = time.time()
    con = sqlite3.connect(":memory:", uri=True)
    con.execute("ATTACH DATABASE ? AS d", (f"file:{d_path}?mode=ro",))
    con.execute("ATTACH DATABASE ? AS m", (f"file:{m_path}?mode=ro",))
    ds, ms = schema_of(con, "d"), schema_of(con, "m")
    m_lower = {t.lower(): t for t in ms}
    d_lower = {t.lower() for t in ds}
    rep = {"tables_compared": 0, "alignment": {}, "changed": [], "added_columns": [],
           "added_tables": [t for t in ms if t.lower() not in d_lower], "missing_tables": [], "notes": []}
    for t, dcols in ds.items():
        if t.lower() not in m_lower:
            rep["missing_tables"].append(t)
            continue
        mt = m_lower[t.lower()]
        mcols = ms[mt]
        mnames = {c.lower(): c for c, _, _ in mcols}
        dnames = {c.lower() for c, _, _ in dcols}
        rep["added_columns"] += [f"{t}.{c}" for c, _, _ in mcols if c.lower() not in dnames]
        if not (has_rowid(con, "d", t) and has_rowid(con, "m", mt)):
            rep["notes"].append(f"{t}: no rowid, cannot align")
            for c, _, _ in dcols:
                rep["changed"].append({"table": t, "column": c, "status": "abstain_no_alignment"})
            continue
        n_d = con.execute(f"SELECT COUNT(*) FROM d.{qi(t)}").fetchone()[0]
        n_m = con.execute(f"SELECT COUNT(*) FROM m.{qi(mt)}").fetchone()[0]
        n_al = con.execute(f"SELECT COUNT(*) FROM d.{qi(t)} a JOIN m.{qi(mt)} b ON a.rowid = b.rowid").fetchone()[0]
        rep["alignment"][t] = {"rows_before": n_d, "rows_after": n_m, "aligned": n_al}
        common = [c for c, _, _ in dcols if c.lower() in mnames]
        dropped = [c for c, _, _ in dcols if c.lower() not in mnames]
        diffs = {}
        if common:
            exprs = ", ".join(f"COALESCE(SUM(CASE WHEN a.{qi(c)} IS b.{qi(mnames[c.lower()])} THEN 0 ELSE 1 END),0)"
                              for c in common)
            rows, err = run_on(con, f"SELECT {exprs} FROM d.{qi(t)} a JOIN m.{qi(mt)} b ON a.rowid = b.rowid",
                               timeout=120)
            if err:
                rep["notes"].append(f"{t}: diff failed: {err}")
                continue
            diffs = dict(zip(common, rows[0]))
        rep["tables_compared"] += 1
        changed_cols = [c for c in common if diffs.get(c, 0) > 0] + dropped
        for x in changed_cols:
            rep["changed"].append(search_column(con, t, x, diffs.get(x), ms, mt, d_lower, t0, budget_s))
    rep["seconds"] = round(time.time() - t0, 2)
    con.close()
    return rep


def search_column(con, t, x, n_diff, ms, mt, d_lower, t0, budget_s):
    entry = {"table": t, "column": x, "n_diff_rows": n_diff, "status": None, "chosen": None,
             "n_candidates": 0, "n_validated": 0, "alternatives": []}
    mcols = ms[mt]
    numeric = [c for c, typ, _ in mcols if is_numeric_type(typ)]
    cands = []                                           # (complexity, kind, expr)
    for c, _, _ in mcols:
        if c.lower() != x.lower():
            cands.append((1, "direct", f"t.{qi(c)}"))
    for y in numeric:
        e = affine_candidate(con, t, x, y)
        if e:
            cands.append((2, "affine", e))
    for i, y in enumerate(numeric):
        for z in numeric[i + 1:]:
            cands.append((3, "sum", f"(t.{qi(y)} + t.{qi(z)})"))
        for z in numeric:
            if z != y:
                cands.append((3, "diff", f"(t.{qi(y)} - t.{qi(z)})"))
    pk = [c for c, _, p in mcols if p]
    keys = ["t.rowid"] + ([f"t.{qi(pk[0])}"] if len(pk) == 1 else [])
    for n, ncols in ms.items():
        if n.lower() in d_lower:
            continue
        for kc, _, _ in ncols:
            ok = run_on(con, f"SELECT COUNT(*) = COUNT(DISTINCT {qi(kc)}) AND COUNT({qi(kc)}) = COUNT(*) "
                             f"FROM m.{qi(n)}")
            if ok[1] or not ok[0] or not ok[0][0][0]:
                continue
            for v, _, _ in ncols:
                if v == kc:
                    continue
                for key in keys:
                    cands.append((4, "join", f"(SELECT n.{qi(v)} FROM {{P}}.{qi(n)} AS n WHERE n.{qi(kc)} = {key})"))
    seen, uniq = set(), []
    for c in cands:
        if c[2] not in seen:
            seen.add(c[2])
            uniq.append(c)
    entry["n_candidates"] = len(uniq)
    validated = []
    for comp, kind, e in uniq:
        if time.time() - t0 > budget_s or over_deadline():
            entry["status"] = "abstain_timeout"
            break
        pre = eval_expr(con, t, x, e, parity=0, limit=500)
        if not pre or pre[3] != 0:
            continue
        disc = eval_expr(con, t, x, e, parity=0)
        if not disc or disc[3] != 0 or disc[1] == 0:
            continue
        val = eval_expr(con, t, x, e, parity=1)
        if not val or val[3] != 0 or val[1] == 0:
            continue
        validated.append({"kind": kind, "expr": e, "complexity": comp,
                          "exact": disc[2] == 0 and val[2] == 0,
                          "discovery_rows": disc[0], "validation_rows": val[0]})
    validated.sort(key=lambda v: (0 if v["exact"] else 1, v["complexity"], v["expr"]))
    entry["n_validated"] = len(validated)
    if validated:
        entry["chosen"] = validated[0]
        entry["alternatives"] = [v["expr"] for v in validated[1:6]]
        entry["status"] = entry["status"] or "validated"
        if entry["status"] == "abstain_timeout":       # partial search: still usable, flag it
            entry["status"] = "validated_partial_search"
    else:
        entry["status"] = entry["status"] or "abstain_no_candidate"
    return entry


def auto_mapping(rep):
    mapping, abstained = {}, set()
    for ch in rep["changed"]:
        if ch.get("chosen"):
            mapping[(ch["table"].lower(), ch["column"].lower())] = ch["chosen"]["expr"]
        else:
            abstained.add(ch["column"].lower())
    return mapping, abstained


def sql_columns(sql):
    """Column names referenced (lowercase); None if unparseable or uses a wildcard (treat as touching all)."""
    try:
        import sqlglot
        from sqlglot import exp
        tree = sqlglot.parse_one(sql, read="sqlite")
        if any(True for _ in tree.find_all(exp.Star)):
            return None
        return {c.name.lower() for c in tree.find_all(exp.Column) if c.name}
    except Exception:
        return None


# ------------------------------------------------------------------ data access
def load_cached():
    with open(os.path.join(JOB_DIR, "cached_A.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["qid"] = int(r["qid"])
        r["pilot_correct"] = r["pilot_correct"] == "True"
    return rows


def load_gold():
    r = requests.get(HF_JSONL, timeout=120)
    r.raise_for_status()
    gold = {}
    for line in r.text.splitlines():
        if line.strip():
            row = json.loads(line)
            gold[row.get("question_id")] = {"db": row.get("db_id"),
                                            "sql": row.get("SQL") or row.get("sql") or row.get("gold_sql")}
    return gold


def list_tags():
    url = f"https://hub.docker.com/v2/repositories/{DOCKER_IMAGE}/tags?page_size=100"
    tags = []
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        j = r.json()
        tags += [t["name"] for t in j.get("results", [])]
        url = j.get("next")
    return tags


def extract_from_image(ref, db, dbdir, found):
    cid = subprocess.run(["docker", "create", ref, "true"], check=True,
                         capture_output=True, text=True, timeout=120).stdout.strip()
    try:
        p = subprocess.Popen(["docker", "export", cid], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile() or db in found:
                    continue
                if os.path.splitext(m.name)[1].lower() not in (".sqlite", ".sqlite3", ".db"):
                    continue
                dst = os.path.join(dbdir, db + ".sqlite")
                with open(dst, "wb") as o:
                    shutil.copyfileobj(tf.extractfile(m), o, 1 << 20)
                found[db] = dst
                log("extracted", m.name, "->", db, f"{m.size / 1e6:.1f} MB")
        p.wait(timeout=600)
    finally:
        subprocess.run(["docker", "rm", cid], capture_output=True)
        subprocess.run(["docker", "rmi", ref], capture_output=True)


def fetch_dbs(workdir, needed):
    dbdir = os.path.join(workdir, "dbs")
    os.makedirs(dbdir, exist_ok=True)
    tags = list_tags()
    by_db = {}
    for tg in tags:
        hits = [d for d in needed if f"-{d}-" in tg]
        if hits:
            by_db.setdefault(max(hits, key=len), tg)
    found, pulls, t0 = {}, [], time.time()
    for db in sorted(by_db):
        if time.time() - t0 > PULL_BUDGET_S:
            pulls.append({"db": db, "ok": False, "error": "pull budget exceeded"})
            continue
        ref = f"{DOCKER_IMAGE}:{by_db[db]}"
        log("docker pull", ref)
        try:
            subprocess.run(["docker", "pull", "-q", ref], check=True, timeout=300)
            extract_from_image(ref, db, dbdir, found)
            pulls.append({"db": db, "ok": db in found})
        except Exception as e:
            pulls.append({"db": db, "ok": False, "error": str(e)[:200]})
    return found, {"tags_total": len(tags), "tags_matched": len(by_db), "pulls": pulls}


# ------------------------------------------------------------------ self-test on a synthetic fixture
def selftest(workdir):
    """Synthetic fixture (NOT a BIRD result): checks migrations, discovery, views and replay end to end."""
    p = os.path.join(workdir, "selftest_before.sqlite")
    if os.path.exists(p):
        os.remove(p)
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, qty INTEGER, amount REAL)")
    rng = random.Random(SEED)
    for i in range(1, 81):
        qty = None if i % 17 == 0 else rng.randint(-3, 40)
        amount = None if i % 19 == 0 else round(rng.uniform(-50, 500), 2)
        con.execute("INSERT INTO orders VALUES (?,?,?,?)", (i, rng.choice(["N", "S", "E"]), qty, amount))
    con.commit()
    con.close()
    queries = ["SELECT SUM(qty), SUM(amount) FROM orders",
               "SELECT region, ROUND(AVG(amount), 2), MAX(qty) FROM orders GROUP BY region",
               "SELECT COUNT(*) FROM orders WHERE qty > 10 OR amount < 0",
               "SELECT id FROM orders WHERE amount = (SELECT MAX(amount) FROM orders)",
               "SELECT qty / 2 FROM orders WHERE id = 5"]
    with sqlite3.connect(p) as c0:
        d_schema = schema_of(c0)
    base_con = open_ro(p)
    base = [run_on(base_con, q) for q in queries]
    base_con.close()
    cases = []
    for col, typ in (("qty", "INTEGER"), ("amount", "REAL")):
        for fam in FAMILIES:
            for inst in INSTANCES:
                m = os.path.join(workdir, f"selftest_{col}_{fam}_{inst}.sqlite")
                shutil.copyfile(p, m)
                case = {"column": col, "family": fam, "instance": inst}
                try:
                    migrate(m, fam, inst, "orders", col, typ)
                    rep = discover(p, m, budget_s=30)
                    flagged = {(ch["table"].lower(), ch["column"].lower()) for ch in rep["changed"]}
                    amap, _abst = auto_mapping(rep)
                    case["detection_ok"] = flagged == {("orders", col)}
                    case["auto_expr"] = amap.get(("orders", col))
                    kmap = {("orders", col): known_expr(fam, inst, "orders", col)}
                    for iface, mp in (("raw", None), ("known", kmap), ("auto", amap)):
                        cx = open_ro(m) if mp is None else logical_conn(m, d_schema, mp)
                        outs = [run_on(cx, q) for q in queries]
                        cx.close()
                        case[f"{iface}_preserved"] = sum(
                            1 for (bo, be), (oo, oe) in zip(base, outs)
                            if be is None and oe is None and norm(bo) == norm(oo))
                    case["n_queries"] = len(queries)
                    case["pass"] = bool(case["detection_ok"] and case["known_preserved"] == len(queries)
                                        and case["auto_preserved"] == len(queries)
                                        and case["raw_preserved"] < len(queries))
                except Exception as e:
                    case["error"] = f"{type(e).__name__}: {e}"
                    case["pass"] = False
                os.remove(m)
                cases.append(case)
    return {"n_cases": len(cases), "n_pass": sum(c["pass"] for c in cases), "cases": cases}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    workdir = os.path.abspath("work")
    os.makedirs(workdir, exist_ok=True)
    res = {"job": "queryguard-view-replay", "seed": SEED, "status": "running", "model_calls": 0,
           "source_predictions": "cached condition-A SQL from run queryguard-bird-pilot-20261217-2112",
           "evaluator": "pilot evaluator: set of rows, floats rounded to 6 dp; strict = correct on both copies",
           "families": FAMILIES, "deferred": ["category-code remap: no categorical target column"],
           "targets_ground_truth": TARGETS}
    items = []

    def save():
        res["elapsed_s"] = round(time.time() - START, 1)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(res, f, indent=2, default=str)

    try:
        res["selftest"] = selftest(workdir)
        log("selftest", res["selftest"]["n_pass"], "/", res["selftest"]["n_cases"], "pass")
        save()
        cached = load_cached()
        gold = load_gold()
        dbs, fetch = fetch_dbs(workdir, set(TARGETS))
        res["db_fetch"] = fetch
        order = sorted(dbs, key=lambda d: os.path.getsize(dbs[d]))
        res["dbs_processed"], res["dbs_skipped"] = [], []
        discovery_log = []
        for db in order:
            if over_deadline():
                res["dbs_skipped"].append({"db": db, "reason": "deadline"})
                continue
            table, col = TARGETS[db]
            d_path = dbs[db]
            dcon = open_ro(d_path)
            d_schema = schema_of(dcon)
            tname = next((t for t in d_schema if t.lower() == table.lower()), None)
            cinfo = next((c for c in d_schema.get(tname, []) if c[0].lower() == col.lower()), None) if tname else None
            if not cinfo:
                res["dbs_skipped"].append({"db": db, "reason": f"target {table}.{col} not found"})
                dcon.close()
                continue
            col, typ = cinfo[0], cinfo[1]
            preds = [r for r in cached if r["db"] == db]
            gold_rows, base = {}, {}
            for r in preds:
                q = r["qid"]
                if q not in gold_rows:
                    g, ge = run_on(dcon, gold[q]["sql"])
                    gold_rows[q] = None if ge else norm(g)
                base[(r["model"], q)] = run_on(dcon, r["sql"])
            dcon.close()
            for fam in FAMILIES:
                for inst in INSTANCES:
                    if over_deadline():
                        res["dbs_skipped"].append({"db": db, "family": fam, "instance": inst, "reason": "deadline"})
                        continue
                    m_path = os.path.join(workdir, f"{db}__{fam}_{inst}.sqlite")
                    shutil.copyfile(d_path, m_path)
                    try:
                        migrate(m_path, fam, inst, tname, col, typ)
                    except Exception as e:
                        discovery_log.append({"db": db, "family": fam, "instance": inst,
                                              "migration_error": f"{type(e).__name__}: {e}"})
                        os.remove(m_path)
                        continue
                    rep = discover(d_path, m_path)
                    amap, abstained = auto_mapping(rep)
                    kexpr = known_expr(fam, inst, tname, col)
                    kmap = {(tname.lower(), col.lower()): kexpr}
                    # reconstruction exactness of the target column (scoring only)
                    ex = sqlite3.connect(":memory:", uri=True)
                    ex.execute("ATTACH DATABASE ? AS d", (f"file:{d_path}?mode=ro",))
                    ex.execute("ATTACH DATABASE ? AS m", (f"file:{m_path}?mode=ro",))
                    k_ex = eval_expr(ex, tname, col, kexpr, timeout=120)
                    a_expr = amap.get((tname.lower(), col.lower()))
                    a_ex = eval_expr(ex, tname, col, a_expr, timeout=120) if a_expr else None
                    ex.close()
                    flagged = {(c["table"].lower(), c["column"].lower()) for c in rep["changed"]}
                    truth = {(tname.lower(), col.lower())}
                    discovery_log.append({
                        "db": db, "family": fam, "instance": inst, "target": f"{tname}.{col}",
                        "detected": truth <= flagged, "false_flags": sorted(f"{a}.{b}" for a, b in flagged - truth),
                        "auto_expr": a_expr, "known_expr": kexpr,
                        "known_reconstruction": k_ex, "auto_reconstruction": a_ex,
                        "auto_status": next((c["status"] for c in rep["changed"]
                                             if (c["table"].lower(), c["column"].lower()) in truth), "not_flagged"),
                        "report": rep})
                    # saved-query replay (step 1 detection + steps 3-5 evaluation)
                    conns = {"raw": open_ro(m_path),
                             "known": logical_conn(m_path, d_schema, kmap),
                             "auto": logical_conn(m_path, d_schema, amap)}
                    for r in preds:
                        q, model = r["qid"], r["model"]
                        b_rows, b_err = base[(model, q)]
                        cols_used = sql_columns(r["sql"])
                        touches_abst = bool(abstained) and (cols_used is None or bool(cols_used & abstained))
                        for iface, cx in conns.items():
                            row = {"model": model, "db": db, "qid": q, "family": fam, "instance": inst,
                                   "interface": iface, "pilot_correct": r["pilot_correct"],
                                   "correct_original": b_err is None and gold_rows[q] is not None
                                   and norm(b_rows) == gold_rows[q]}
                            if iface == "auto" and touches_abst:
                                row.update({"abstained": True, "correct": False, "preserved": False,
                                            "preserved_exact": False, "err": None})
                            else:
                                o_rows, o_err = run_on(cx, r["sql"])
                                row.update({
                                    "abstained": False, "err": o_err,
                                    "correct": o_err is None and gold_rows[q] is not None
                                    and norm(o_rows) == gold_rows[q],
                                    "preserved": b_err is None and o_err is None and norm(o_rows) == norm(b_rows),
                                    "preserved_exact": b_err is None and o_err is None and o_rows == b_rows})
                            items.append(row)
                    for cx in conns.values():
                        cx.close()
                    os.remove(m_path)
                    log(db, fam, inst, "detected:", truth <= flagged, "auto:", a_expr)
            res["dbs_processed"].append(db)
            save()

        # ---------------- aggregate (question = unit; strict = both copies)
        with open(os.path.join(args.out, "discovery.json"), "w") as f:
            json.dump(discovery_log, f, indent=2, default=str)
        with open(os.path.join(args.out, "items.csv"), "w", newline="") as f:
            keys = ["model", "db", "qid", "family", "instance", "interface", "pilot_correct", "correct_original",
                    "correct", "preserved", "preserved_exact", "abstained", "err"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in items:
                w.writerow({k: row.get(k) for k in keys})
        byq = defaultdict(dict)
        for row in items:
            byq[(row["model"], row["family"], row["interface"], row["db"], row["qid"])][row["instance"]] = row
        summary = {}
        for (model, fam, iface, db, q), insts in byq.items():
            if set(insts) != set(INSTANCES):
                continue
            a, b = insts["A"], insts["B"]
            s = summary.setdefault(model, {}).setdefault(fam, {}).setdefault(iface, defaultdict(int))
            s["n"] += 1
            orig = a["correct_original"]
            both = a["correct"] and b["correct"]
            s["correct_original"] += orig
            s["correct_both"] += both
            s["preserved_both"] += a["preserved"] and b["preserved"]
            s["preserved_exact_both"] += a["preserved_exact"] and b["preserved_exact"]
            s["abstained"] += a["abstained"] or b["abstained"]
            s["exec_error_any"] += bool(a["err"] or b["err"])
            s["silent_wrong"] += (not a["abstained"] and not b["abstained"] and not a["err"] and not b["err"]
                                  and not both)
            s["retained"] += orig and both
            s["lost"] += orig and not both
            s["gained"] += (not orig) and both
            s["pilot_flag_mismatch"] += orig != a["pilot_correct"]
            if orig and not both:
                s.setdefault("lost_qids", [])
                s["lost_qids"].append(q)
        res["summary"] = json.loads(json.dumps(summary, default=lambda o: dict(o)))
        # stale-query detection from replay: changed result on raw copy vs original (scored vs touches-target)
        det = defaultdict(lambda: defaultdict(int))
        for (model, fam, iface, db, q), insts in byq.items():
            if iface != "raw" or set(insts) != set(INSTANCES):
                continue
            r0 = next(r for r in cached if r["model"] == model and r["qid"] == q)
            used = sql_columns(r0["sql"])
            truth = used is None or TARGETS[db][1].lower() in used
            flagged = not (insts["A"]["preserved"] and insts["B"]["preserved"])
            key = "tp" if flagged and truth else "fp" if flagged else "fn" if truth else "tn"
            det[fam][key] += 1
        res["replay_detection"] = {k: dict(v) for k, v in det.items()}
        res["status"] = "done"
        save()
        log("done")
    except Exception as e:
        traceback.print_exc()
        res["status"] = "error"
        res["reason"] = f"{type(e).__name__}: {e}"
        save()
        sys.exit(1)


if __name__ == "__main__":
    main()
