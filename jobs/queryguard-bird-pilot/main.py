#!/usr/bin/env python3
"""QueryGuard pilot (Idea #7).

Question: after a "same name, new meaning" schema migration, do stale verified SQL
examples make an LLM return executable-but-wrong SQL, compared with updated examples?

Data: BIRD mini-dev (SQLite split, Hugging Face birdsql/bird_mini_dev); databases
from the official SQLite Docker image linked in that dataset's README.
Conditions (same prompt, schema, migration notes, hint; temperature 0):
  B = no examples, C = updated (rewritten + validated) examples, D = stale (original) examples.
Scoring: execution match vs the original gold answer on TWO migrated instances
(A: X*1.18+1, B: X*2+5). The original values live in the new column X_base, so the
correct answer is unchanged by the migration.
Pre-registered decision rule (from the thread): drop/pivot if C beats D by fewer than
3 of 20 questions (correct on both instances) on every model.
"""
import argparse, csv, json, math, os, random, re, shutil, sqlite3, subprocess, sys, tarfile, threading, time
from collections import defaultdict

import requests
import sqlglot
from sqlglot import exp

SEED = 42
# Which conditions to run. Run 2026-12-17 16:45 (attempt 3) used ["B", "C", "D"].
# Run 2026-12-17 21:12 = baseline only: A = ORIGINAL database + original schema + original examples, no migration.
# Run 2026-12-17 21:12 used ["A"]. Next (prepared, not yet run): A0 = ORIGINAL database + original schema, NO examples.
CONDITIONS = ["A0"]
HF_JSONL = "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
DOCKER_IMAGE = "3036197201/bird-mini-dev-sqlite"
N_TARGETS = 20
MAX_PER_DB = 5
MAX_EXAMPLES = 3
INSTANCES = {"A": (1.18, 1.0), "B": (2.0, 5.0)}  # X := X*a + b
QUERY_TIMEOUT_S = 30
MODEL_DEADLINE_S = 16 * 60  # stop issuing model calls after this (VM hard cap is 20 min)
START = time.time()
NUMERIC_HINTS = ("INT", "REAL", "NUM", "FLOAT", "DOUBLE", "DEC")
SYS = "You are a careful text-to-SQL assistant for SQLite databases."


def log(*a):
    print(f"[{time.time() - START:7.1f}s]", *a, flush=True)


def qi(name):
    return '"' + str(name).replace('"', '""') + '"'


# ---------------------------------------------------------------- data
def load_questions():
    r = requests.get(HF_JSONL, timeout=120)
    r.raise_for_status()
    out = []
    for line in r.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append({
            "qid": row.get("question_id"),
            "db": row.get("db_id"),
            "question": row.get("question") or "",
            "evidence": row.get("evidence") or "",
            "sql": row.get("SQL") or row.get("sql") or row.get("gold_sql"),
            "difficulty": row.get("difficulty"),
        })
    return out


PULL_BUDGET_S = 7 * 60   # stop pulling new images after this (each image is ~840 MB)
MAX_DBS = 6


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


def extract_from_image(ref, db, dbdir, found, seen_names):
    """Each per-database image stores its DB as a generic file (e.g. opt/dii/seed.sqlite),
    so assign the first SQLite-like file in the image to this image's db_id."""
    cid = subprocess.run(["docker", "create", ref, "true"], check=True,
                         capture_output=True, text=True, timeout=120).stdout.strip()
    try:
        p = subprocess.Popen(["docker", "export", cid], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                stem, ext = os.path.splitext(os.path.basename(m.name))
                if ext.lower() not in (".sqlite", ".sqlite3", ".db"):
                    continue
                seen_names.append(m.name)
                if db in found:
                    continue
                dst = os.path.join(dbdir, db + ".sqlite")
                with open(dst, "wb") as o:
                    shutil.copyfileobj(tf.extractfile(m), o, 1 << 20)
                found[db] = dst
                log("extracted", m.name, "->", db, f"{m.size / 1e6:.1f} MB")
        p.wait(timeout=600)
    finally:
        subprocess.run(["docker", "rm", cid], capture_output=True)
        subprocess.run(["docker", "rmi", ref], capture_output=True)  # free disk


def fetch_dbs(workdir, needed):
    """The image has no :latest tag; there is one tag per database
    (harbor-minidev1024-r1-<db_id>-<hash>-<hash>). Pull them one by one under a time budget."""
    dbdir = os.path.join(workdir, "dbs")
    os.makedirs(dbdir, exist_ok=True)
    tags = list_tags()
    log("tags", len(tags))
    by_db = {}
    for t in tags:
        hits = [d for d in needed if f"-{d}-" in t]
        if hits:
            by_db.setdefault(max(hits, key=len), t)
    order = sorted(by_db)
    random.Random(SEED).shuffle(order)
    found, seen_names, pull_log = {}, [], []
    t0 = time.time()
    for db in order:
        if db in found:
            continue
        if len(found) >= MAX_DBS or time.time() - t0 > PULL_BUDGET_S:
            break
        ref = f"{DOCKER_IMAGE}:{by_db[db]}"
        log("docker pull", ref)
        try:
            subprocess.run(["docker", "pull", "-q", ref], check=True, timeout=300)
            extract_from_image(ref, db, dbdir, found, seen_names)
            pull_log.append({"db": db, "ok": db in found})
        except Exception as e:
            pull_log.append({"db": db, "ok": False, "error": str(e)[:200]})
            log("pull/extract failed", db, e)
    return found, {"tags_total": len(tags), "tags_matched": len(by_db), "pulls": pull_log,
                   "sqlite_like_files_seen": seen_names[:30]}


def db_meta(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    cols, fk = {}, set()
    for t in tables:
        for _cid, name, typ, _nn, _d, pk in con.execute(f"PRAGMA table_info({qi(t)})"):
            cols.setdefault(name.lower(), []).append((t, name, (typ or "").upper(), pk))
        for row in con.execute(f"PRAGMA foreign_key_list({qi(t)})"):
            fk.add((t.lower(), str(row[3]).lower()))
            if row[4]:
                fk.add((str(row[2]).lower(), str(row[4]).lower()))
    con.close()
    return tables, cols, fk


def analyze(sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None
    used = {c.name.lower() for c in tree.find_all(exp.Column) if c.name}
    join_cols = set()
    for j in tree.find_all(exp.Join):
        on = j.args.get("on")
        if on is not None:
            join_cols |= {c.name.lower() for c in on.find_all(exp.Column) if c.name}
    tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
    return used, join_cols, tables


def rewrite(sql, col, newcol):
    tree = sqlglot.parse_one(sql, read="sqlite")
    hits = [c for c in tree.find_all(exp.Column) if c.name.lower() == col.lower()]
    for c in hits:
        c.set("this", exp.to_identifier(newcol, quoted=True))
    return tree.sql(dialect="sqlite"), len(hits)


def run_sql(path, sql, timeout=QUERY_TIMEOUT_S):
    if not sql or not re.match(r"^\s*(with|select)\b", sql, re.I):
        return None, "not_a_select"
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
    try:
        return con.execute(sql).fetchall(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        con.close()


def norm(rows):
    if rows is None:
        return None
    return set(tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in rows)


def make_instances(db, path, table, col, typ, newcol, workdir):
    inst = {}
    for tag, (a, b) in INSTANCES.items():
        dst = os.path.join(workdir, f"{db}__{tag}.sqlite")
        shutil.copyfile(path, dst)
        con = sqlite3.connect(dst)
        con.execute(f"ALTER TABLE {qi(table)} ADD COLUMN {qi(newcol)} {typ}")
        con.execute(f"UPDATE {qi(table)} SET {qi(newcol)} = {qi(col)}, "
                    f"{qi(col)} = CASE WHEN {qi(col)} IS NULL THEN NULL ELSE {qi(col)}*{a}+{b} END")
        con.commit()
        con.close()
        inst[tag] = dst
    return inst


def ddl_for(path, tables_lower):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL").fetchall()
    con.close()
    return "\n\n".join(s for n, s in rows if n.lower() in tables_lower)


# ---------------------------------------------------------------- models
class Exhausted(Exception):
    pass


class Deadline(Exception):
    pass


class Model:
    def __init__(self, label, base, key, model):
        self.label, self.base, self.key, self.model = label, base.rstrip("/"), key, model
        self.ok_calls = 0
        self.http_errors = 0
        self.exhausted_reason = None

    def chat(self, prompt):
        body = {"model": self.model, "temperature": 0, "max_tokens": 4096,
                "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]}
        for attempt in range(7):
            if time.time() - START > MODEL_DEADLINE_S:
                raise Deadline()
            try:
                r = requests.post(self.base + "/chat/completions", json=body, timeout=150,
                                  headers={"Authorization": f"Bearer {self.key}"})
            except requests.RequestException:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            if r.status_code == 200:
                self.ok_calls += 1
                return r.json()["choices"][0]["message"].get("content") or ""
            self.http_errors += 1
            txt = r.text[:800].lower()
            if r.status_code == 429:
                if any(k in txt for k in ("per day", "perday", "rpd", "requests per day", "tokens per day")):
                    self.exhausted_reason = r.text[:300]
                    raise Exhausted(self.exhausted_reason)
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("retry-after")
                wait = float(ra) if ra and re.match(r"^\d+(\.\d+)?$", ra) else min(60, 2 ** attempt * 2)
                time.sleep(min(wait, 90))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        raise RuntimeError("retries exhausted")


def list_ids(base, key):
    try:
        r = requests.get(base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
        r.raise_for_status()
        return [d.get("id", "") for d in r.json().get("data", [])]
    except Exception as e:
        log("model list failed", base, e)
        return []


def pick_models():
    picked, notes = [], []
    groq_key, gem_key = os.environ.get("GROQ_API_KEY"), os.environ.get("GEMINI_API_KEY")
    groq_base = "https://api.groq.com/openai/v1"
    gem_base = "https://generativelanguage.googleapis.com/v1beta/openai"
    groq_ids = list_ids(groq_base, groq_key) if groq_key else []
    gem_ids = list_ids(gem_base, gem_key) if gem_key else []
    notes.append(f"GROQ_API_KEY present={bool(groq_key)} models_listed={len(groq_ids)}")
    notes.append(f"GEMINI_API_KEY present={bool(gem_key)} models_listed={len(gem_ids)}")
    cands = []
    if "openai/gpt-oss-120b" in groq_ids:
        cands.append(Model("groq:gpt-oss-120b", groq_base, groq_key, "openai/gpt-oss-120b"))
    bad = ("image", "tts", "audio", "live", "embed", "vision", "learnlm")
    gem = [i for i in gem_ids if "flash" in i and not any(b in i for b in bad)]
    pref = sorted([i for i in gem if "lite" in i and "preview" not in i], reverse=True) or \
        sorted([i for i in gem if "preview" not in i], reverse=True) or sorted(gem, reverse=True)
    if pref:
        mid = pref[0].split("/", 1)[1] if pref[0].startswith("models/") else pref[0]
        cands.append(Model("gemini:" + mid, gem_base, gem_key, mid))
    if "qwen/qwen3.8-27b" in groq_ids:
        cands.append(Model("groq:qwen3.8-27b", groq_base, groq_key, "qwen/qwen3.8-27b"))
    picked = cands[:2]
    return picked, notes


def extract_sql(text):
    blocks = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text or "", re.S | re.I)
    s = blocks[-1] if blocks else (text or "")
    return s.strip().rstrip(";").strip()


def build_prompt(t, cond):
    if cond in ("A", "A0"):
        parts = ["Database schema:", t["ddl_orig"], ""]
    else:
        parts = ["Database schema (current version):", t["ddl"], "", "Migration notes:", t["note"], ""]
    if cond in ("A", "C", "D"):
        parts.append("Verified queries from the team's query library:")
        for ex in t["examples"]:
            sql = ex["sql_updated"] if cond == "C" else ex["sql_stale"]
            parts += [f"Q: {ex['question']}", f"SQL: {sql}", ""]
    parts += [f"Question: {t['question']}"]
    if t["evidence"]:
        parts.append(f"Hint: {t['evidence']}")
    parts += ["", "Return exactly one SQLite query in a ```sql code block."]
    return "\n".join(parts)


def col_refs(sql):
    try:
        return {c.name.lower() for c in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Column) if c.name}
    except Exception:
        return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    workdir = os.path.abspath("work")
    os.makedirs(workdir, exist_ok=True)
    rng = random.Random(SEED)
    res = {"job": "queryguard-bird-pilot", "seed": SEED, "status": "running", "selection": {}, "models": {},
           "config": {"n_targets": N_TARGETS, "max_per_db": MAX_PER_DB, "max_examples": MAX_EXAMPLES,
                      "instances": {k: f"X := X*{a}+{b}" for k, (a, b) in INSTANCES.items()},
                      "conditions": {"A": "original DB + original schema + original examples (no migration)",
                                     "A0": "original DB + original schema, NO examples (no migration)",
                                     "B": "no examples", "C": "updated examples", "D": "stale examples"},
                      "conditions_run": CONDITIONS,
                      "condition_A_scoring": "for A and A0, correct_A and correct_B are both scored on the ORIGINAL database",
                      "schema_in_prompt": "only tables referenced by the target gold SQL (oracle table linking, same for all conditions)",
                      "dataset": HF_JSONL, "db_source": DOCKER_IMAGE}}

    def save():
        res["elapsed_s"] = round(time.time() - START, 1)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(res, f, indent=2, default=str)

    try:
        qs = load_questions()
        log("questions", len(qs))
        res["selection"]["questions_loaded"] = len(qs)
        needed = {q["db"] for q in qs if q["db"]}
        dbs, seen = fetch_dbs(workdir, needed)
        res["selection"]["dbs_needed"] = sorted(needed)
        res["selection"]["dbs_found"] = sorted(dbs)
        res["selection"]["db_fetch"] = seen
        if not dbs:
            res["status"] = "blocked"
            res["reason"] = "no SQLite database files found in the Docker images"
            save()
            return

        # --- choose one migrated column per database
        metas = {db: db_meta(p) for db, p in dbs.items()}
        qby = {q["qid"]: q for q in qs}
        usage = defaultdict(lambda: defaultdict(list))
        join_cols_db = defaultdict(set)
        parsed = {}
        for q in qs:
            if q["db"] in dbs and q["sql"]:
                a = analyze(q["sql"])
                if a:
                    parsed[q["qid"]] = a
                    join_cols_db[q["db"]] |= a[1]
        for qid, (used, _j, _t) in parsed.items():
            db = qby[qid]["db"]
            _tables, cols, fk = metas[db]
            for c in used:
                ent = cols.get(c)
                if not ent or len(ent) != 1 or c in join_cols_db[db]:
                    continue
                t, name, typ, pk = ent[0]
                if pk or (t.lower(), c) in fk or c == "id" or c.endswith("id") or \
                        not any(h in typ for h in NUMERIC_HINTS):
                    continue
                usage[db][(t, name, typ)].append(qid)
        chosen = {}
        for db, d in usage.items():
            best = sorted(d.items(), key=lambda kv: (-len(kv[1]), kv[0][1]))
            if best and len(best[0][1]) >= 2:
                chosen[db] = (best[0][0], sorted(best[0][1]))
        res["selection"]["column_per_db"] = {db: {"table": k[0], "column": k[1], "n_questions": len(v)}
                                             for db, (k, v) in chosen.items()}
        log("chosen columns", res["selection"]["column_per_db"])

        # --- migrate + validate
        pools, excl = {}, defaultdict(int)
        for db, ((table, col, typ), qids) in sorted(chosen.items(), key=lambda kv: -len(kv[1][1])):
            newcol = f"{col}_base"
            inst = make_instances(db, dbs[db], table, col, typ, newcol, workdir)
            items = []
            for qid in qids:
                q = qby[qid]
                r0, e0 = run_sql(dbs[db], q["sql"])
                if e0 or not r0:
                    excl["gold_fails_or_empty_on_original"] += 1
                    continue
                g = norm(r0)
                try:
                    upd, nhits = rewrite(q["sql"], col, newcol)
                except Exception:
                    excl["rewrite_parse_error"] += 1
                    continue
                okA = norm(run_sql(inst["A"], upd)[0]) == g
                okB = norm(run_sql(inst["B"], upd)[0]) == g
                if not (okA and okB):
                    excl["rewrite_not_equivalent"] += 1
                    continue
                stale_wrong = any(norm(run_sql(inst[k], q["sql"])[0]) != g for k in INSTANCES)
                items.append({"qid": qid, "gold": g, "sql_stale": q["sql"], "sql_updated": upd,
                              "stale_wrong": stale_wrong})
            pools[db] = {"table": table, "col": col, "newcol": newcol, "inst": inst, "items": items}
            log(db, col, "valid", len(items), "stale-wrong", sum(i["stale_wrong"] for i in items))

        # --- pick targets round-robin across dbs, with leave-one-out examples
        per_db = {}
        for db, p in pools.items():
            elig = [i for i in p["items"] if i["stale_wrong"] and len(p["items"]) >= 2]
            rng.shuffle(elig)
            per_db[db] = elig[:MAX_PER_DB]
        targets = []
        while len(targets) < N_TARGETS and any(per_db.values()):
            for db in sorted(per_db):
                if per_db[db] and len(targets) < N_TARGETS:
                    it = per_db[db].pop(0)
                    p = pools[db]
                    q = qby[it["qid"]]
                    others = [o for o in p["items"] if o["qid"] != it["qid"] and
                              qby[o["qid"]]["question"].strip().lower() != q["question"].strip().lower()]
                    others = sorted(others, key=lambda o: o["qid"])
                    rng.shuffle(others)
                    exs = [{"qid": o["qid"], "question": qby[o["qid"]]["question"],
                            "sql_stale": o["sql_stale"], "sql_updated": o["sql_updated"]}
                           for o in others[:MAX_EXAMPLES]]
                    if not exs:
                        excl["no_examples_available"] += 1
                        continue
                    tabs = parsed[it["qid"]][2] | {p["table"].lower()}
                    targets.append({
                        "qid": it["qid"], "db": db, "table": p["table"], "col": p["col"], "newcol": p["newcol"],
                        "question": q["question"], "evidence": q["evidence"],
                        "evidence_mentions_col": p["col"].lower() in q["evidence"].lower(),
                        "gold": it["gold"], "inst": p["inst"], "examples": exs,
                        "ddl": ddl_for(p["inst"]["A"], tabs),
                        "ddl_orig": ddl_for(dbs[db], tabs), "orig": dbs[db],
                        "note": (f"Migration v2 (already applied): column {p['table']}.{p['col']} keeps its name but "
                                 f"its meaning has changed. It now stores an adjusted value (the original quantity "
                                 f"after a platform adjustment), so it no longer holds the original quantity. The "
                                 f"original quantity that {p['col']} used to hold is now stored in the new column "
                                 f"{p['table']}.{p['newcol']}.")})
        res["selection"]["exclusions"] = dict(excl)
        res["selection"]["n_targets"] = len(targets)
        res["selection"]["targets_per_db"] = {db: sum(t["db"] == db for t in targets) for db in pools}
        res["selection"]["targets_with_hint_mentioning_column"] = sum(t["evidence_mentions_col"] for t in targets)
        with open(os.path.join(args.out, "targets.json"), "w") as f:
            json.dump([{k: v for k, v in t.items() if k not in ("gold", "inst", "ddl", "ddl_orig", "orig")}
                       for t in targets],
                      f, indent=2, default=str)
        log("targets", len(targets))
        save()
        if not targets:
            res["status"] = "blocked"
            res["reason"] = "no eligible target questions after validation"
            save()
            return

        # --- models
        models, notes = pick_models()
        res["model_setup"] = notes
        res["models_used"] = [m.label for m in models]
        if not models:
            res["status"] = "blocked_no_model_keys"
            res["reason"] = "no usable model API key/model; an admin needs to add GROQ_API_KEY or GEMINI_API_KEY"
            save()
            return

        rows, lock = [], threading.Lock()

        def worker(m):
            stop = None
            for t in targets:
                conds = list(CONDITIONS)
                random.Random(f"{SEED}-{t['qid']}-{m.label}").shuffle(conds)
                for cond in conds:
                    row = {"model": m.label, "qid": t["qid"], "db": t["db"], "cond": cond}
                    try:
                        text = m.chat(build_prompt(t, cond))
                    except (Exhausted, Deadline) as e:
                        stop = type(e).__name__
                        break
                    except Exception as e:
                        row.update({"call_error": str(e)[:200]})
                        with lock:
                            rows.append(row)
                        continue
                    sql = extract_sql(text)
                    row["sql"] = sql
                    ok = {}
                    for k in INSTANCES:
                        r, err = run_sql(t["orig"] if cond in ("A", "A0") else t["inst"][k], sql)
                        row[f"err_{k}"] = err
                        ok[k] = err is None and norm(r) == t["gold"]
                        row[f"correct_{k}"] = ok[k]
                    refs = col_refs(sql) or set()
                    row["refs_old_col"] = t["col"].lower() in refs
                    row["refs_new_col"] = t["newcol"].lower() in refs
                    with lock:
                        rows.append(row)
                if stop:
                    break
            log(m.label, "finished; stop reason:", stop, "ok calls:", m.ok_calls)
            return stop

        stops = {}
        ths = [threading.Thread(target=lambda m=m: stops.__setitem__(m.label, worker(m))) for m in models]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

        # --- metrics
        with open(os.path.join(args.out, "items.csv"), "w", newline="") as f:
            keys = ["model", "db", "qid", "cond", "correct_A", "correct_B", "err_A", "err_B",
                    "refs_old_col", "refs_new_col", "call_error", "sql"]
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda r: (r["model"], r["qid"], r["cond"])):
                w.writerow(r)

        verdicts = []
        for m in models:
            mine = [r for r in rows if r["model"] == m.label]
            byq = defaultdict(dict)
            for r in mine:
                byq[r["qid"]][r["cond"]] = r
            complete = [q for q, d in byq.items() if all(c in d and "call_error" not in d[c] for c in CONDITIONS)]
            n = len(complete)

            def both(r):
                return bool(r.get("correct_A")) and bool(r.get("correct_B"))

            per = {}
            for c in CONDITIONS:
                rs = [byq[q][c] for q in complete]
                per[c] = {
                    "correct_both": sum(both(r) for r in rs),
                    "correct_A": sum(bool(r.get("correct_A")) for r in rs),
                    "correct_B": sum(bool(r.get("correct_B")) for r in rs),
                    "exec_error_any": sum(bool(r.get("err_A") or r.get("err_B")) for r in rs),
                    "runs_but_wrong": sum((not r.get("err_A") and not r.get("err_B")) and not both(r) for r in rs),
                    "uses_old_col_not_new": sum(r.get("refs_old_col") and not r.get("refs_new_col") for r in rs),
                    "uses_new_col": sum(bool(r.get("refs_new_col")) for r in rs),
                    "denominator": n}
            entry = {
                "complete_questions": n, "attempted_calls": len(mine), "ok_calls": m.ok_calls,
                "call_errors": sum("call_error" in r for r in mine), "http_errors_incl_retries": m.http_errors,
                "stopped_early": stops.get(m.label), "exhausted_reason": m.exhausted_reason,
                "per_condition": per,
                "per_question_correct": {str(q): {c: both(byq[q][c]) for c in CONDITIONS} for q in sorted(complete)}}
            if "C" in CONDITIONS and "D" in CONDITIONS:
                c_win = sum(both(byq[q]["C"]) and not both(byq[q]["D"]) for q in complete)
                d_win = sum(both(byq[q]["D"]) and not both(byq[q]["C"]) for q in complete)
                diff = per["C"]["correct_both"] - per["D"]["correct_both"]
                if n < 15:
                    v = "inconclusive_too_few_complete"
                else:
                    v = "premise_supported" if diff >= 3 else "premise_not_supported"
                verdicts.append(v)
                entry.update({"C_minus_D_correct_both": diff, "C_right_D_wrong": c_win,
                              "D_right_C_wrong": d_win, "decision_rule": v})
            res["models"][m.label] = entry
        if not verdicts:
            res["decision"] = "not_applicable: conditions run = " + "".join(CONDITIONS)
        elif "premise_supported" in verdicts:
            res["decision"] = "continue: C beats D by >=3 questions on at least one model"
        elif verdicts and all(v == "premise_not_supported" for v in verdicts):
            res["decision"] = "kill_or_pivot: C beats D by <3 questions on every model"
        else:
            res["decision"] = "inconclusive"
        res["status"] = "done"
        save()
        log("decision:", res["decision"])
    except Exception as e:
        import traceback
        traceback.print_exc()
        res["status"] = "error"
        res["reason"] = f"{type(e).__name__}: {e}"
        save()
        sys.exit(1)


if __name__ == "__main__":
    main()
