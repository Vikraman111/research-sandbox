"""Pilot kcc-nomcp-screen (Idea #10 KCC Scope Matters). CPU only, no model calls.

(1) Rerun the C1 flat / C2 date-aware / C2+III restricted=banned / C3 scoped comparison on the Omegaindebt 1M KCC sample
    with rule table v1, then drop the monocrotophos-on-vegetables rule (S.O. 1482(E), 2005) and report what C3 still adds
    over C2, by rule, pesticide, rule type, year and distinct answer template.
(2) Run a date-blind, crop/formulation-aware national screen (stand-in for KCC-Advisor-4B screen(); the real
    banned_list.json is gated on Hugging Face) on the same answers: flag count, overlap with C3, and how many of its
    flags are answers given before the rule existed.

Usage: python main.py --out DIR
"""
import argparse, csv, json, os, random, subprocess, sys, time, urllib.parse, urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    "omega": "https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts/resolve/main/data/train-00000-of-00001.parquet",
    "skylord_train": "https://huggingface.co/datasets/skylord/kcc-sample-110k/resolve/main/data/train-00000-of-00001.parquet",
    "skylord_test": "https://huggingface.co/datasets/skylord/kcc-sample-110k/resolve/main/data/test-00000-of-00001.parquet",
}
KCC_ADVISOR_LIST = "https://huggingface.co/judicialmind/KCC-Advisor-4B/resolve/main/banned_list.json"
KCC_ADVISOR_PY = "https://huggingface.co/judicialmind/KCC-Advisor-4B/resolve/main/advisor.py"
TOKEN_VARS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
EXPECTED_W12 = {"c1": 11869, "c2": 1209, "c2plus3": 7352, "c3_strict": 1933, "c3_broad": 2211,
                "c3only_vs_c2_strict": 732, "c3only_vs_c2_broad": 1010, "mcp_veg_strict_in_c3only": 557, "usable": 949208}
MCP_RULE = "N1482-monocrotophos"


def _hdr(auth=False):
    h = {"User-Agent": "research-sandbox"}
    if auth:
        for v in TOKEN_VARS:
            if os.environ.get(v):
                h["Authorization"] = "Bearer " + os.environ[v]; break
    return h


def head_ok(url, auth=False):
    try:
        req = urllib.request.Request(url, method="HEAD", headers=_hdr(auth))
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, None
    except Exception as e:
        return getattr(e, "code", None), str(e)[:200]


def download(url, path, auth=False):
    req = urllib.request.Request(url, headers=_hdr(auth))
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    return os.path.getsize(path)


def pull_official(cfg, out_path, res):
    """Year-stratified random cluster sample from the official data.gov.in KCC resource, using the registered key in
    env DATAGOVIN_API_KEY (never written or printed; scrubbed from error text)."""
    key = os.environ.get("DATAGOVIN_API_KEY")
    info = {"key_env_present": bool(key), "resource": cfg["api_resource"], "limit_requested": cfg["api_limit"]}
    res["official_api"] = info
    if not key:
        info["error"] = "DATAGOVIN_API_KEY not set"; return None
    base = f"https://api.data.gov.in/resource/{cfg['api_resource']}"
    def call(params, timeout=25):
        q = urllib.parse.urlencode(dict(params, **{"api-key": key, "format": "json"}))
        req = urllib.request.Request(base + "?" + q, headers={"User-Agent": "research-sandbox"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    def clean(e): return str(e).replace(key, "***")[:300]
    # live per-year totals
    tot = {}
    for y in range(2008, 2027):
        try:
            j = call({"limit": 1, "offset": 0, "filters[year]": y})
            n = int(j.get("total") or 0)
            if n >= cfg["api_limit"]: tot[y] = n
        except Exception as e:
            info.setdefault("total_errors", []).append(f"{y}: {clean(e)}")
        time.sleep(0.3)
    info["year_totals"] = tot; info["total_sum"] = sum(tot.values())
    if not tot:
        info["error"] = "no year totals"; return None
    rng = random.Random(cfg["seed"]); N = sum(tot.values()); L = cfg["api_limit"]
    plan = []
    for y, n in tot.items():
        k = max(1, round(cfg["api_planned_calls"] * n / N))
        plan += [(y, rng.randint(0, min(n, 10_000_000) - L)) for _ in range(k)]
    rng.shuffle(plan)
    t1 = time.time(); ok = fail = recs_n = 0; got_sizes = Counter(); lat = []; err_kinds = Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, (y, off) in enumerate(plan):
            if time.time() - t1 > cfg["api_max_seconds"]: break
            recs = None
            for attempt in range(3):  # retry with backoff
                ts = time.time()
                try:
                    j = call({"limit": L, "offset": off, "filters[year]": y})
                    if j.get("status") not in (None, "ok"): raise ValueError(str(j.get("message") or j.get("status"))[:200])
                    recs = j.get("records", [])
                    lat.append({"offset": off, "s": round(time.time() - ts, 2)}); break
                except Exception as e:
                    err_kinds[type(e).__name__ + (":timeout" if "timed out" in str(e) else ":refused" if "refused" in str(e) else "")] += 1
                    if sum(err_kinds.values()) <= 8: info.setdefault("call_errors", []).append(f"off={off}: {clean(e)}")
                    time.sleep(2 * (attempt + 1))
            if recs is None:
                fail += 1; continue
            ok += 1; got_sizes[len(recs)] += 1
            time.sleep(0.5)
            for k2, rec in enumerate(recs):
                rec.update({"_call": i, "_year": y, "_offset": off, "_pos": k2})
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); recs_n += 1
    info.update({"planned_calls": len(plan), "ok_calls": ok, "failed_calls": fail, "records_written": recs_n,
                 "records_per_call_returned": dict(got_sizes.most_common(5)), "seconds": round(time.time() - t1),
                 "error_kinds": dict(err_kinds), "latency_first20": lat[:20],
                 "latency_median_s": sorted(x["s"] for x in lat)[len(lat) // 2] if lat else None})
    print("official pull", json.dumps({k: info[k] for k in ("ok_calls", "failed_calls", "records_written", "seconds")}), flush=True)
    return out_path if recs_n else None


def rid_list(r):
    return [x.split(":")[0] for x in r.split(";") if x] if r else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    random.seed(7)
    t0 = time.time()
    res = {"job": "kcc-nomcp-screen", "status": "running", "model_calls": 0, "sources": {}, "errors": []}
    cfg_p = os.path.join(HERE, "config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {"sample": "omega"}
    res["config"] = cfg

    def save():
        res["elapsed_s"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(out, "results.json"), "w"), ensure_ascii=False, indent=1)

    # ---- verify sources
    for k, u in SOURCES.items():
        st, err = head_ok(u)
        res["sources"][k] = {"url": u, "head_status": st, "error": err}
        print("HEAD", k, st, err, flush=True)
        if st is None or st >= 400:
            res["status"] = "error"; res["errors"].append(f"source unavailable: {k} {u}"); save(); return
    data = os.path.join(out, "_data"); os.makedirs(data, exist_ok=True)
    tok_var = next((v for v in TOKEN_VARS if os.environ.get(v)), None)
    adv = {"token_env_var_present": tok_var, "files": {}}
    adv_dir = os.path.abspath(os.path.join(out, "_advisor"))
    if tok_var:
        os.makedirs(adv_dir, exist_ok=True)
        for nm, u in (("banned_list.json", KCC_ADVISOR_LIST), ("advisor.py", KCC_ADVISOR_PY)):
            st, err = head_ok(u, auth=True)
            adv["files"][nm] = {"url": u, "head_status": st, "error": err}
            print("HEAD advisor", nm, st, err, flush=True)
            if st is not None and st < 400:
                try:
                    adv["files"][nm]["bytes"] = download(u, os.path.join(adv_dir, nm), auth=True)
                except Exception as e:
                    adv["files"][nm]["error"] = str(e)[:200]
    adv["real_screen_available"] = all(os.path.exists(os.path.join(adv_dir, f)) for f in ("banned_list.json", "advisor.py"))
    res["kcc_advisor"] = adv
    save()
    paths = {}
    for k, u in SOURCES.items():
        p = os.path.join(data, k + ".parquet")
        n = download(u, p); paths[k] = p
        res["sources"][k]["bytes"] = n
        print("downloaded", k, n, flush=True)
    save()

    # ---- crop map (data-derived, as in w12) and checkers
    cm = os.path.join(out, "_cropmap")
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "build_crop_map.py"), cm, paths["omega"], paths["skylord_train"], paths["skylord_test"]], check=True)
    res["cropmap_coverage"] = json.load(open(os.path.join(cm, "crop_map_coverage.json")))
    ck = os.path.join(out, "_ck")
    env = dict(os.environ)
    for v in TOKEN_VARS: env.pop(v, None)  # checkers never needs the token
    if adv["real_screen_available"]: env["ADVISOR_DIR"] = adv_dir
    env.pop("DATAGOVIN_API_KEY", None)
    label, src = "omega", os.path.abspath(paths["omega"])
    if cfg.get("sample") == "official":
        label = "official"
        src = pull_official(cfg, os.path.abspath(os.path.join(data, "official_sample.jsonl")), res)
        save()
        if not src:
            res["status"] = "error"; res["errors"].append("official API sample could not be pulled (see official_api)"); save(); return
    res["sample_label"] = label
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "checkers.py"), label, src, os.path.join(HERE, "rules_v1.csv"), os.path.abspath(ck), os.path.abspath(cm)], check=True, env=env)
    meta = json.load(open(os.path.join(ck, f"{label}_meta.json")))
    res["checker_meta"] = {k: meta[k] for k in ("usable_total", "mentions", "bad_date", "screen_date", "crop_src_of_mentions")}
    print("checkers done", time.time() - t0, flush=True)

    import pyarrow.parquet as pq
    M = pq.read_table(os.path.join(ck, f"{label}_mentions.parquet")).to_pylist() if os.path.getsize(os.path.join(ck, f"{label}_mentions.parquet")) > 0 else []
    rules = {r["rule_id"]: r for r in csv.DictReader(open(os.path.join(HERE, "rules_v1.csv"), encoding="utf-8"))}

    # ---- answer-level aggregation
    A = defaultdict(lambda: defaultdict(bool))
    info = {}
    for m in M:
        r = m["rid"]
        info.setdefault(r, {"date": m["date"], "year": m["year"], "state": m["state"], "ans_key": m["ans_key"], "snippets": []})
        for k in ("c1", "c2", "c2plus3", "c3", "c3_vegbroad", "screen_today"):
            if m[k]: A[r][k] = True
        for vn in ("c3", "c3_vegbroad"):
            rest = [x for x in rid_list(m[vn + "_rules"]) if x != MCP_RULE]
            if m[vn] and rest: A[r][vn + "_nomcp"] = True
            if m[vn] and MCP_RULE in rid_list(m[vn + "_rules"]): A[r][vn + "_has_mcp"] = True
    def n(pred): return sum(1 for r in A if pred(A[r]))
    usable = meta["usable_total"]
    base = {"usable": usable, "c1": n(lambda f: f["c1"]), "c2": n(lambda f: f["c2"]), "c2plus3": n(lambda f: f["c2plus3"]),
            "c3_strict": n(lambda f: f["c3"]), "c3_broad": n(lambda f: f["c3_vegbroad"]),
            "c3only_vs_c2_strict": n(lambda f: f["c3"] and not f["c2"]), "c3only_vs_c2_broad": n(lambda f: f["c3_vegbroad"] and not f["c2"]),
            "mcp_veg_strict_in_c3only": n(lambda f: f["c3"] and not f["c2"] and f["c3_has_mcp"])}
    res["baseline_rerun"] = base
    res["baseline_expected_w12"] = EXPECTED_W12
    res["baseline_matches_w12"] = {k: base.get(k) == v for k, v in EXPECTED_W12.items()} if label == "omega" else "n/a (official API sample, different records)"

    # ---- PART 1: drop the monocrotophos-on-vegetables rule
    p1 = {}
    for vn, lab in (("c3", "strict"), ("c3_vegbroad", "broad")):
        only = [r for r in A if A[r][vn + "_nomcp"] and not A[r]["c2"]]
        allc3 = n(lambda f: f[vn + "_nomcp"])
        by_rule, by_active, by_type, by_year, tmpl = Counter(), Counter(), Counter(), Counter(), Counter()
        tmpl_active = {}
        only_set = set(only)
        for m in M:
            if m["rid"] in only_set and m[vn]:
                rr = [x for x in rid_list(m[vn + "_rules"]) if x != MCP_RULE]
                if not rr: continue
                for x in set(rr):
                    by_rule[x] += 1; by_type[rules[x]["rule_type"]] += 1
                by_active[m["active"]] += 1
        for r in only:
            by_year[info[r]["year"]] += 1; tmpl[info[r]["ans_key"]] += 1
        top_t = [{"answers": c, "share": round(c / len(only), 4) if only else None, "text_start": t[:120]} for t, c in tmpl.most_common(10)]
        p1[lab] = {"c3_without_mcp_rule_answers": allc3, "c3only_vs_c2_without_mcp_answers": len(only),
                   "c3only_share_of_c3_without_mcp": round(len(only) / allc3, 4) if allc3 else None,
                   "c3only_with_mcp_answers": n(lambda f: f[vn] and not f["c2"]),
                   "distinct_answer_templates": len(tmpl),
                   "top10_templates": top_t,
                   "by_rule_mentions": dict(by_rule.most_common()), "by_rule_type_mentions": dict(by_type.most_common()),
                   "by_active_mentions": dict(by_active.most_common()), "by_year_answers": dict(sorted(by_year.items())),
                   "rules_with_>=10_answers": sum(1 for v in by_rule.values() if v >= 10),
                   "top_rule_share": round(by_rule.most_common(1)[0][1] / len(only), 4) if only and by_rule else None}
    res["part1_without_monocrotophos_veg_rule"] = p1
    save()

    # ---- PART 2: date-blind crop/formulation-aware screen (stand-in) vs C3
    both = [r for r in A if A[r]["screen_today"] and A[r]["c3"]]
    s_only = [r for r in A if A[r]["screen_today"] and not A[r]["c3"]]
    c3_only = [r for r in A if A[r]["c3"] and not A[r]["screen_today"]]
    reason_s, reason_c = Counter(), Counter()
    s_rule_preban = Counter()
    by_r = defaultdict(list)
    for m in M: by_r[m["rid"]].append(m)
    preban_ids = []
    for r in s_only:
        d = info[r]["date"]; pre = False; neg = False
        for m in by_r[r]:
            if not m["screen_today"]: continue
            for x in rid_list(m["screen_today_rules"]):
                if rules[x]["valid_from"] > d:
                    pre = True; s_rule_preban[x] += 1
            if m["negated"]: neg = True
        if pre: reason_s["rule_not_yet_in_force_on_call_date"] += 1; preban_ids.append(r)
        elif neg: reason_s["answer_warns_against_it(negated)"] += 1
        else: reason_s["other"] += 1
    for r in c3_only:
        types = set()
        for m in by_r[r]:
            if m["c3"]:
                for x in rid_list(m["c3_rules"]):
                    types.add(rules[x]["rule_type"] + ("(expired)" if rules[x]["valid_to"] else ""))
        reason_c["|".join(sorted(types))] += 1
    scr = n(lambda f: f["screen_today"])
    res["part2_date_blind_screen_standin"] = {
        "what": "national official rules as of 2026-10-14 applied to every answer regardless of call date; crop and formulation aware; no state rules; no negation filter",
        "screen_flagged_answers": scr, "c3_strict_flagged_answers": base["c3_strict"],
        "both": len(both), "screen_only": len(s_only), "c3_only_not_screen": len(c3_only),
        "share_of_screen_flags_that_c3_agrees_with": round(len(both) / scr, 4) if scr else None,
        "share_of_c3_flags_screen_catches": round(len(both) / base["c3_strict"], 4) if base["c3_strict"] else None,
        "screen_only_reasons": dict(reason_s), "screen_only_preban_by_rule": dict(s_rule_preban.most_common(20)),
        "c3_only_not_screen_by_rule_types": dict(reason_c.most_common()),
        "c1_flat_flagged_answers_for_reference": base["c1"]}
    save()

    # ---- PART 3: the REAL KCC-Advisor-4B screen() (if the gated files could be downloaded)
    amp = os.path.join(ck, "advisor_meta.json")
    if adv["real_screen_available"] and os.path.exists(amp):
        am = json.load(open(amp))
        F = [json.loads(l) for l in open(os.path.join(ck, "advisor_flags.jsonl"), encoding="utf-8")]
        S = {x["rid"]: x for x in F}
        C3 = {r for r in A if A[r]["c3"]}
        STAND = {r for r in A if A[r]["screen_today"]}
        b = S.keys() & C3; ro = S.keys() - C3; co = C3 - S.keys()
        res["part3_real_kcc_advisor_screen"] = {
            "advisor_meta": am, "flagged_answers": len(S), "c3_strict_flagged_answers": len(C3),
            "both": len(b), "advisor_only": len(ro), "c3_only_not_advisor": len(co),
            "share_of_advisor_flags_c3_agrees_with": round(len(b) / len(S), 4) if S else None,
            "share_of_c3_flags_advisor_catches": round(len(b) / len(C3), 4) if C3 else None,
            "advisor_only_preban_all_names_known": sum(1 for r in ro if S[r]["preban_all_known"]),
            "advisor_only_with_unknown_name": sum(1 for r in ro if S[r]["any_unknown_name"]),
            "advisor_only_top_names": dict(Counter(nm for r in ro for nm in S[r]["names"]).most_common(15)),
            "c3_only_not_advisor_top_actives": dict(Counter(m["active"] for m in M if m["rid"] in co and m["c3"]).most_common(15)),
            "c3only_vs_c2_strict_caught_by_advisor": len({r for r in A if A[r]["c3"] and not A[r]["c2"]} & S.keys()),
            "c3only_vs_c2_nomcp_strict_caught_by_advisor": len({r for r in A if A[r]["c3_nomcp"] and not A[r]["c2"]} & S.keys()),
            "agreement_with_standin_screen": {"both": len(S.keys() & STAND), "advisor_only": len(S.keys() - STAND), "standin_only": len(STAND - S.keys())}}
        with open(os.path.join(out, "sample_advisor_only.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["rid", "date", "state", "crop_passed", "names", "preban_all_known"])
            ids = sorted(ro); random.shuffle(ids)
            for r in ids[:20]: w.writerow([r, S[r]["date"], S[r]["state"], S[r]["crop_passed"], "|".join(S[r]["names"]), S[r]["preban_all_known"]])
    else:
        res["part3_real_kcc_advisor_screen"] = {"status": "not run", "reason": "token missing or gated files not downloadable", "kcc_advisor": adv}
    save()

    # ---- samples for hand checking (scrubbed snippets)
    def dump(name, ids, k=20):
        ids = sorted(ids); random.shuffle(ids)
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["rid", "date", "state", "active", "crops", "c3_rules", "screen_rules", "negated", "snippet"])
            for r in ids[:k]:
                for m in by_r[r]:
                    w.writerow([r, m["date"], m["state"], m["active"], m["crops"], m["c3_rules"], m["screen_today_rules"], m["negated"], m["snippet"][:240]])
    dump("sample_c3only_nomcp_strict.csv", [r for r in A if A[r]["c3_nomcp"] and not A[r]["c2"]])
    dump("sample_screen_only_preban.csv", preban_ids)
    dump("sample_c3_not_screen.csv", c3_only)

    for p in list(paths.values()) + [os.path.join(ck, f"{label}_mentions.parquet"), os.path.join(data, "official_sample.jsonl"), os.path.join(adv_dir, "banned_list.json"), os.path.join(adv_dir, "advisor.py")]:
        try: os.remove(p)
        except Exception: pass
    res["status"] = "done"; save()
    print(json.dumps({"baseline": base, "part1_strict": {k: p1["strict"][k] for k in ("c3only_vs_c2_without_mcp_answers", "distinct_answer_templates", "rules_with_>=10_answers")},
                      "part2": {k: res["part2_date_blind_screen_standin"][k] for k in ("screen_flagged_answers", "both", "screen_only", "c3_only_not_screen")}}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "."
        os.makedirs(out, exist_ok=True)
        json.dump({"job": "kcc-nomcp-screen", "status": "error", "error": repr(e)[:500]}, open(os.path.join(out, "results.json"), "w"), indent=1)
        sys.exit(1)
