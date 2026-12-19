"""Pilot kcc-nomcp-screen (Idea #10 KCC Scope Matters). CPU only, no model calls.

(1) Rerun the C1 flat / C2 date-aware / C2+III restricted=banned / C3 scoped comparison on the Omegaindebt 1M KCC sample
    with rule table v1, then drop the monocrotophos-on-vegetables rule (S.O. 1482(E), 2005) and report what C3 still adds
    over C2, by rule, pesticide, rule type, year and distinct answer template.
(2) Run a date-blind, crop/formulation-aware national screen (stand-in for KCC-Advisor-4B screen(); the real
    banned_list.json is gated on Hugging Face) on the same answers: flag count, overlap with C3, and how many of its
    flags are answers given before the rule existed.

Usage: python main.py --out DIR
"""
import argparse, csv, json, os, random, subprocess, sys, time, urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    "omega": "https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts/resolve/main/data/train-00000-of-00001.parquet",
    "skylord_train": "https://huggingface.co/datasets/skylord/kcc-sample-110k/resolve/main/data/train-00000-of-00001.parquet",
    "skylord_test": "https://huggingface.co/datasets/skylord/kcc-sample-110k/resolve/main/data/test-00000-of-00001.parquet",
}
KCC_ADVISOR_LIST = "https://huggingface.co/judicialmind/KCC-Advisor-4B/resolve/main/banned_list.json"
EXPECTED_W12 = {"c1": 11869, "c2": 1209, "c2plus3": 7352, "c3_strict": 1933, "c3_broad": 2211,
                "c3only_vs_c2_strict": 732, "c3only_vs_c2_broad": 1010, "mcp_veg_strict_in_c3only": 557, "usable": 949208}
MCP_RULE = "N1482-monocrotophos"


def head_ok(url):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "research-sandbox"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, None
    except Exception as e:
        return getattr(e, "code", None), str(e)[:200]


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "research-sandbox"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    return os.path.getsize(path)


def rid_list(r):
    return [x.split(":")[0] for x in r.split(";") if x] if r else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    random.seed(7)
    t0 = time.time()
    res = {"job": "kcc-nomcp-screen", "status": "running", "model_calls": 0, "sources": {}, "errors": []}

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
    st, err = head_ok(KCC_ADVISOR_LIST)
    res["kcc_advisor_banned_list"] = {"url": KCC_ADVISOR_LIST, "head_status": st, "note":
        "gated (login + approval) -> not used; part 2 uses a stand-in screen built from our rule table" if (st is None or st >= 400) else "reachable but not used (job written for the stand-in)"}

    data = os.path.join(out, "_data"); os.makedirs(data, exist_ok=True)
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
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "checkers.py"), "omega", paths["omega"], os.path.join(HERE, "rules_v1.csv"), ck, cm], check=True)
    meta = json.load(open(os.path.join(ck, "omega_meta.json")))
    res["checker_meta"] = {k: meta[k] for k in ("usable_total", "mentions", "bad_date", "screen_date", "crop_src_of_mentions")}
    print("checkers done", time.time() - t0, flush=True)

    import pyarrow.parquet as pq
    M = pq.read_table(os.path.join(ck, "omega_mentions.parquet")).to_pylist()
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
    res["baseline_matches_w12"] = {k: base.get(k) == v for k, v in EXPECTED_W12.items()}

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

    for p in list(paths.values()) + [os.path.join(ck, "omega_mentions.parquet")]:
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
