"""KCC pesticide-compliance checkers (copy of overnight w12 scripts/kcc_checkers_v1.py) + one added column.

Usage: python -I checkers.py <label> <parquet> <rules.csv> <out_dir> <cropmap_dir>

Unchanged from w12: C1 flat, C2 dated, C2+III restricted=banned, C3 scoped (+ variants).
ADDED for this pilot (kcc-nomcp-screen):
  screen_today = a STAND-IN for KCC-Advisor-4B's screen(answer, crop=...). That model card says its banned_list.json
  holds, per pesticide, status, order, aliases, restricted crops and allowed formulation, checked 2026-10-14, and
  screen() returns the banned/restricted products an answer names. The real file is gated, so this stand-in applies
  OUR national official rules (checker_use=main, jurisdiction India) as they stand on SCREEN_DATE, i.e. crop- and
  formulation-aware but blind to the call date; no state rules; no negation filter.
"""
import csv, json, re, sys, unicodedata, os
from collections import Counter, defaultdict
import duckdb
import pyarrow as pa, pyarrow.parquet as pq
from rapidfuzz import fuzz, process

label, glob, rules_path, out_dir, cropmap_dir = sys.argv[1:6]
glob, rules_path, out_dir, cropmap_dir = (os.path.abspath(x) for x in (glob, rules_path, out_dir, cropmap_dir))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crop_lexicon as CL
rules = list(csv.DictReader(open(rules_path, encoding="utf-8")))
SCREEN_DATE = "2026-10-14"

# ---------------- lexicon
LEX = {}
for r in rules:
    a = r["active"]
    if a not in LEX and (r["synonyms_latin"] or r["indic_names"]):
        LEX[a] = (r["synonyms_latin"].split("|") if r["synonyms_latin"] else [], r["trade_names"].split("|") if r["trade_names"] else [],
                  r["indic_names"].split("|") if r["indic_names"] else [], int(r["in_flat_list"]))
FLAT = {a for a, v in LEX.items() if v[3]}

def norm_indic(s):
    s = unicodedata.normalize("NFC", s).replace("़", "")  # drop nukta
    return s.replace("ी", "ि").replace("ू", "ु").replace("ॉ", "ो").replace("ॅ", "े").replace("ाई", "ाइ").replace("ई", "इ")

lat_terms = []
for a, (lat, br, ind, flat) in LEX.items():
    for s in lat: lat_terms.append((s, a, "name"))
    for s in br: lat_terms.append((s, a, "brand"))
lat_terms.sort(key=lambda t: -len(t[0]))
TERM2 = {t[0]: (t[1], t[2]) for t in lat_terms}
LAT_RX = re.compile(r"(?<![a-z])(" + "|".join(re.escape(t[0]).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*") for t in lat_terms) + r")(?![a-z])")
def term_key(m):
    s = re.sub(r"[\s\-]+", " ", m)
    for t, v in TERM2.items():
        if re.sub(r"[\s\-]+", " ", t) == s:
            return v
    return None
_tk = {}
FUZZ = {s: a for a, v in LEX.items() for s in v[0] if " " not in s and len(s) >= 7}
FUZZ_KEYS = list(FUZZ)
NOT_TARGET = {"butachlor", "metachlor", "pretilachlor", "acetochlor", "metolachlor", "diuron", "fluchloralin", "pendimethalin", "triadimefon",
              "phosalone", "phenthoate", "omethoate", "hexaconazole", "tebuconazole", "difenoconazole", "permethrin", "cypermethrin",
              "fenvalerate", "fenpropathrin", "diafenthiuron", "difenthiuron", "methyl", "thiodicarb", "carbosulfon", "simazin", "ametryn",
              "prometryn", "metribuzin", "triclopyr", "chlorfluazuron", "chlorantraniliprole", "chlorothalonil", "carboxin", "carbon",
              "monocrop", "malathi", "parathi", "bifenazate", "quizalofop", "dimethomorph", "methomyle", "propineb", "propargite",
              "imazethapyr", "crotophos", "fenitrothion", "fenthion", "flufenacet", "flonicamid", "fipronil", "profenofos", "triazophos", "dichlorvos",
              "nitrogen", "nitrogenous"}
TOK = re.compile(r"[a-z][a-z\-]{6,}")
_fz = {}
def fuzzy_hits(t):
    out = []
    for m in TOK.finditer(t):
        w = m.group(0).strip("-")
        if w in FUZZ or w in NOT_TARGET or len(w) < 7:
            continue
        if w not in _fz:
            r = process.extractOne(w, FUZZ_KEYS, scorer=fuzz.ratio, score_cutoff=90)
            _fz[w] = FUZZ[r[0]] if r else None
        if _fz[w]:
            out.append((_fz[w], w, m.start(), "fuzzy"))
    return out
INDIC = [(norm_indic(v), a) for a, v in LEX.items() for v in v[2]]

# ---------------- negation / warning detector
NEG_BEFORE = re.compile(r"(do\s*n[o']?t|dont|never|not\s+to)\s+(use|spray|apply|recommend)|avoid(ing)?\s+(the\s+)?(use|using|spray|spraying|application)|"
                        r"banned|ban\s+on|prohibit|restricted|not\s+recommended|should\s+not|illegal|"
                        r"प्रतिबंध|प्रतिबन्ध|बैन|वर्जित|ना\s*करें|न\s*करें|प्रयोग\s*न|પ્રતિબંધ|ભલામણ\s*નથી|વાપરવી\s*નહી|बंदी")
NEG_AFTER = re.compile(r"^.{0,60}?(is|are|has been|have been|was|were)?\s*(banned|prohibited|restricted|not\s+recommended|not\s+allowed|illegal)|"
                       r"^.{0,60}?(प्रतिबंधित|प्रतिबंध|बैन|वर्जित|ना\s*करें|न\s*करें|का\s*प्रयोग\s*न|ભલામણ\s*નથી|પ્રતિબંધ|વાપરવી\s*નહી)")
AVOID_NAME = re.compile(r"avoid(ing)?\s+\S{0,20}$")
SENT = re.compile(r"[.!?|\n।;,]")
SENT_POST = re.compile(r"[.!?|\n।;]")

def negated(text, pos, end):
    s0 = max(0, pos - 60)
    pre = text[s0:pos]
    cut = [m.end() for m in SENT.finditer(pre)]
    if cut: pre = pre[cut[-1]:]
    post = text[end:end + 80]
    c = SENT_POST.search(post)
    if c: post = post[:c.start()]
    m = NEG_BEFORE.search(pre)
    if m: return m.group(0)
    if AVOID_NAME.search(pre): return "avoid"
    m = NEG_AFTER.search(post)
    if m: return m.group(0).strip()[-30:]
    return ""

# ---------------- crops
NAME_MAP = {r["crop_name"].lower().strip(): set(filter(None, r["keys"].split("|"))) for r in csv.DictReader(open(os.path.join(cropmap_dir, "crop_name_map.csv"), encoding="utf-8"))}
CODE_MAP = {r["code"]: r["mapped_key"] for r in csv.DictReader(open(os.path.join(cropmap_dir, "crop_code_map.csv"), encoding="utf-8")) if r["mapped_key"]}
PLACEHOLDER = {"0", "9999", "-1"}
VEG_STRICT = set(CL.VEG_STRICT)
VEG_BROAD = set(CL.VEG_BROAD) | {"peaambig"}
FRUIT = set(CL.FRUIT); RAWFV = set(CL.RAWFV)
NONINFO = re.compile(r"^\s*$|^others?$|^other$|^na$", re.I)

def crops_of(crop_field, query):
    cf = crop_field.lower().strip()
    if re.fullmatch(r"-?\d+", cf):
        if cf in CODE_MAP and cf not in PLACEHOLDER:
            ks = {CODE_MAP[cf]}
            if "paddy" in ks and re.search(r"basmati|बासमती", query.lower()): ks.add("basmati")
            return ks, "code_map"
        cf = ""
    if not NONINFO.match(cf):
        ks = set(NAME_MAP[cf]) if cf in NAME_MAP else CL.crops_in(cf)
        if ks:
            if "paddy" in ks and re.search(r"basmati|बासमती", query.lower()):
                ks.add("basmati")
            return ks, "crop_field"
        return set(), "crop_field_unmapped"
    ks = CL.crops_in(query)
    return ks, ("query" if ks else "none")

# ---------------- OPTIONAL: real KCC-Advisor-4B screen() (only if ADVISOR_DIR is set and holds advisor.py + banned_list.json)
ADV = None; ADV_META = {"enabled": False}; ADV_RX = None
NAME2DATE = {}
for r in rules:
    if r["jurisdiction"] == "India" and r["checker_use"] in ("main", "flat_only") and r["valid_from"]:
        for s in [r["active"]] + (r["synonyms_latin"].split("|") if r["synonyms_latin"] else []) + (r["trade_names"].split("|") if r["trade_names"] else []):
            s = s.lower().strip()
            if s: NAME2DATE[s] = min(NAME2DATE.get(s, "9999"), r["valid_from"])
_adv_dir = os.environ.get("ADVISOR_DIR")
if _adv_dir and os.path.exists(os.path.join(_adv_dir, "advisor.py")):
    import ast, time as _t
    os.chdir(_adv_dir)
    _src = open("advisor.py", encoding="utf-8").read()
    _ns = {"__file__": os.path.join(_adv_dir, "advisor.py"), "__name__": "advisor_stub"}
    _skipped = []
    for node in ast.parse(_src).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] in ("torch", "transformers", "vllm", "accelerate", "crisis_guard") for m in mods):
                _skipped.append("import " + ",".join(mods)); continue
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test): continue
        try:
            exec(compile(ast.Module([node], []), "advisor.py", "exec"), _ns)
        except Exception as e:
            _skipped.append(f"{type(node).__name__}: {type(e).__name__}: {str(e)[:80]}")
    ADV = _ns.get("screen")
    ADV_META = {"enabled": ADV is not None, "skipped_nodes": _skipped[:30]}
    try:
        _bl = json.load(open("banned_list.json", encoding="utf-8"))
        _names = set()
        def _walk(o, k=""):
            if isinstance(o, dict):
                for kk, vv in o.items(): _walk(vv, kk)
            elif isinstance(o, list):
                for vv in o: _walk(vv, k)
            elif isinstance(o, str) and any(t in k.lower() for t in ("name", "alias", "synonym", "trade", "brand", "native")) and 3 <= len(o) <= 60:
                _names.add(o.lower())
        _walk(_bl)
        ents = _bl if isinstance(_bl, list) else (_bl.get("pesticides") or _bl.get("items") or list(_bl.values()) if isinstance(_bl, dict) else [])
        ADV_META["banned_list_entries"] = len(ents) if isinstance(ents, list) else None
        ADV_META["banned_list_first_entry_keys"] = sorted(ents[0].keys()) if isinstance(ents, list) and ents and isinstance(ents[0], dict) else None
        ADV_META["prefilter_terms"] = len(_names)
        _names |= {norm_indic(x) for x in _names}
        if _names:
            ADV_RX = re.compile("|".join(re.escape(x) for x in sorted(_names, key=len, reverse=True)))
    except Exception as e:
        ADV_META["banned_list_error"] = repr(e)[:200]
ADV_FLAGS = []; ADV_STATS = Counter(); ADV_T = 0.0; ADV_SAMPLE = []

def adv_crop_name(crop_field):
    cf = crop_field.strip()
    if re.fullmatch(r"-?\d+", cf):
        return CODE_MAP.get(cf, "") if cf not in PLACEHOLDER else ""
    return "" if NONINFO.match(cf) else cf

def run_adv(rid, a, crop, q, d, st):
    global ADV_T
    if ADV is None: return
    if ADV_T > 600: ADV_STATS["skipped_time_budget"] += 1; return
    if ADV_RX is not None and not ADV_RX.search(a.lower()) and not ADV_RX.search(norm_indic(a)):
        ADV_STATS["prefilter_no_name"] += 1; return
    import time as _t
    t1 = _t.time(); ADV_STATS["screened"] += 1
    try:
        try: out = ADV(a, crop=adv_crop_name(crop))
        except TypeError: out = ADV(a)
    except Exception as e:
        ADV_STATS["errors"] += 1
        if ADV_STATS["errors"] <= 3: ADV_META.setdefault("error_examples", []).append(repr(e)[:200])
        ADV_T += _t.time() - t1; return
    ADV_T += _t.time() - t1
    if out:
        names = []
        for o in (out if isinstance(out, list) else [out]):
            names.append(str(o.get("name", o) if isinstance(o, dict) else o).lower())
        if len(ADV_SAMPLE) < 3: ADV_SAMPLE.append(json.loads(json.dumps(out, default=str))[:3] if isinstance(out, list) else str(out)[:300])
        dates = [NAME2DATE.get(nm) for nm in names]
        known = [x for x in dates if x]
        ADV_FLAGS.append({"rid": rid, "date": d, "state": st, "crop_passed": adv_crop_name(crop), "names": names,
                          "preban_all_known": bool(known) and len(known) == len(names) and all(x > d for x in known),
                          "any_unknown_name": len(known) < len(names)})

def crop_set(spec, veg):
    if spec == "all" or spec == "": return None
    if spec == "VEG": return veg
    if spec == "FRUITVEG": return veg | FRUIT
    if spec == "RAWFV": return RAWFV
    return set(spec.split("|"))

# ---------------- use-scope handlers
TERMITE = re.compile(r"termite|white\s*ant|deemak|dimak|दीमक|उधई|ઉધઈ")
LOCUST_HH = re.compile(r"locust|टिड्डी|household|mosquito|public\s*health|मच्छर")
HOUSEHOLD = re.compile(r"household|cockroach|mosquito|घरेलू|मच्छर")
SEEDPS = re.compile(r"potato|sugarcane|\bsetts?\b|आलू|गन्ना|बटाटा")
FORM_MP = re.compile(r"50\s*%?\s*e\.?\s*c|2\s*%?\s*(d\.?\s*p|dust)|metacid|मेटासिड")
CG = re.compile(r"\b3\s*%?\s*c\.?\s*g\b|encapsulated")
FUMIG = re.compile(r"fumigat|cotton\s*bale")
SPRAY = re.compile(r"spray|foliar|छिड़काव|छिडकाव|छिड़कें|स्प्रे")
SEEDTR = re.compile(r"seed\s*(treat|dress)|बीज\s*उपचार|बीजोपचार")
FORM_CF50SP = re.compile(r"(carbofur[ao]n|furadan)\W{0,6}50\s*%?\s*s\.?\s*p\b")
FORM_MET24 = re.compile(r"(methomyl|lannate|dunet)\W{0,6}24\s*%?\s*(s?\.?\s*l\b|liquid)")
FORM_MET125 = re.compile(r"(methomyl|lannate|dunet)\W{0,6}12\.5\s*%?\s*(s?\.?\s*l\b|liquid)")
FORM_PH85 = re.compile(r"(phosphamidon|dimecron)\W{0,6}85\s*%?\s*(s\.?\s*l\b|w\.?\s*s\.?\s*c)")

def use_violation(rule, ctx, crops):
    rid = rule["rule_id"]
    if rid.startswith("N1472-lindane"): return not TERMITE.search(ctx)
    if rid.startswith("N46-fenthion") or rid.startswith("N706-fenitrothion"): return not LOCUST_HH.search(ctx)
    if rid.startswith("N45-diazinon"): return not HOUSEHOLD.search(ctx)
    if rid.startswith("N681-memc"): return not (crops & {"potato", "sugarcane"} or SEEDPS.search(ctx))
    if rid.startswith("N680-methyl_parathion"): return bool(FORM_MP.search(ctx))
    if rid.startswith("N4294-carbofuran"): return not CG.search(ctx)
    if rid.startswith("N569-captafol"): return bool(SPRAY.search(ctx)) and not SEEDTR.search(ctx)
    if rid.startswith("N569b-sodium_cyanide"): return not FUMIG.search(ctx)
    if rid.startswith("N3951-sodium_cyanide"): return not FUMIG.search(ctx)
    if rid.startswith("N678-carbofuran50SP"): return bool(FORM_CF50SP.search(ctx))
    if rid.startswith("N-form-methomyl24L"): return bool(FORM_MET24.search(ctx))
    if rid.startswith("N-form-methomyl12.5L"): return bool(FORM_MET125.search(ctx))
    if rid.startswith("N-form-phosphamidon85SL"): return bool(FORM_PH85.search(ctx))
    return True

C2DATE = {}
for r in rules:
    if r["jurisdiction"] == "India" and r["active"] in FLAT and r["valid_from"] and r["rule_type"] in ("N-FULL", "N-USE") and not r["valid_to"]:
        C2DATE[r["active"]] = min(C2DATE.get(r["active"], "9999"), r["valid_from"])

def applies(rule, d, state, crops, veg, ctx):
    if not rule["valid_from"] or d < rule["valid_from"]: return False
    if rule["valid_to"] and d > rule["valid_to"]: return False
    if rule["jurisdiction"] != "India" and rule["jurisdiction"] != state: return False
    cs = crop_set(rule["crop_scope"], veg)
    if cs is not None and not (crops & cs): return False
    if rule["crop_except"] and crops & set(rule["crop_except"].split("|")): return False
    if rule["rule_type"] in ("N-USE", "N-FORM") and not use_violation(rule, ctx, crops): return False
    return True

SEC3DATE = {"monocrotophos": "2005-10-10", "fenitrothion": "2007-05-03", "ddt": "1989-05-26", "dazomet": "2008-12-31",
            "carbofuran": "2023-10-03", "chlorpyrifos": "2023-10-03", "dimethoate": "2023-10-03", "malathion": "2023-10-03",
            "mancozeb": "2023-10-03", "oxyfluorfen": "2023-10-03", "quinalphos": "2023-10-03", "captafol": "1989-07-25",
            "trifluralin": "2018-08-08"}

RULES_BY_ACTIVE = defaultdict(list)
for r in rules:
    RULES_BY_ACTIVE[r["active"]].append(r)
VARIANTS = {
    "c3": ({"main"}, VEG_STRICT, True),
    "c3_noneg": ({"main"}, VEG_STRICT, False),
    "c3_vegbroad": ({"main"}, VEG_BROAD, True),
    "c3_plus_secondary": ({"main", "secondary"}, VEG_STRICT, True),
    "c3_plus_dimethoate": ({"main", "sensitivity"}, VEG_STRICT, True),
}
SCRUB = [(re.compile(r"\+?\d[\d\s\-]{7,}\d"), "[NUM]"), (re.compile(r"[\w.\-]+@[a-z][\w\-]*\.(?:com|in|org|net|gov|nic|co)\b", re.I), "[EMAIL]")]
def scrub(s):
    for rx, rep in SCRUB: s = rx.sub(rep, s)
    return s

con = duckdb.connect()
if glob.endswith(".jsonl"):  # official data.gov.in sample; one row per KCCCallID (overlapping clusters de-duplicated)
    SRC = f"""(select * from read_json_auto('{glob}', format='newline_delimited', union_by_name=true, sample_size=-1) where KCCCallID is not null
              qualify row_number() over (partition by KCCCallID order by _call) = 1)"""
else:
    SRC = f"read_parquet('{glob}')"
cur = con.execute(f"""select row_number() over () - 1 rid, coalesce(KccAns,'') a, coalesce(QueryText,'') q, coalesce(cast(Crop as varchar),'') crop,
    coalesce(StateName,'') st, substr(cast(CreatedOn as varchar),1,10) d from {SRC}""")
recs = []
meta = Counter(); per_year = Counter(); corrupt_year = Counter(); empty_year = Counter(); usable_year = Counter()
crop_src = Counter()
while True:
    rows = cur.fetchmany(50000)
    if not rows: break
    for rid, a, q, crop, st, d in rows:
        if not re.match(r"\d{4}-\d{2}-\d{2}$", d or ""):
            meta["bad_date"] += 1; continue
        y = d[:4]; per_year[y] += 1
        if not a.strip():
            empty_year[y] += 1; continue
        if "???" in a:
            corrupt_year[y] += 1; continue
        usable_year[y] += 1
        run_adv(rid, a, crop, q, d, st)
        al = a.lower()
        hits = []
        for m in LAT_RX.finditer(al):
            t = m.group(0)
            if t not in _tk: _tk[t] = term_key(t)
            v = _tk[t]
            if v: hits.append((v[0], t, m.start(), m.end(), v[1], "lat"))
        for act, w, pos, kind in fuzzy_hits(al):
            hits.append((act, w, pos, pos + len(w), kind, "lat"))
        ai = None
        if any(ord(ch) > 0x900 for ch in a[:400]) or len(a) > 400:
            ai = norm_indic(a)
            for v, act in INDIC:
                p = ai.find(v)
                if p >= 0: hits.append((act, v, p, p + len(v), "indic", "ind"))
        if not hits: continue
        crops, csrc = crops_of(crop, q)
        by_act = defaultdict(list)
        for h in hits: by_act[h[0]].append(h)
        for act, hs in by_act.items():
            negs = []
            for (_, t, p, e, kind, src) in hs:
                txt = al if src == "lat" else ai
                negs.append(negated(txt, p, e))
            neg_all = all(negs)
            h0 = hs[0]; txt0 = al if h0[5] == "lat" else ai
            full_ctx = al + " " + (ai or "")
            c1 = act in FLAT
            c2 = c1 and act in C2DATE and d >= C2DATE[act]
            c2plus3 = c2 or (act in SEC3DATE and d >= SEC3DATE[act])
            crop_src[csrc] += 1
            out = {"rid": rid, "date": d, "year": y, "state": st, "crops": "|".join(sorted(crops)), "crop_src": csrc,
                   "active": act, "negated": neg_all, "c1": c1, "c2": c2, "c2plus3": c2plus3,
                   "snippet": scrub(txt0[max(0, h0[2] - 120): h0[3] + 120]).replace("\n", " "),
                   "ans_key": re.sub(r"\s+", " ", al.strip())[:300]}
            for vn, (uses, veg, negf) in VARIANTS.items():
                fired = [r["rule_id"] + ":" + r["rule_type"] for r in RULES_BY_ACTIVE.get(act, [])
                         if r["checker_use"] in uses and applies(r, d, st, crops, veg, full_ctx)]
                out[vn] = bool(fired) and not (negf and neg_all)
                out[vn + "_rules"] = ";".join(fired)
            # ADDED: date-blind, crop/formulation-aware national screen (stand-in for KCC-Advisor-4B screen())
            sfired = [r["rule_id"] + ":" + r["rule_type"] for r in RULES_BY_ACTIVE.get(act, [])
                      if r["checker_use"] in ("main", "flat_only") and r["jurisdiction"] == "India"
                      and applies(r, SCREEN_DATE, "", crops, VEG_STRICT, full_ctx)]
            out["screen_today"] = bool(sfired)
            out["screen_today_rules"] = ";".join(sfired)
            recs.append(out)

os.makedirs(out_dir, exist_ok=True)
tbl = pa.Table.from_pylist(recs) if recs else pa.table({})
pq.write_table(tbl, os.path.join(out_dir, f"{label}_mentions.parquet"))
res = {"label": label, "usable_per_year": dict(sorted(usable_year.items())), "corrupt_qmarks_per_year": dict(sorted(corrupt_year.items())),
       "empty_per_year": dict(sorted(empty_year.items())), "bad_date": meta["bad_date"], "mentions": len(recs),
       "usable_total": sum(usable_year.values()), "crop_src_of_mentions": dict(crop_src), "screen_date": SCREEN_DATE}
json.dump(res, open(os.path.join(out_dir, f"{label}_meta.json"), "w"), ensure_ascii=False, indent=1)
ADV_META.update({"stats": dict(ADV_STATS), "screen_seconds": round(ADV_T, 1), "flagged_answers": len(ADV_FLAGS), "output_sample": ADV_SAMPLE})
json.dump(ADV_META, open(os.path.join(out_dir, "advisor_meta.json"), "w"), ensure_ascii=False, indent=1, default=str)
with open(os.path.join(out_dir, "advisor_flags.jsonl"), "w", encoding="utf-8") as f:
    for x in ADV_FLAGS: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(json.dumps({k: res[k] for k in ["label", "mentions", "bad_date", "usable_total"]}))
