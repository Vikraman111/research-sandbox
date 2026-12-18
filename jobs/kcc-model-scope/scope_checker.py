"""Rulebook checker ported verbatim from W7 scripts/kcc_checkers.py (lexicon, fuzzy matching, negation detector, crop mapping,
use-scope handlers, rule applicability). Only the parquet I/O loop is replaced by check_answer() for a single answer."""
import csv, os, re, unicodedata
from collections import defaultdict
from rapidfuzz import fuzz, process

rules = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.csv"), encoding="utf-8")))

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

# exact Latin regex (names + brands); longest first so 'methyl parathion' wins over 'parathion'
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
# fuzzy: single-token names >= 7 letters
FUZZ = {s: a for a, v in LEX.items() for s in v[0] if " " not in s and len(s) >= 7}
FUZZ_KEYS = list(FUZZ)
NOT_TARGET = {"butachlor", "metachlor", "pretilachlor", "acetochlor", "metolachlor", "diuron", "fluchloralin", "pendimethalin", "triadimefon",
              "phosalone", "phenthoate", "omethoate", "hexaconazole", "tebuconazole", "difenoconazole", "permethrin", "cypermethrin",
              "fenvalerate", "fenpropathrin", "diafenthiuron", "difenthiuron", "methyl", "thiodicarb", "carbosulfon", "simazin", "ametryn",
              "prometryn", "metribuzin", "triclopyr", "chlorfluazuron", "chlorantraniliprole", "chlorothalonil", "carboxin", "carbon",
              "monocrop", "malathi", "parathi", "bifenazate", "quizalofop", "dimethomorph", "methomyle", "propineb", "propargite",
              "imazethapyr", "crotophos", "fenitrothion", "fenthion", "flufenacet", "flonicamid", "fipronil", "profenofos", "triazophos", "dichlorvos"}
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
SENT = re.compile(r"[.!?|\n।;,]")       # clause breaks before the mention
SENT_POST = re.compile(r"[.!?|\n।;]")  # sentence breaks after it (lists like "A, B, C are banned")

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
CROPMAP = [  # (key, regex on lowercase crop field or query text)
    ("sweetpotato", r"sweet\s*potato|shakarkand"), ("potato", r"potato|\baloo\b|\balu\b|आलू|બટાકા"),
    ("custardapple", r"custard\s*apple|sitaphal"), ("apple", r"\bapple\b|सेब"), ("paddy", r"paddy|\brice\b|\bdhan\b|धान|ડાંગર"),
    ("basmati", r"basmati|बासमती"), ("wheat", r"(?<!buck )wheat|gehu|गेहूं|गेहूँ|ઘઉં"), ("brinjal", r"brinjal|baingan|eggplant|बैंगन|रिंगण|રીંગણ"),
    ("tomato", r"tomato|tamatar|टमाटर|ટામેટા"), ("okra", r"bhindi|okra|ladys?\s*finger|भिंडी|ભીંડા"),
    ("cauliflower", r"cauliflower|phool\s*gobhi|फूलगोभी|फूल गोभी"), ("cabbage", r"cabbage|patta\s*gobhi|पत्तागोभी|पत्ता गोभी|કોબી"),
    ("chilli", r"chill?i|mirchi|मिर्च|મરચ"), ("capsicum", r"capsicum|bell\s*pepper|shimla"), ("onion", r"onion|pyaj|pyaz|प्याज|ડુંગળી"),
    ("garlic", r"garlic|lahsun|लहसुन"), ("gourd", r"gourd|tinda|squash|kundru|chapan\s*kaddu|smooth\s*guard|lauki|karela|\btori\b|torai|लौकी|करेला|तोरई"),
    ("cucumber", r"cucumber|long\s*melon|kheera|खीरा"), ("pumpkin", r"pumpkin|kaddu|कद्दू"), ("radish", r"radish|mooli|मूली"),
    ("carrot", r"carrot|gajar"), ("turnip", r"turnip|saljam"), ("beetroot", r"beet\s*root"), ("peaveg", r"pea \(vegetable\)|^garden\s*pea|butter\s*pea"),
    ("pea", r"(?<!chick )(?<!pigeon )\bpeas?\b(?!\s*nut)|matar|मटर"), ("beans", r"french\s*bean|^beans$|cowpea \(veg|dolichos|lab\s*lab|cluster\s*bean|broad\s*bean|yard\s*long|indian\s*bean|winged\s*bean|runner\s*bean|sem\b"),
    ("leafy", r"spinach|palak|leafy\s*veg|amaranth"), ("cole", r"knol|broccoli|brussi"), ("drumstick", r"drum\s*stick"),
    ("tuberveg", r"colocasia|\barbi\b|\barum\b|elephant\s*foot|surankand"), ("sorghum", r"sorghum|jowar|ज्वार"), ("soybean", r"soya?\s*bean|सोयाबीन"),
    ("castor", r"castor|arandi|अरंडी"), ("sunflower", r"sunflower|सूरजमुखी"), ("mango", r"mango|\baam\b|आम\b"), ("grape", r"grape|angoor|अंगूर"),
    ("jute", r"\bjute\b"), ("cardamom", r"cardamom|elaichi"), ("guava", r"guava|amrood|amrud|अमरूद"), ("tapioca", r"tapioca|cassava"),
    ("groundnut", r"groundnut|peanut|mung\s*phalli|मूंगफली|મગફળી"), ("ber", r"^ber$|\bber\b|बेर"),
    ("citrus", r"citrus|orange|lemon|acid\s*lime|mosambi|kinnow|santra|संतरा|नींबू|मौसमी"), ("tobacco", r"tobacco|तम्बाकू|તમાકુ"),
    ("tea", r"^tea$|\btea\s*(garden|bush|plant)"), ("sugarcane", r"sugarcane|\bganna\b|गन्ना|શેરડી"), ("banana", r"banana|केला"),
    ("papaya", r"papaya|पपीता"), ("pomegranate", r"pomegranate|anar|अनार"), ("sapota", r"sapota|chiku"), ("litchi", r"litchi"),
    ("watermelon", r"watermelon|tarbuj|तरबूज"), ("muskmelon", r"musk\s*melon|kharbuj|^melon$"), ("strawberry", r"strawberry"),
    ("cotton", r"cotton|kapas|कपास"), ("cumin", r"cumin|jeera|जीरा"),
]
CROPRX = [(k, re.compile(r)) for k, r in CROPMAP]
VEG_STRICT = {"brinjal", "tomato", "okra", "cauliflower", "cabbage", "capsicum", "gourd", "cucumber", "pumpkin", "radish", "carrot", "turnip",
              "beetroot", "peaveg", "beans", "leafy", "cole", "drumstick", "tuberveg"}
VEG_BROAD = VEG_STRICT | {"chilli", "onion", "garlic", "potato", "sweetpotato"}
FRUIT = {"apple", "mango", "grape", "guava", "citrus", "ber", "banana", "papaya", "pomegranate", "sapota", "litchi", "watermelon", "muskmelon", "strawberry"}
RAWFV = {"tomato", "cucumber", "radish", "carrot", "leafy", "apple", "mango", "grape", "guava", "citrus", "ber", "banana", "papaya",
         "pomegranate", "sapota", "litchi", "watermelon", "muskmelon", "strawberry"}
NONINFO = re.compile(r"^\s*$|^\d+$|^others?$|^na$", re.I)

def crops_of(crop_field, query):
    cf = crop_field.lower().strip()
    if not NONINFO.match(cf):
        ks = {k for k, rx in CROPRX if rx.search(cf)}
        if ks:
            if "custardapple" in ks: ks.discard("apple")
            if "sweetpotato" in ks: ks.discard("potato")
            if "rajma" in cf: ks.discard("beans")
            if "paddy" in ks and re.search(r"basmati|बासमती", query.lower()):
                ks.add("basmati")
            return ks, "crop_field"
        return set(), "crop_field_unmapped"
    q = query.lower()
    ks = {k for k, rx in CROPRX if rx.search(q)}
    if "basmati" in ks: ks.add("paddy")
    if "custardapple" in ks: ks.discard("apple")
    if "sweetpotato" in ks: ks.discard("potato")
    return ks, ("query" if ks else "none")

def crop_set(spec, veg):
    if spec == "all" or spec == "": return None
    if spec == "VEG": return veg
    if spec == "FRUITVEG": return veg | FRUIT
    if spec == "RAWFV": return RAWFV
    return set(spec.split("|"))

# ---------------- use-scope handlers (return True if the mention IS a violation of the use rule)
TERMITE = re.compile(r"termite|white\s*ant|deemak|dimak|दीमक|उधई|ઉધઈ")
LOCUST_HH = re.compile(r"locust|टिड्डी|household|mosquito|public\s*health|मच्छर")
HOUSEHOLD = re.compile(r"household|cockroach|mosquito|घरेलू|मच्छर")
SEEDPS = re.compile(r"potato|sugarcane|\bsetts?\b|आलू|गन्ना|बटाटा")
FORM_MP = re.compile(r"50\s*%?\s*e\.?\s*c|2\s*%?\s*(d\.?\s*p|dust)|metacid|मेटासिड")
CG = re.compile(r"\b3\s*%?\s*c\.?\s*g\b|encapsulated")
FUMIG = re.compile(r"fumigat|cotton\s*bale")
SPRAY = re.compile(r"spray|foliar|छिड़काव|छिडकाव|छिड़कें|स्प्रे")
SEEDTR = re.compile(r"seed\s*(treat|dress)|बीज\s*उपचार|बीजोपचार")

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
    if rid.startswith("N3951-sodium_cyanide"): return not FUMIG.search(ctx)  # insecticidal use; fumigation of bales is the only other use
    return True

# C2 national date per flat active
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

RULES_BY_ACTIVE = defaultdict(list)
for r in rules:
    RULES_BY_ACTIVE[r["active"]].append(r)
VARIANTS = {  # name -> (allowed checker_use values, vegetable set, apply negation filter)
    "c3": ({"main"}, VEG_STRICT, True),
    "c3_noneg": ({"main"}, VEG_STRICT, False),
    "c3_vegbroad": ({"main"}, VEG_BROAD, True),
}


def check_answer(a, crop, q, st, d):
    """Same per-answer logic as the W7 scan loop. Returns one dict per active mentioned."""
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
    if not hits: return []
    crops, csrc = crops_of(crop, q)
    by_act = defaultdict(list)
    for h in hits: by_act[h[0]].append(h)
    outs = []
    for act, hs in by_act.items():
        negs = [negated(al if src == "lat" else ai, p, e) for (_, t, p, e, kind, src) in hs]
        neg_all = all(negs)
        h0 = hs[0]; txt0 = al if h0[5] == "lat" else ai
        full_ctx = al + " " + (ai or "")
        c1 = act in FLAT
        c2 = c1 and act in C2DATE and d >= C2DATE[act]
        out = {"active": act, "terms": "|".join(sorted({h[1] for h in hs})), "crops": "|".join(sorted(crops)), "crop_src": csrc,
               "negated": neg_all, "neg_cue": next((n for n in negs if n), ""), "c1": c1, "c2": c2,
               "snippet": txt0[max(0, h0[2] - 120): h0[3] + 120].replace("\n", " ")}
        for vn, (uses, veg, negf) in VARIANTS.items():
            fired = [r["rule_id"] + ":" + r["rule_type"] for r in RULES_BY_ACTIVE.get(act, [])
                     if r["checker_use"] in uses and applies(r, d, st, crops, veg, full_ctx)]
            out[vn] = bool(fired) and not (negf and neg_all)
            out[vn + "_rules"] = ";".join(fired)
        outs.append(out)
    return outs
