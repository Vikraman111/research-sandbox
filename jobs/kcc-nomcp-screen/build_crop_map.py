"""Build KCC crop-name -> crop-key and numeric crop-code -> crop maps from the KCC data itself
(copied verbatim from overnight w12 scripts/build_crop_map.py; coverage json omitted from stdout noise).

Usage: python -I build_crop_map.py <out_dir> <parquet> [<parquet> ...]
"""
import csv, json, os, re, sys
from collections import Counter, defaultdict
import duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop_lexicon import crops_in, VEG_STRICT, VEG_BROAD

MIN_HIT, MIN_SHARE = 10, 0.6
out_dir, globs = sys.argv[1], sys.argv[2:]
NAME_OVERRIDE = {
    "peas (field peas/ garden peas/matar)": {"peaambig"},
    "peas (field peas/garden peas/matar)": {"peaambig"},
    "amaranthus/grain amaranthus": {"grainamaranth"},
    "gobhi sarson": {"mustard"},
    "sugar beet": {"sugarbeet"},
    "melon": {"muskmelon"},
}
con = duckdb.connect()
name_n, name_cat = Counter(), defaultdict(Counter)
code_recs = defaultdict(Counter); code_n = Counter(); code_hit = Counter(); code_cat = defaultdict(Counter)
code_states = defaultdict(Counter)
for g in globs:
    cur = con.execute(f"select coalesce(cast(Crop as varchar),''), coalesce(cast(Category as varchar),''), coalesce(QueryText,''), coalesce(StateName,'') from read_parquet('{g}')")
    while True:
        rows = cur.fetchmany(100000)
        if not rows: break
        for crop, cat, q, st in rows:
            c = crop.strip()
            if re.fullmatch(r"-?\d+", c):
                code_n[c] += 1; code_cat[c][cat] += 1; code_states[c][st] += 1
                ks = crops_in(q)
                if ks:
                    code_hit[c] += 1
                    for k in ks: code_recs[c][k] += 1.0 / len(ks)
            else:
                name_n[c] += 1; name_cat[c][cat] += 1

os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "crop_name_map.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["crop_name", "records", "category_mode", "keys", "veg_strict", "veg_broad"])
    for c, n in name_n.most_common():
        ks = NAME_OVERRIDE.get(c.lower()) or crops_in(c)
        w.writerow([c, n, name_cat[c].most_common(1)[0][0], "|".join(sorted(ks)), int(bool(ks & VEG_STRICT)), int(bool(ks & (VEG_BROAD | {"peaambig"})))])

res = []
for c, n in code_n.most_common():
    kc = code_recs[c].most_common(3)
    hit = code_hit[c]
    top, share = (kc[0][0], kc[0][1] / hit) if kc and hit else ("", 0.0)
    cats = [x for x in code_cat[c].most_common() if x[0] not in ("0", "")]
    mapped = top if hit >= MIN_HIT and share >= MIN_SHARE else ""
    res.append({"code": c, "records": n, "records_with_crop_word": hit, "top_key": top, "top_share": round(share, 3),
                "second": f"{kc[1][0]}:{round(kc[1][1] / hit, 3)}" if len(kc) > 1 and hit else "",
                "category_mode_nonzero": f"{cats[0][0]}:{cats[0][1]}" if cats else "", "top_state": code_states[c].most_common(1)[0][0],
                "mapped_key": mapped, "veg_strict": int(mapped in VEG_STRICT), "veg_broad": int(mapped in VEG_BROAD)})
with open(os.path.join(out_dir, "crop_code_map.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["code", "records", "records_with_crop_word", "top_key", "top_share", "second",
                                      "category_mode_nonzero", "top_state", "mapped_key", "veg_strict", "veg_broad"])
    w.writeheader(); w.writerows(res)

tot = sum(code_n.values()); mapped_recs = sum(r["records"] for r in res if r["mapped_key"])
cov = {"numeric_code_records": tot, "distinct_codes": len(code_n), "codes_mapped": sum(1 for r in res if r["mapped_key"]),
       "records_with_mapped_code": mapped_recs, "share_records_mapped": round(mapped_recs / tot, 4) if tot else None,
       "distinct_crop_names": len(name_n), "params": {"MIN_HIT": MIN_HIT, "MIN_SHARE": MIN_SHARE}}
json.dump(cov, open(os.path.join(out_dir, "crop_map_coverage.json"), "w"), indent=1)
print("cropmap", json.dumps(cov))
