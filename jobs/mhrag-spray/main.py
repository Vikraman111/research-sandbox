"""MultiHop-RAG audit pilot: how much does a fixed junk answer score under the official any-token-overlap scorer? 0 model calls."""
import argparse, collections, json, os, re, urllib.request
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); a = p.parse_args()
URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json"
data = json.load(urllib.request.urlopen(URL, timeout=60))

def official(pred, gold):  # copied from qa_evaluate.py (lowercased, whitespace tokens)
    return bool(set(pred.lower().split()).intersection(gold.lower().split()))

golds = [d["answer"] for d in data]
types = [d.get("question_type", "?") for d in data]
n = len(data)
ans_counts = collections.Counter(g.strip().lower() for g in golds)
type_counts = collections.Counter(types)

# Spray strings: built only from the answer-label distribution (no question text used).
top_tokens = collections.Counter(t for g in golds for t in g.lower().split())
spray_fixed = "yes no before after insufficient information"
spray_top10 = " ".join(t for t, _ in top_tokens.most_common(10))
spray_top30 = " ".join(t for t, _ in top_tokens.most_common(30))
res = {}
for name, s in [("yes", "yes"), ("no", "no"), ("fixed6", spray_fixed), ("top10", spray_top10), ("top30", spray_top30)]:
    hits = [official(s, g) for g in golds]
    by_type = {t: round(sum(h for h, ty in zip(hits, types) if ty == t) / type_counts[t], 4) for t in type_counts}
    res[name] = {"string": s, "overall": round(sum(hits) / n, 4), "by_type": by_type}

# Null-query lexical shortcut: how often does the word 'letter' appear in null vs non-null questions?
def has(q, w): return bool(re.search(r"\b" + w + r"\b", q.lower()))
null = [d for d in data if d.get("question_type") == "null_query"]
other = [d for d in data if d.get("question_type") != "null_query"]
lex = {w: {"null": sum(has(d["query"], w) for d in null), "null_total": len(null),
           "other": sum(has(d["query"], w) for d in other), "other_total": len(other)} for w in ["letter", "first letter", "insufficient"]}

out = {"n_questions": n, "question_types": dict(type_counts), "distinct_answers": len(ans_counts),
       "top_answers": ans_counts.most_common(12),
       "yes_no_share": round((ans_counts["yes"] + ans_counts["no"]) / n, 4),
       "spray_scores_official_scorer": res, "null_query_lexical_cues": lex}
json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=2)
print(json.dumps(out)[:3000])
