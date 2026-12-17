"""Smoke test: proves the sandbox runs Python, has internet and SQLite, and sees model keys."""
import argparse, json, os, platform, sqlite3, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
args = parser.parse_args()

db = sqlite3.connect(":memory:")
db.execute("create table t (x int)")
db.executemany("insert into t values (?)", [(i,) for i in range(10)])
with urllib.request.urlopen("https://huggingface.co/api/datasets/birdsql/bird_mini_dev", timeout=20) as r:
    hf_status = r.status

result = {"python": platform.python_version(), "cpus": os.cpu_count(),
          "sqlite_sum": db.execute("select sum(x) from t").fetchone()[0],
          "internet_hf_status": hf_status,
          "groq_key_present": bool(os.environ.get("GROQ_API_KEY")),
          "groq_fallback_present": bool(os.environ.get("GROQ_API_KEY_FALLBACK")),
          "gemini_key_present": bool(os.environ.get("GEMINI_API_KEY"))}
with open(os.path.join(args.out, "results.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result))
