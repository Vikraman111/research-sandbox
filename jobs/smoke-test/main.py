"""Smoke test: Python, SQLite, internet, and a free model call through GitHub Models."""
import argparse, json, os, platform, sqlite3, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
args = parser.parse_args()

db = sqlite3.connect(":memory:")
db.execute("create table t (x int)")
db.executemany("insert into t values (?)", [(i,) for i in range(10)])

with urllib.request.urlopen("https://huggingface.co/api/datasets/birdsql/bird_mini_dev", timeout=20) as r:
    hf_status = r.status

model_reply, model_error = None, None
try:
    req = urllib.request.Request(
        "https://models.github.ai/inference/chat/completions",
        data=json.dumps({"model": "openai/gpt-4o-mini", "temperature": 0,
                         "messages": [{"role": "user", "content": "Reply with exactly: SQL OK"}]}).encode(),
        headers={"Authorization": "Bearer " + os.environ.get("GITHUB_TOKEN", ""), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        model_reply = json.load(r)["choices"][0]["message"]["content"]
except Exception as e:
    model_error = str(e)[:200]

result = {"python": platform.python_version(), "cpus": os.cpu_count(),
          "sqlite_sum": db.execute("select sum(x) from t").fetchone()[0],
          "internet_hf_status": hf_status, "github_models_reply": model_reply,
          "github_models_error": model_error, "groq_key_present": bool(os.environ.get("GROQ_API_KEY"))}
with open(os.path.join(args.out, "results.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result))
