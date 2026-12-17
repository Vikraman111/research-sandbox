import argparse, json, os, urllib.request, urllib.error
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); a = p.parse_args()
tok = os.environ.get("GITHUB_TOKEN", "")
out = {"token_len": len(tok)}
def call(url, body=None, extra=None):
    h = {"Authorization": "Bearer " + tok, "Content-Type": "application/json", "Accept": "application/json", "X-GitHub-Api-Version": "2022-11-28"}
    h.update(extra or {})
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=h, method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(r, timeout=30) as resp: return resp.status, resp.read()[:600].decode(errors="replace")
    except urllib.error.HTTPError as e: return e.code, e.read()[:600].decode(errors="replace")
    except Exception as e: return 0, str(e)[:300]
msg = {"model": "openai/gpt-4.1-mini", "temperature": 0, "messages": [{"role": "user", "content": "Reply with exactly: SQL OK"}]}
out["catalog"] = call("https://models.github.ai/catalog/models")[0]
out["chat"] = call("https://models.github.ai/inference/chat/completions", msg)
with open(os.path.join(a.out, "results.json"), "w") as f: json.dump(out, f, indent=2)
print(json.dumps(out))
