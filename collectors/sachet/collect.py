"""Collect NDMA SACHET CAP alerts (public RSS + per-alert CAP XML) for research. Writes one JSONL batch per run."""
import datetime, json, os, re, sys, time, urllib.request
RSS = "https://sachet.ndma.gov.in/cap_public_website/rss/rss_india.xml"
UA = {"User-Agent": "research-collector (student project; contact via GitHub repo)"}
out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
def get(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
rss = get(RSS).decode("utf-8", "replace")
ids = sorted(set(re.findall(r"FetchXMLFile\?identifier=(\d+)", rss)))
stamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
n_ok = 0
with open(os.path.join(out_dir, f"sachet-{stamp}.jsonl"), "w", encoding="utf-8") as f:
    for i in ids:
        try:
            xml = get(f"https://sachet.ndma.gov.in/cap_public_website/FetchXMLFile?identifier={i}").decode("utf-8", "replace")
            f.write(json.dumps({"identifier": i, "fetched_utc": stamp, "cap_xml": xml}, ensure_ascii=False) + "\n")
            n_ok += 1
        except Exception as e:
            f.write(json.dumps({"identifier": i, "fetched_utc": stamp, "error": str(e)[:200]}) + "\n")
        time.sleep(0.5)
print(json.dumps({"rss_ids": len(ids), "fetched": n_ok, "stamp": stamp}))
