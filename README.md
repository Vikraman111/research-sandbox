# research-sandbox

Throwaway compute for the Research Analyst bot.

Each job lives in `jobs/<name>/` (`main.py`, optional `requirements.txt`) and runs through the `sandbox` workflow on a fresh GitHub-hosted VM. The VM is destroyed when the run ends, runs are capped at 20 minutes, and results are uploaded as an artifact kept for 7 days.

Secrets: `GROQ_API_KEY` (Actions secret). Never commit keys.
