## CSV to Insights Bot

Lightweight CLI that auto-detects CSV encoding and delimiter, infers column schema, and outputs a concise summary (row/column counts, null percentages, unique counts, top values, numeric/date ranges). Optionally posts the summary to Slack and/or Microsoft Teams via incoming webhooks.

### Setup (Windows PowerShell)
1. Create virtual environment:
```powershell
python -m venv .venv
```
2. Install dependencies (no activation needed):
```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

### Usage
- Basic:
```powershell
.\\.venv\\Scripts\\python.exe .\\csv_insights_bot.py --csv path\\to\\your.csv
```
- With sampling and wider column budget:
```powershell
.\\.venv\\Scripts\\python.exe .\\csv_insights_bot.py --csv path\\to\\your.csv --sample-rows 100000 --max-columns 15
```
- With explicit webhooks (optional):
```powershell
.\\.venv\\Scripts\\python.exe .\\csv_insights_bot.py --csv path\\to\\your.csv --slack-webhook "<SLACK_URL>" --teams-webhook "<TEAMS_URL>"
```
- Or set environment variables once per session:
```powershell
$env:SLACK_WEBHOOK_URL = "<SLACK_URL>"
$env:TEAMS_WEBHOOK_URL = "<TEAMS_URL>"
.\\.venv\\Scripts\\python.exe .\\csv_insights_bot.py --csv path\\to\\your.csv
```

### Notes
- Encoding and delimiter are auto-detected; override with `--encoding` and `--delimiter` if needed.
- `--sample-rows` reads only the first N rows for faster iteration on large files.
- Output includes: high-null columns (>=50%), high-cardinality columns (ID-like), and detected date columns.
