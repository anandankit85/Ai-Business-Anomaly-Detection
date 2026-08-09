# AI Business Anomaly Detection Agent — Version 2

## Portfolio project for a Fresher Data Analyst

### What it demonstrates
- Excel ingestion and cleaning
- KPI / business metric analysis
- Trend detection
- Statistical anomaly detection
- Isolation Forest
- Anomaly severity scoring
- Interactive Streamlit dashboard
- Plotly visualizations
- Generative AI business interpretation
- PDF and JSON reporting
- Automated email alerts

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

python sample_data.py
streamlit run app.py
```

Then upload `sample_business_data.xlsx`.

## AI setup

Set `OPENAI_API_KEY` as an environment variable.

Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="your_key"
```

macOS/Linux:
```bash
export OPENAI_API_KEY="your_key"
```

If no API key is supplied, the dashboard still works and uses deterministic business-context rules.

## Email alerts

For Gmail, create an App Password and use it as `SMTP_PASSWORD`.

Set:
```text
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your_email@gmail.com
SMTP_PASSWORD=your_app_password
ALERT_EMAIL_TO=recipient@example.com
```

The dashboard's manual email action sends alerts for Critical and High anomalies.

For production automation, schedule the Streamlit app's analysis job using a scheduler such as GitHub Actions, cron, Windows Task Scheduler, or a cloud job.

## Detection logic

### Trend
Linear regression slope + percentage movement determine Up / Down / Stable.

### Anomaly
Two methods are combined:
1. Rolling Z-score
2. Isolation Forest

### Severity
Severity considers anomaly strength and latest period-over-period movement:
- Medium
- High
- Critical

## Important portfolio note

The AI layer is instructed not to invent facts and to label interpretations as hypotheses. Statistical detection is performed in Python; the LLM is used for business interpretation rather than replacing the underlying analytics.

## Suggested GitHub project title

**AI-Powered Business Anomaly Detection & Insights Agent**

## Suggested resume bullets

- Built an AI-powered Streamlit analytics agent that ingests multi-sheet Excel workbooks and automatically analyzes business KPIs for trends and anomalies.
- Implemented rolling Z-score and Isolation Forest techniques to detect unusual metric behavior and classify anomalies by severity.
- Developed interactive Plotly dashboards with KPI cards, trend charts, anomaly monitoring and metric-level drill-downs.
- Integrated Generative AI to convert statistical findings into executive-level business insights and prioritized recommendations.
- Automated PDF/JSON reporting and email alerts for high-severity anomalies using Python SMTP.
