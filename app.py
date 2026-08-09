import os, io, json, smtplib
from datetime import datetime
from email.message import EmailMessage

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest
from scipy.stats import linregress
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from openai import OpenAI

st.set_page_config(page_title="AI Business Anomaly Agent", page_icon="📊", layout="wide")

# -----------------------------
# Core analytics
# -----------------------------
def find_date_column(df):
    scored=[]
    for c in df.columns:
        parsed=pd.to_datetime(df[c], errors="coerce")
        name=str(c).lower()
        score=(3 if parsed.notna().mean() >= .7 else 0) + (2 if any(k in name for k in ["date","day","week","month","time"]) else 0)
        if score: scored.append((score,c))
    return max(scored)[1] if scored else None

def prepare_df(df):
    df=df.dropna(how="all").dropna(axis=1, how="all").copy()
    date_col=find_date_column(df)
    if date_col:
        df[date_col]=pd.to_datetime(df[date_col], errors="coerce")
        df=df.sort_values(date_col)
    return df,date_col

def metric_analysis(df, metric, lookback=14, z_threshold=2.5):
    s=pd.to_numeric(df[metric], errors="coerce")
    valid=s.dropna()
    if len(valid)<8:
        return None
    x=np.arange(len(valid))
    slope,_,r,p,_=linregress(x,valid.values)
    mean=abs(valid.mean()) or 1
    pct=((valid.iloc[-1]-valid.iloc[0])/mean)*100
    direction="Up" if slope>0 and pct>=5 else "Down" if slope<0 and pct<=-5 else "Stable"

    roll_mean=valid.rolling(lookback,min_periods=5).mean()
    roll_std=valid.rolling(lookback,min_periods=5).std().replace(0,np.nan)
    z=((valid-roll_mean)/roll_std).abs()
    zflag=z>z_threshold

    contamination=min(max(3/len(valid),.03),.12)
    iso=IsolationForest(contamination=contamination,random_state=42)
    pred=iso.fit_predict(valid.to_numpy().reshape(-1,1))
    iflag=pd.Series(pred==-1,index=valid.index)
    flags=(zflag.fillna(False)|iflag)

    latest_idx=valid.index[-1]
    latest_anomaly=bool(flags.loc[latest_idx])
    latest=float(valid.iloc[-1])
    previous=float(valid.iloc[-2])
    change_pct=((latest-previous)/(abs(previous) or 1))*100

    severity="Normal"
    if latest_anomaly:
        score=max(abs(float(z.loc[latest_idx])) if pd.notna(z.loc[latest_idx]) else 0, 3)
        if score>=4.5 or abs(change_pct)>=25: severity="Critical"
        elif score>=3.5 or abs(change_pct)>=15: severity="High"
        else: severity="Medium"

    return {
        "metric":str(metric),"direction":direction,"latest":latest,
        "previous":previous,"change_pct":change_pct,"period_change_pct":pct,
        "slope":float(slope),"r2":float(r*r),"p_value":float(p),
        "anomaly":latest_anomaly,"severity":severity,
        "anomaly_count":int(flags.sum()),"latest_index":latest_idx,
        "z_score":float(z.loc[latest_idx]) if pd.notna(z.loc[latest_idx]) else 0,
        "series":valid
    }

def analyze_workbook(xls, lookback, z_threshold):
    sheets=pd.read_excel(xls, sheet_name=None)
    all_results=[]
    prepared={}
    for name,raw in sheets.items():
        df,date_col=prepare_df(raw)
        prepared[name]=(df,date_col)
        numeric=[c for c in df.select_dtypes(include=np.number).columns if df[c].nunique(dropna=True)>=3]
        for m in numeric:
            result=metric_analysis(df,m,lookback,z_threshold)
            if result:
                result["sheet"]=name
                result["date_col"]=date_col
                all_results.append(result)
    return prepared,all_results

# -----------------------------
# AI business interpretation
# -----------------------------
def heuristic_context(r):
    m=r["metric"].lower()
    d=r["direction"]
    move=r["period_change_pct"]
    ctx=[]
    if d=="Down":
        ctx.append(f"{r['metric']} is declining ({move:.1f}% over the observed period).")
    elif d=="Up":
        ctx.append(f"{r['metric']} is increasing ({move:.1f}% over the observed period).")
    else:
        ctx.append(f"{r['metric']} is broadly stable.")
    if r["anomaly"]:
        ctx.append(f"The latest observation is unusual versus recent history, with anomaly severity {r['severity']}.")
    if any(k in m for k in ["revenue","sales","gmv","booking","order"]):
        ctx.append("Review demand, conversion, pricing, customer mix and cancellations.")
    elif any(k in m for k in ["cost","expense","fuel","spend"]):
        ctx.append("Review supplier/input costs, utilization, volume mix and unusual one-off expenses.")
    elif any(k in m for k in ["margin","profit","ebitda"]):
        ctx.append("Compare price realization, volume and variable costs to understand profitability pressure.")
    elif any(k in m for k in ["delivery","delay","turnaround","sla","time"]):
        ctx.append("Review capacity, process bottlenecks, delays and service-level performance.")
    elif any(k in m for k in ["customer","user","retention","churn"]):
        ctx.append("Review acquisition, retention, satisfaction and segment-level behavior.")
    return " ".join(ctx)

def ai_insight(results):
    api_key=os.getenv("OPENAI_API_KEY","")
    if not api_key:
        return None
    client=OpenAI(api_key=api_key)
    payload=[{k:v for k,v in r.items() if k not in ["series","latest_index"]} for r in results]
    prompt=f"""You are a senior business/data analyst. Analyze these Excel KPI findings.
Return concise executive insights. Identify the most important increases, decreases and anomalies,
possible cross-metric relationships, business impact, and 3 prioritized actions.
Do not invent facts. Clearly label hypotheses as hypotheses.
Data:
{json.dumps(payload, default=str)}"""
    resp=client.responses.create(model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"), input=prompt)
    return resp.output_text

def make_pdf(results, executive_summary):
    buf=io.BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=36,leftMargin=36,topMargin=36,bottomMargin=36)
    styles=getSampleStyleSheet()
    story=[Paragraph("AI Business Anomaly Analysis Report",styles["Title"]),
           Paragraph(datetime.now().strftime("%d %b %Y, %H:%M"),styles["Normal"]),Spacer(1,12),
           Paragraph("Executive Summary",styles["Heading2"]),
           Paragraph(executive_summary.replace("\n","<br/>"),styles["BodyText"]),Spacer(1,12)]
    data=[["Sheet","Metric","Direction","Severity","Latest","Change %","Anomaly"]]
    for r in results:
        data.append([r["sheet"],r["metric"],r["direction"],r["severity"],f"{r['latest']:.2f}",f"{r['change_pct']:.1f}%",str(r["anomaly"])])
    t=Table(data,repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f2937")),
                           ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.25,colors.grey),
                           ("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [t]
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()

def send_alert(results, executive_summary, recipient, smtp_host, smtp_port, username, password):
    alerts=[r for r in results if r["anomaly"] and r["severity"] in ["Critical","High"]]
    if not alerts: return False
    body="AI Business Anomaly Alert\n\n"+executive_summary+"\n\n"
    for r in alerts:
        body += f"- {r['sheet']} / {r['metric']}: {r['severity']} anomaly; latest={r['latest']:.2f}; period change={r['period_change_pct']:.1f}%\n"
        body += heuristic_context(r)+"\n\n"
    msg=EmailMessage()
    msg["Subject"]="🚨 AI Business Anomaly Alert"
    msg["From"]=username; msg["To"]=recipient; msg.set_content(body)
    with smtplib.SMTP(smtp_host,int(smtp_port)) as s:
        s.starttls(); s.login(username,password); s.send_message(msg)
    return True

# -----------------------------
# UI
# -----------------------------
st.title("📊 AI Business Anomaly Detection Agent")
st.caption("Portfolio project for Fresher Data Analyst — Excel → KPI trends → anomaly detection → AI business insights → alerts")

with st.sidebar:
    st.header("⚙️ Analysis Settings")
    lookback=st.slider("Rolling lookback",7,30,14)
    z_threshold=st.slider("Anomaly sensitivity (Z-score)",1.5,4.0,2.5,.1)
    st.divider()
    st.header("🤖 AI")
    use_ai=st.checkbox("Generate AI business insights",True)
    st.divider()
    st.header("📧 Email Alerts")
    email_enabled=st.checkbox("Enable email alerts",False)
    recipient=st.text_input("Alert recipient",os.getenv("ALERT_EMAIL_TO",""))
    smtp_host=st.text_input("SMTP host",os.getenv("SMTP_HOST","smtp.gmail.com"))
    smtp_port=st.text_input("SMTP port",os.getenv("SMTP_PORT","587"))
    smtp_user=st.text_input("SMTP username",os.getenv("SMTP_USERNAME",""))
    smtp_pass=st.text_input("SMTP password / app password",type="password")

uploaded=st.file_uploader("Upload Excel workbook (.xlsx)",type=["xlsx"])

if uploaded:
    prepared,results=analyze_workbook(uploaded,lookback,z_threshold)
    if not results:
        st.error("No usable numeric metrics were found. Add a date column and numeric KPI columns.")
        st.stop()

    # Keep full result set but focus dashboard on all analyzed metrics
    total=len(results); anomalies=sum(r["anomaly"] for r in results)
    ups=sum(r["direction"]=="Up" for r in results); downs=sum(r["direction"]=="Down" for r in results)

    c1,c2,c3,c4=st.columns(4)
    c1.metric("Metrics analyzed",total)
    c2.metric("Anomalies",anomalies)
    c3.metric("Trending up",ups)
    c4.metric("Trending down",downs)

    tabs=st.tabs(["📌 Executive Summary","🚨 Anomalies","📈 Trends","🔍 Metric Explorer","📄 Report"])

    with tabs[0]:
        st.subheader("Business Overview")
        if use_ai:
            with st.spinner("Generating AI business interpretation..."):
                ai=ai_insight(results)
        else: ai=None
        if ai:
            summary=ai
            st.markdown(ai)
        else:
            critical=[r for r in results if r["severity"]=="Critical"]
            high=[r for r in results if r["severity"]=="High"]
            summary=(f"Analyzed {total} metrics across {len(prepared)} sheet(s). "
                     f"{anomalies} latest anomalies detected; {ups} metrics trend upward and {downs} trend downward.\n\n"
                     f"Priority attention: {len(critical)} critical and {len(high)} high-severity anomalies.")
            st.info(summary)
        st.subheader("Metric Direction")
        counts=pd.DataFrame({"Direction":["Up","Down","Stable"],"Count":[ups,downs,total-ups-downs]})
        st.plotly_chart(px.bar(counts,x="Direction",y="Count",title="KPI direction overview"),use_container_width=True)

    with tabs[1]:
        st.subheader("Anomaly Monitor")
        adf=pd.DataFrame([{k:r[k] for k in ["sheet","metric","direction","severity","latest","previous","change_pct","period_change_pct","z_score","anomaly_count"]} for r in results if r["anomaly"]])
        if adf.empty:
            st.success("No latest anomalies detected.")
        else:
            sev_order={"Critical":0,"High":1,"Medium":2,"Normal":3}
            adf["_o"]=adf["severity"].map(sev_order)
            adf=adf.sort_values("_o").drop(columns="_o")
            st.dataframe(adf,use_container_width=True,hide_index=True)
            for r in sorted([x for x in results if x["anomaly"]],key=lambda x:sev_order[x["severity"]]):
                with st.expander(f"{r['severity']} — {r['metric']} ({r['sheet']})"):
                    st.write(heuristic_context(r))

    with tabs[2]:
        st.subheader("Trend Analysis")
        tdf=pd.DataFrame([{"Metric":r["metric"],"Direction":r["direction"],"Period change %":r["period_change_pct"]} for r in results])
        fig=px.bar(tdf.sort_values("Period change %"),x="Metric",y="Period change %",color="Direction",title="Metric movement over observed period")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig,use_container_width=True)

    with tabs[3]:
        names=[f"{r['sheet']} — {r['metric']}" for r in results]
        choice=st.selectbox("Select a metric",names)
        idx=names.index(choice); r=results[idx]
        df,date_col=prepared[r["sheet"]]
        plotdf=df[[date_col,r["metric"]]].dropna() if date_col else df[[r["metric"]]].dropna().reset_index()
        x=date_col if date_col else "index"
        fig=px.line(plotdf,x=x,y=r["metric"],markers=True,title=f"{r['metric']} trend")
        st.plotly_chart(fig,use_container_width=True)
        a,b,c,d=st.columns(4)
        a.metric("Direction",r["direction"])
        b.metric("Latest",f"{r['latest']:.2f}")
        c.metric("Period change",f"{r['period_change_pct']:.1f}%")
        d.metric("Severity",r["severity"])
        st.markdown("**Business context**")
        st.write(heuristic_context(r))

    with tabs[4]:
        st.subheader("Downloadable Report")
        executive_summary=ai if use_ai and ai else summary
        pdf=make_pdf(results,executive_summary)
        st.download_button("⬇️ Download PDF report",pdf,"business_anomaly_report.pdf","application/pdf")
        report_json=json.dumps({"generated_at":datetime.now().isoformat(),"summary":executive_summary,
                                "findings":[{k:v for k,v in r.items() if k!="series"} for r in results]},indent=2,default=str)
        st.download_button("⬇️ Download JSON analysis",report_json,"analysis.json","application/json")

        if email_enabled:
            if st.button("📧 Send anomaly email now"):
                if not all([recipient,smtp_user,smtp_pass]):
                    st.error("Enter recipient, SMTP username and password/app-password.")
                else:
                    try:
                        sent=send_alert(results,executive_summary,recipient,smtp_host,smtp_port,smtp_user,smtp_pass)
                        st.success("Alert email sent." if sent else "No Critical/High anomaly to alert.")
                    except Exception as e:
                        st.error(f"Email failed: {e}")

else:
    st.info("Upload an .xlsx workbook to start.")
    st.markdown("""
### Recommended Excel structure

| Date | Revenue | Orders | Conversion Rate | Delivery Time | Cancellation Rate |
|---|---:|---:|---:|---:|---:|
| 01-Jul-26 | 500000 | 1200 | 4.2 | 42 | 3.1 |
| 02-Jul-26 | 510000 | 1230 | 4.4 | 40 | 3.0 |

**Portfolio skills demonstrated:** Excel data ingestion, data cleaning, KPI analysis, statistics, anomaly detection, Python, Pandas, Scikit-learn, SciPy, Plotly, Streamlit, Generative AI, automated reporting and email automation.
""")
