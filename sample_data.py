import numpy as np, pandas as pd
np.random.seed(42)
dates=pd.date_range("2026-06-01",periods=60,freq="D")
n=len(dates)
df=pd.DataFrame({
 "Date":dates,
 "Revenue":500000+np.arange(n)*2500+np.random.normal(0,9000,n),
 "Orders":1200+np.arange(n)*7+np.random.normal(0,35,n),
 "Conversion Rate":4.2+np.random.normal(0,.18,n),
 "Delivery Time":42-np.arange(n)*.08+np.random.normal(0,1.3,n),
 "Cancellation Rate":3+np.random.normal(0,.25,n)
})
# Introduce a business-event anomaly cluster in the last 5 days.
df.loc[n-5:,"Revenue"] *= .72
df.loc[n-5:,"Orders"] *= .70
df.loc[n-5:,"Delivery Time"] += 14
df.loc[n-5:,"Cancellation Rate"] += 3
df.to_excel("sample_business_data.xlsx",index=False)
print("Created sample_business_data.xlsx")
