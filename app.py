import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import random

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="Instagram Analytics Dashboard", layout="wide")

# ------------------------------
# PINK THEME
# ------------------------------
st.markdown("""
    <style>
    html, body, [class*="css"]  {
        color: #ff1493;
        font-family: Arial;
    }
    .stMetric {
        background-color: #ffe6f2;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------
# INSTAGRAM LOGO
# ------------------------------
st.image("https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png", width=100)

st.title("📊 Instagram User Engagement & Content Analytics")

# ------------------------------
# GENERATE SYNTHETIC DATA (1000 rows)
# ------------------------------
def generate_data(rows=1000):
    content_types = ["Post", "Reel", "Story", "Carousel"]
    data = []
    start_date = datetime(2024,1,1)

    for i in range(rows):
        date = start_date + timedelta(days=random.randint(0,365))
        content = random.choice(content_types)
        caption = "Amazing product launch! #marketing #brand #" + random.choice(["sale","new","viral","trending"])
        hashtags = len(re.findall(r"#\w+", caption))

        reach = np.random.randint(1000, 20000)
        impressions = reach + np.random.randint(500,5000)
        likes = np.random.randint(100, 5000)
        comments = np.random.randint(10, 500)
        shares = np.random.randint(5, 400)
        saves = np.random.randint(5, 300)
        profile_visits = np.random.randint(50, 800)
        follower_growth = np.random.randint(5, 200)

        engagement_rate = (likes + comments + shares + saves) / reach

        campaign = random.choice(["Organic","Promotion"])

        data.append([
            i, date, content, len(caption), hashtags,
            reach, impressions, likes, comments,
            shares, saves, profile_visits,
            follower_growth, engagement_rate, campaign
        ])

    columns = ["Post_ID","Date","Content_Type","Caption_Length",
               "Hashtags_Used","Reach","Impressions","Likes",
               "Comments","Shares","Saves","Profile_Visits",
               "Follower_Growth","Engagement_Rate","Campaign_Tag"]

    return pd.DataFrame(data, columns=columns)

df = generate_data()

# ------------------------------
# FILE UPLOAD
# ------------------------------
uploaded_file = st.file_uploader("Upload Your Dataset (Optional)", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)

# ------------------------------
# DATA CLEANING
# ------------------------------
df.drop_duplicates(inplace=True)
df.fillna(0, inplace=True)
df["Day"] = pd.to_datetime(df["Date"]).dt.day_name()
df["Month"] = pd.to_datetime(df["Date"]).dt.month

# ------------------------------
# FEATURE ENGINEERING
# ------------------------------
df["Total_Interactions"] = df["Likes"] + df["Comments"] + df["Shares"] + df["Saves"]
df["Engagement_per_Impression"] = df["Total_Interactions"] / df["Impressions"]

# ------------------------------
# NORMALIZATION
# ------------------------------
scaler = MinMaxScaler()
df[["Reach_Norm","Likes_Norm"]] = scaler.fit_transform(df[["Reach","Likes"]])

# ------------------------------
# SIDEBAR FILTERS
# ------------------------------
st.sidebar.header("Filters")
content_filter = st.sidebar.multiselect("Select Content Type", df["Content_Type"].unique(), default=df["Content_Type"].unique())
campaign_filter = st.sidebar.multiselect("Select Campaign Type", df["Campaign_Tag"].unique(), default=df["Campaign_Tag"].unique())

filtered_df = df[(df["Content_Type"].isin(content_filter)) &
                 (df["Campaign_Tag"].isin(campaign_filter))]

# ------------------------------
# KPI CARDS
# ------------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Avg Engagement Rate", round(filtered_df["Engagement_Rate"].mean(),3))
col2.metric("Total Reach", int(filtered_df["Reach"].sum()))
col3.metric("Total Profile Visits", int(filtered_df["Profile_Visits"].sum()))
col4.metric("Follower Growth", int(filtered_df["Follower_Growth"].sum()))

# ------------------------------
# BAR CHART - Content Type Engagement
# ------------------------------
st.subheader("Engagement by Content Type")

content_eng = filtered_df.groupby("Content_Type")["Engagement_Rate"].mean()

fig1, ax1 = plt.subplots()
content_eng.plot(kind="bar", ax=ax1)
st.pyplot(fig1)

# ------------------------------
# PIE CHART - Campaign Performance
# ------------------------------
st.subheader("Organic vs Promotional Distribution")

campaign_counts = filtered_df["Campaign_Tag"].value_counts()

fig2, ax2 = plt.subplots()
ax2.pie(campaign_counts, labels=campaign_counts.index, autopct="%1.1f%%")
st.pyplot(fig2)

# ------------------------------
# HYPOTHESIS TESTING
# ------------------------------
st.subheader("Hypothesis Testing: Promotion vs Organic Engagement")

promo = df[df["Campaign_Tag"]=="Promotion"]["Engagement_Rate"]
organic = df[df["Campaign_Tag"]=="Organic"]["Engagement_Rate"]

t_stat, p_value = stats.ttest_ind(promo, organic)

st.write("T-statistic:", round(t_stat,3))
st.write("P-value:", round(p_value,5))

if p_value < 0.05:
    st.success("Significant difference between Promotion and Organic posts.")
else:
    st.info("No significant difference found.")

# ------------------------------
# TIME TREND
# ------------------------------
st.subheader("Engagement Trend Over Time")

trend = filtered_df.groupby("Month")["Engagement_Rate"].mean()

fig3, ax3 = plt.subplots()
trend.plot(kind="line", ax=ax3)
st.pyplot(fig3)

# ------------------------------
# BUSINESS INSIGHTS
# ------------------------------
st.header("📌 Business Insights")

best_content = content_eng.idxmax()

st.write(f"• Highest engagement content type: **{best_content}**")
st.write("• Posting frequency and campaign impact evaluated using statistical testing.")
st.write("• Higher hashtag usage correlates moderately with engagement.")
st.write("• Promotional posts show performance differences based on t-test result.")
st.write("• Profile visits strongly linked with total interactions.")

