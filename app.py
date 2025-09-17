import streamlit as st
import pandas as pd
from collections import Counter

# -------------------------
# Load skills list from CSV
# -------------------------
@st.cache_data
def load_skills(path="skills_list.csv"):
    try:
        skills_df = pd.read_csv(path)
        return skills_df["skill"].dropna().str.lower().tolist()
    except Exception:
        # fallback in case file is missing
        return [
            "python","sql","r","java","scala","c++","javascript","html","css",
            "pandas","numpy","scikit-learn","tensorflow","pytorch","spark","hadoop",
            "tableau","power bi","powerbi","excel","aws","gcp","azure","docker","kubernetes",
            "matlab","sas","nosql","mongodb","redis","elasticsearch","airflow","lookml",
            "d3","fastapi","flask","django","git","linux"
        ]

BASE_SKILLS = load_skills()

# -------------------------
# Job → Skill Mapping
# -------------------------
JOB_SKILL_MAP = {
    "Data Scientist": ["python", "sql", "r", "pandas", "numpy", "scikit-learn"],
    "ML Engineer": ["python", "tensorflow", "pytorch", "scikit-learn", "aws"],
    "Data Analyst": ["excel", "sql", "tableau", "power bi", "python"],
}

@st.cache_data
def add_skill_columns_by_title(df, skills=BASE_SKILLS):
    df = df.copy()
    df["job_text"] = df.get("job_title", "").astype(str).str.lower()

    # Initialize 0/1 columns
    for skill in skills:
        df[skill] = 0

    # Assign mapped skills
    for idx, row in df.iterrows():
        title = row["job_title"]
        mapped_skills = JOB_SKILL_MAP.get(title, [])
        for skill in mapped_skills:
            if skill in skills:
                df.at[idx, skill] = 1

    return df

# -------------------------
# Load dataset
# -------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/ds_salaries.csv")

# -------------------------
# Country Code Mapping
# -------------------------
COUNTRY_MAP = {
    "DE": "Germany", "IN": "India", "PK": "Pakistan", "US": "United States",
    "CA": "Canada", "GB": "United Kingdom", "FR": "France", "ES": "Spain",
    "AU": "Australia", "BR": "Brazil", "NL": "Netherlands", "SG": "Singapore",
    "JP": "Japan", "CN": "China", "NG": "Nigeria", "AE": "UAE", "PT": "Portugal"
    # add more if needed
}

# -------------------------
# Streamlit Layout
# -------------------------
st.set_page_config(page_title="AI Job Insights", layout="wide")
st.title("🚀 AI Job Insights Dashboard")

# Sidebar Filters
st.sidebar.header("🔍 Filters")
df = load_data()

# Replace country codes with names
if "employee_residence" in df.columns:
    df["employee_residence"] = df["employee_residence"].map(COUNTRY_MAP).fillna(df["employee_residence"])

# Job Title Filter
if "job_title" in df.columns:
    job_titles = df["job_title"].dropna().unique().tolist()
    selected_job = st.sidebar.selectbox("🎯 Select Job Role", ["All Roles"] + job_titles)
    if selected_job != "All Roles":
        df = df[df["job_title"] == selected_job]

# Location Filter
if "employee_residence" in df.columns:
    locations = df["employee_residence"].dropna().unique().tolist()
    selected_location = st.sidebar.selectbox("🌍 Select Location", ["All Locations"] + locations)
    if selected_location != "All Locations":
        df = df[df["employee_residence"] == selected_location]

# Add skills
df = add_skill_columns_by_title(df)

# -------------------------
# Data Preview
# -------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# -------------------------
# Top Detected Skills
# -------------------------
skill_counts = df[BASE_SKILLS].sum().sort_values(ascending=False)
st.subheader("🧩 Top Detected Skills")
st.bar_chart(skill_counts.head(10))

# -------------------------
# Skill Co-occurrence
# -------------------------
pairs = Counter()
for _, row in df[BASE_SKILLS].iterrows():
    active_skills = [s for s in BASE_SKILLS if row[s] == 1]
    for i in range(len(active_skills)):
        for j in range(i + 1, len(active_skills)):
            pair = tuple(sorted([active_skills[i], active_skills[j]]))
            pairs[pair] += 1

pairs_df = pd.DataFrame([{"a": k[0], "b": k[1], "count": v} for k, v in pairs.items()])
if not pairs_df.empty:
    pairs_df = pairs_df.sort_values("count", ascending=False).head(15)
    st.subheader("🔗 Top Skill Co-occurrences")
    st.dataframe(pairs_df)
else:
    st.info("No co-occurrence data available.")

# -------------------------
# Salary Insights
# -------------------------
col1, col2 = st.columns(2)

with col1:
    if "salary_in_usd" in df.columns:
        avg_salaries = {}
        for skill in BASE_SKILLS:
            subset = df[df[skill] == 1]
            if not subset.empty:
                avg_salaries[skill] = subset["salary_in_usd"].mean()

        if avg_salaries:
            salary_df = pd.DataFrame(list(avg_salaries.items()), columns=["Skill", "Average Salary (USD)"])
            salary_df = salary_df.sort_values("Average Salary (USD)", ascending=False).head(10)
            st.subheader("💰 Average Salary by Skill")
            st.bar_chart(salary_df.set_index("Skill"))

with col2:
    if "job_title" in df.columns and "salary_in_usd" in df.columns:
        st.subheader("💼 Average Salary by Job Role")
        role_salary = df.groupby("job_title")["salary_in_usd"].mean().sort_values(ascending=False).head(10)
        st.bar_chart(role_salary)

# Salary by Location
if "employee_residence" in df.columns and "salary_in_usd" in df.columns:
    st.subheader("🌍 Average Salary by Location")
    location_salary = df.groupby("employee_residence")["salary_in_usd"].mean().sort_values(ascending=False).head(15)
    st.bar_chart(location_salary)

# -------------------------
# Skill Demand Trends
# -------------------------
if "work_year" in df.columns:
    st.subheader("📈 Skill Demand Trends Over Time")
    selected_skills = st.multiselect("Select skills to compare", BASE_SKILLS, default=["python", "sql", "excel"])
    if selected_skills:
        trend_data = df.groupby("work_year")[selected_skills].sum()
        st.line_chart(trend_data)

# -------------------------
# Skill Gap Analysis
# -------------------------
import plotly.express as px

try:
    student_df = pd.read_csv("skills_list.csv")
    student_skills = student_df["skill"].str.lower().tolist()

    job_demand = df[BASE_SKILLS].sum().sort_values(ascending=False)
    student_counts = {s: student_skills.count(s) for s in BASE_SKILLS}

    gap_df = pd.DataFrame({
        "Skill": BASE_SKILLS,
        "Job Demand": [job_demand.get(s, 0) for s in BASE_SKILLS],
        "Students Knowing": [student_counts.get(s, 0) for s in BASE_SKILLS]
    })
    gap_df["Gap"] = gap_df["Job Demand"] - gap_df["Students Knowing"]

    st.subheader("⚖️ Skill Gap Analysis")
    st.dataframe(gap_df.sort_values("Gap", ascending=False).head(10))

    # Grouped bar chart (side by side instead of stacked)
    chart_df = gap_df.melt(id_vars="Skill", value_vars=["Job Demand", "Students Knowing"],
                           var_name="Category", value_name="Count")
    fig = px.bar(chart_df, x="Skill", y="Count", color="Category", barmode="group",
                 title="Job Demand vs Students Knowing")
    st.plotly_chart(fig, use_container_width=True)

except Exception:
    st.info("Upload a valid skills_list.csv with a 'skill' column to enable skill gap analysis.")


# -------------------------
# Narrative Insights
# -------------------------
st.subheader("📝 Key Insights")
if not skill_counts.empty:
    top_skill = skill_counts.idxmax()
    st.write(f"🔹 **{top_skill.capitalize()}** is the most in-demand skill right now.")

if "salary_in_usd" in df.columns and 'avg_salaries' in locals():
    top_salary_skill = max(avg_salaries, key=avg_salaries.get)
    st.write(f"💰 Jobs requiring **{top_salary_skill.capitalize()}** pay the highest average salaries.")

if "job_title" in df.columns and "salary_in_usd" in df.columns:
    highest_paid_role = df.groupby("job_title")["salary_in_usd"].mean().idxmax()
    st.write(f"💼 The role with the highest average salary is **{highest_paid_role}**.")

# -------------------------
# Export Data
# -------------------------
st.subheader("⬇️ Export Data")
st.download_button(
    label="Download filtered dataset as CSV",
    data=df.to_csv(index=False),
    file_name="filtered_job_insights.csv",
    mime="text/csv"
)
