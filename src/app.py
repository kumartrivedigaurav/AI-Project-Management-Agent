
import streamlit as st
import pandas as pd
from pathlib import Path
import requests

def get_ai_recommendation(task_name, owner, progress, due_date):

    prompt = f"""
    You are an experienced project manager.

    Task: {task_name}
    Owner: {owner}
    Progress: {progress}%
    Due Date: {due_date}

    This task is overdue.

    Suggest exactly 3 practical corrective actions.
    Keep each action short and professional.
    """

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3:latest",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 180
                }
            },
            timeout=300
        )

        response.raise_for_status()

        return response.json()["response"]

    except requests.exceptions.RequestException as error:
        return f"AI connection error: {error}"

# Page configuration
st.set_page_config(
    page_title="AI Project Management Agent",
    page_icon="📊",
    layout="wide"
)

# Load project data
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data" / "project_tasks.csv"

df = pd.read_csv(file_path)
df["due_date"] = pd.to_datetime(df["due_date"])

today = pd.Timestamp.today().normalize()

# Calculate project metrics
total_tasks = len(df)
completed_tasks = len(df[df["status"] == "Completed"])
pending_tasks = total_tasks - completed_tasks
overall_progress = df["progress"].mean()

overdue = df[
    (df["due_date"] < today) &
    (df["status"] != "Completed")
]

risk_tasks = df[
    (df["priority"] == "High") &
    (df["status"] != "Completed")
]

# Dashboard title
st.title("📊 AI Project Management Agent")
st.caption("Intelligent project monitoring and risk analysis")

st.divider()

# KPI cards
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Tasks", total_tasks)
col2.metric("Completed Tasks", completed_tasks)
col3.metric("Overdue Tasks", len(overdue))
col4.metric("Overall Progress", f"{overall_progress:.2f}%")

st.divider()

# Project progress
st.subheader("Project Progress")

st.progress(float(overall_progress / 100))

st.write(f"Overall project completion: {overall_progress:.2f}%")

# Task status
st.subheader("Task Status Overview")

status_counts = df["status"].value_counts()

st.bar_chart(status_counts)

st.divider()

# Overdue tasks
st.subheader("🚨 Overdue Tasks")

if not overdue.empty:
    display_overdue = overdue.copy()
    display_overdue["due_date"] = display_overdue["due_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_overdue, use_container_width=True)
else:
    st.success("No overdue tasks!")

# High-risk tasks
st.subheader("⚠️ High-Risk Tasks")

if not risk_tasks.empty:
    st.dataframe(risk_tasks, use_container_width=True)
else:
    st.success("No high-risk tasks!")

st.divider()

# All project tasks
st.subheader("📋 Complete Project Task List")

display_df = df.copy()
display_df["due_date"] = display_df["due_date"].dt.strftime("%Y-%m-%d")

st.dataframe(display_df, use_container_width=True)

# =====================================
# AI PROJECT MANAGER RECOMMENDATIONS
# =====================================

st.divider()

st.header("🤖 AI Project Manager Recommendations")

if not overdue.empty:

    for index, task in overdue.iterrows():

        with st.expander(f"📌 {task['task_name']} - Owner: {task['owner']}"):

            st.write(f"**Progress:** {task['progress']}%")
            st.write(f"**Due Date:** {task['due_date'].date()}")

            if st.button(
                f"Generate AI Recommendations",
                key=f"ai_{task['task_id']}"
            ):

                with st.spinner("Phi-3 is analyzing the task..."):

                    recommendation = get_ai_recommendation(
                        task["task_name"],
                        task["owner"],
                        task["progress"],
                        task["due_date"].date()
                    )

                st.markdown("### Recommended Corrective Actions")
                st.write(recommendation)

else:
    st.success("No overdue tasks. Your project is on track!")
