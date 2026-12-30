
import pandas as pd
from pathlib import Path
import requests

# =====================================
# 1. LOAD PROJECT DATA
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data" / "project_tasks.csv"

df = pd.read_csv(file_path)

df["due_date"] = pd.to_datetime(df["due_date"])
today = pd.Timestamp.today().normalize()


# =====================================
# 2. PROJECT SUMMARY
# =====================================

print("\n===== PROJECT SUMMARY =====")

print("Total Tasks:", len(df))

completed = df[df["status"] == "Completed"]
pending = df[df["status"] != "Completed"]

print("Completed Tasks:", len(completed))
print("Pending Tasks:", len(pending))

overall_progress = df["progress"].mean()

print("Overall Progress:", round(overall_progress, 2), "%")


# =====================================
# 3. OVERDUE TASK DETECTION
# =====================================

overdue = df[
    (df["due_date"] < today) &
    (df["status"] != "Completed")
]

print("\n===== OVERDUE TASKS =====")

if not overdue.empty:
    print(
        overdue[
            ["task_name", "owner", "due_date", "status"]
        ].to_string(index=False)
    )
else:
    print("No overdue tasks detected.")


# =====================================
# 4. HIGH-RISK TASK DETECTION
# =====================================

risk_tasks = df[
    (df["priority"] == "High") &
    (df["status"] != "Completed")
]

print("\n===== HIGH-RISK TASKS =====")

if not risk_tasks.empty:
    print(
        risk_tasks[
            ["task_name", "owner", "priority", "progress"]
        ].to_string(index=False)
    )
else:
    print("No high-risk tasks detected.")


# =====================================
# 5. AI RECOMMENDATION FUNCTION
# =====================================


def get_ai_recommendation(task_name, owner, progress, due_date):

    prompt = f"""
    You are an experienced project manager.

    Task: {task_name}
    Owner: {owner}
    Progress: {progress}%
    Due Date: {due_date}

    The task is overdue.

    Give exactly 3 practical corrective actions.
    Each action must be 2 short sentences maximum.
    Focus on realistic solutions within the existing budget.
    Do not add extra scenarios or lengthy explanations.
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
                    "num_predict": 180,
                    "num_ctx": 2048
                }
            },
            timeout=300
        )

        response.raise_for_status()

        return response.json()["response"]

    except requests.exceptions.RequestException as error:
        return f"Unable to connect to Ollama: {error}"



# =====================================
# 6. AI ANALYSIS OF OVERDUE TASKS
# =====================================

print("\n===== AI PROJECT MANAGER RECOMMENDATIONS =====")

if not overdue.empty:

    for index, task in overdue.iterrows():

        print("\n------------------------------------")
        print("Task:", task["task_name"])
        print("Owner:", task["owner"])
        print("Progress:", task["progress"], "%")
        print("Due Date:", task["due_date"].date())

        print("\nAI Recommendations:")

        recommendation = get_ai_recommendation(
            task["task_name"],
            task["owner"],
            task["progress"],
            task["due_date"].date()
        )

        print(recommendation)

        print("------------------------------------")

else:
    print("No overdue tasks require AI recommendations.")

print("\n===== PROJECT ANALYSIS COMPLETED =====")
