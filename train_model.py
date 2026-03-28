import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# ----------------------------
# Expanded Career Dataset
# ----------------------------

data = {
    "Interest": [
        "Programming", "Programming", "Design", "Finance", "AI",
        "Security", "Biology", "Teaching", "Business", "Healthcare",
        "Programming", "AI", "Design", "Finance", "Business"
    ],

    "Skill": [
        "Logical", "Problem Solving", "Creativity", "Analytical", "Math",
        "Networking", "Observation", "Communication", "Leadership", "Caring",
        "Coding", "Statistics", "UI Designing", "Accounting", "Marketing"
    ],

    "Programming_Knowledge": [
        "Yes", "Yes", "No", "No", "Yes",
        "Yes", "No", "No", "No", "No",
        "Yes", "Yes", "No", "No", "No"
    ],

    "Qualification": [
        "B.Tech", "B.Tech", "Any", "B.Com", "B.Tech",
        "B.Tech", "Plus Two", "Plus Two", "Plus Two", "Plus Two",
        "10th", "Plus Two", "Any", "B.Com", "Plus Two"
    ],

    "Stream": [
        "Computer Science", "Computer Science", "Arts", "Commerce", "Computer Science",
        "Computer Science", "Biology", "Arts", "Commerce", "Biology",
        "Computer Science", "Science", "Arts", "Commerce", "Commerce"
    ],

    "Work_Type": [
        "Corporate", "Corporate", "Freelance", "Corporate", "Research",
        "Corporate", "Hospital", "Government", "Startup", "Hospital",
        "Startup", "Research", "Freelance", "Corporate", "Startup"
    ],

    "Demand_Level": [
        "High", "High", "Medium", "High", "High",
        "High", "High", "Medium", "High", "High",
        "Medium", "High", "Medium", "High", "High"
    ],

    "Career": [
        "Software Developer",
        "Data Scientist",
        "UI/UX Designer",
        "Chartered Accountant",
        "AI Engineer",
        "Cyber Security Analyst",
        "Doctor",
        "Teacher",
        "Entrepreneur",
        "Nurse",
        "Junior Developer",
        "AI Researcher",
        "Graphic Designer",
        "Financial Analyst",
        "Business Manager"
    ]
}

# ----------------------------
# Create DataFrame
# ----------------------------

df = pd.DataFrame(data)

# ----------------------------
# Encoding
# ----------------------------

le_interest = LabelEncoder()
le_skill = LabelEncoder()
le_prog = LabelEncoder()
le_qual = LabelEncoder()
le_stream = LabelEncoder()
le_work = LabelEncoder()
le_demand = LabelEncoder()
le_career = LabelEncoder()

df["Interest"] = le_interest.fit_transform(df["Interest"])
df["Skill"] = le_skill.fit_transform(df["Skill"])
df["Programming_Knowledge"] = le_prog.fit_transform(df["Programming_Knowledge"])
df["Qualification"] = le_qual.fit_transform(df["Qualification"])
df["Stream"] = le_stream.fit_transform(df["Stream"])
df["Work_Type"] = le_work.fit_transform(df["Work_Type"])
df["Demand_Level"] = le_demand.fit_transform(df["Demand_Level"])
df["Career"] = le_career.fit_transform(df["Career"])

# ----------------------------
# Define Features and Target
# ----------------------------

X = df.drop("Career", axis=1)
y = df["Career"]

# ----------------------------
# Train Model
# ----------------------------

model = RandomForestClassifier()
model.fit(X, y)

# ----------------------------
# Save Model & Encoders
# ----------------------------

pickle.dump(model, open("career_model.pkl", "wb"))

pickle.dump(
    (
        le_interest,
        le_skill,
        le_prog,
        le_qual,
        le_stream,
        le_work,
        le_demand,
        le_career
    ),
    open("encoders.pkl", "wb")
)

print("✅ Model trained successfully with extended features!")