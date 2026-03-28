import streamlit as st
import pickle

# ----------------------------
# Load Model and Encoders
# ----------------------------

model = pickle.load(open("career_model.pkl", "rb"))

(
    le_interest,
    le_skill,
    le_prog,
    le_qual,
    le_stream,
    le_work,
    le_demand,
    le_career
) = pickle.load(open("encoders.pkl", "rb"))

# ----------------------------
# Programming Languages List
# ----------------------------

programming_languages = [
    "Python", "Java", "C", "C++",
    "JavaScript", "HTML/CSS", "SQL", "R"
]

# ----------------------------
# Multilingual Dictionary
# ----------------------------

translations = {

    "English": {
        "title": "AI-Based Career Recommendation Chatbot",
        "select_interest": "Select Your Interests",
        "select_skill": "Select Your Skills",
        "programming": "Do you know Programming?",
        "select_language": "Select Programming Languages",
        "qualification": "Select Qualification",
        "stream": "Select Stream of Study",
        "work_type": "Preferred Work Type",
        "demand": "Job Demand Preference",
        "button": "Get Career Recommendation",
        "result": "Recommended Career",
        "confidence": "Confidence Score",
        "warning": "Please select at least one Interest and one Skill."
    },

    "Tamil": {
        "title": "AI தொழில் பரிந்துரை சாட்பாட்",
        "select_interest": "உங்கள் ஆர்வங்களை தேர்வு செய்யவும்",
        "select_skill": "உங்கள் திறன்களை தேர்வு செய்யவும்",
        "programming": "உங்களுக்கு Programming தெரியுமா?",
        "select_language": "Programming மொழிகளை தேர்வு செய்யவும்",
        "qualification": "தகுதி தேர்வு செய்யவும்",
        "stream": "படிப்பு பிரிவு தேர்வு செய்யவும்",
        "work_type": "வேலை வகை விருப்பம்",
        "demand": "வேலை தேவை நிலை",
        "button": "தொழில் பரிந்துரை பெற",
        "result": "பரிந்துரைக்கப்பட்ட தொழில்",
        "confidence": "நம்பிக்கை மதிப்பெண்",
        "warning": "குறைந்தது ஒரு ஆர்வமும் ஒரு திறனும் தேர்வு செய்யவும்."
    },

    "Malayalam": {
        "title": "AI തൊഴിൽ ശുപാർശ ചാറ്റ്ബോട്ട്",
        "select_interest": "താൽപര്യങ്ങൾ തിരഞ്ഞെടുക്കുക",
        "select_skill": "നിങ്ങളുടെ കഴിവുകൾ തിരഞ്ഞെടുക്കുക",
        "programming": "Programming അറിയാമോ?",
        "select_language": "Programming ഭാഷകൾ തിരഞ്ഞെടുക്കുക",
        "qualification": "യോഗ്യത തിരഞ്ഞെടുക്കുക",
        "stream": "പഠന ശാഖ തിരഞ്ഞെടുക്കുക",
        "work_type": "ഇഷ്ടപ്പെട്ട ജോലി തരം",
        "demand": "ജോലി ആവശ്യകത",
        "button": "തൊഴിൽ ശുപാർശ നേടുക",
        "result": "ശുപാർശ ചെയ്ത ജോലി",
        "confidence": "വിശ്വാസ നിരക്ക്",
        "warning": "കുറഞ്ഞത് ഒരു താൽപര്യവും ഒരു കഴിവും തിരഞ്ഞെടുക്കുക."
    },

    "Hindi": {
        "title": "AI करियर सिफारिश चैटबॉट",
        "select_interest": "अपनी रुचियाँ चुनें",
        "select_skill": "अपनी कौशल चुनें",
        "programming": "क्या आपको Programming आती है?",
        "select_language": "Programming भाषाएँ चुनें",
        "qualification": "योग्यता चुनें",
        "stream": "अध्ययन धारा चुनें",
        "work_type": "पसंदीदा कार्य प्रकार",
        "demand": "नौकरी मांग स्तर",
        "button": "करियर सिफारिश प्राप्त करें",
        "result": "सुझाया गया करियर",
        "confidence": "विश्वास स्तर",
        "warning": "कम से कम एक रुचि और एक कौशल चुनें।"
    }
}

# ----------------------------
# Language Selection
# ----------------------------

language = st.selectbox(
    "Select Language / மொழி / ഭാഷ / भाषा",
    list(translations.keys())
)

text = translations[language]

st.title(text["title"])

# ----------------------------
# Inputs
# ----------------------------

interest = st.multiselect(text["select_interest"], le_interest.classes_)
skill = st.multiselect(text["select_skill"], le_skill.classes_)

# Programming Section
programming_choice = st.selectbox(text["programming"], ["Yes", "No"])

selected_languages = []

if programming_choice == "Yes":
    selected_languages = st.multiselect(
        text["select_language"],
        programming_languages
    )

qualification = st.selectbox(text["qualification"], le_qual.classes_)
stream = st.selectbox(text["stream"], le_stream.classes_)
work_type = st.selectbox(text["work_type"], le_work.classes_)
demand = st.selectbox(text["demand"], le_demand.classes_)

# ----------------------------
# Prediction
# ----------------------------

if st.button(text["button"]):

    if len(interest) == 0 or len(skill) == 0:
        st.warning(text["warning"])
    else:

        selected_interest = interest[0]
        selected_skill = skill[0]

        # Convert languages to Yes/No
        if programming_choice == "Yes" and len(selected_languages) > 0:
            prog_value = "Yes"
        else:
            prog_value = "No"

        input_data = [[
            le_interest.transform([selected_interest])[0],
            le_skill.transform([selected_skill])[0],
            le_prog.transform([prog_value])[0],
            le_qual.transform([qualification])[0],
            le_stream.transform([stream])[0],
            le_work.transform([work_type])[0],
            le_demand.transform([demand])[0]
        ]]

        prediction = model.predict(input_data)
        career = le_career.inverse_transform(prediction)

        st.success(f"{text['result']}: {career[0]}")

        probabilities = model.predict_proba(input_data)
        confidence = round(max(probabilities[0]) * 100, 2)

        st.info(f"{text['confidence']}: {confidence}%")