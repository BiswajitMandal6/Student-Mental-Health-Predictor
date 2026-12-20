# 🧠 Mental Health Signal — Student Wellness Analytics

> A full-stack ML project that predicts a student's mental health score (0–10) based on their daily habits, screen time, and stress levels. Built as a complete **ML → API → Web** pipeline and deployed on Render.

---

## 📌 Project Overview

**Mental Health Signal** is an end-to-end machine learning web application that:

- Trains a regression model on a real-world dataset linking social media usage patterns to student mental health scores
- Wraps the model in a **FastAPI** backend with **Pydantic** validation
- Serves a polished, responsive **HTML/CSS/JS** frontend
- Deploys everything as a single service on **Render**

> ⚠️ **Disclaimer:** This tool is for informational purposes only — it is **not** a clinical assessment. If you are struggling, please talk to someone you trust.

---

## 🗂️ Project Structure

```
Mental-Health-Score/
│
├── ML_Project.ipynb               # Jupyter notebook — full ML pipeline (EDA → model → export)
├── ML Project.html                # Interactive 5-phase build blueprint / project checklist
│
├── main.py                        # FastAPI application (backend API)
├── Mental_Health_Model.pkl        # Trained scikit-learn Pipeline (saved with joblib)
│
├── index.html                     # Frontend UI — student input form + animated score gauge
├── style.css                      # Vanilla CSS — design system, layout, components
├── script.js                      # Frontend logic — form validation, fetch, gauge animation
│
├── Student Social Media And       # Raw dataset (CSV)
│   Mental Health Impact.csv
│
└── requirements.txt               # Python dependencies
```

---

## 🔬 Machine Learning Pipeline (`ML_Project.ipynb`)

The notebook covers the complete ML workflow:

| Step | Description |
|------|-------------|
| **1. Data Loading** | Load CSV, inspect shape, column names |
| **2. EDA** | Target distribution, correlation heatmap, stress vs score, usage vs score, sleep vs score, platform usage counts |
| **3. Cleaning** | Drop duplicate rows, fix invalid negative values |
| **4. Skewness** | Check numeric columns; apply log-transform where needed |
| **5. Feature Engineering** | Group high-cardinality `Country` column into top-9 countries + `"Other"` |
| **6. Encoding Strategy** | Ordinal encoding for ordered categories, one-hot for unordered |
| **7. Train/Test Split** | Split *before* preprocessing to prevent data leakage |
| **8. Preprocessing** | `ColumnTransformer` — impute, scale, encode |
| **9. Pipeline** | Wrap preprocessing + model in a single `sklearn.Pipeline` |
| **10. Modelling** | Train baseline → stronger model (e.g. RandomForest / GradientBoosting) |
| **11. Tuning** | `RandomizedSearchCV` for hyperparameter optimization |
| **12. Evaluation** | Compare models with regression metrics |
| **13. Feature Importance** | Sanity-check that the model learned meaningful patterns |
| **14. Export** | `joblib.dump()` saves the entire pipeline as `Mental_Health_Model.pkl` |

> **Key design decision:** The full `sklearn.Pipeline` (preprocessor + estimator) is saved — not just the raw model weights. This means the FastAPI backend can call `.predict()` directly on raw input without re-implementing any preprocessing.

---

## ⚙️ Backend API (`main.py`)

Built with **FastAPI** and served via **Uvicorn**.

### Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Health check / welcome message |
| `POST` | `/predict` | Accepts student data, returns mental health score |

### Input Schema (`StudentData`)

| Field | Type | Constraints |
|-------|------|-------------|
| `age` | `int` | 10–100 |
| `gender` | `Literal` | `Male` or `Female` |
| `country` | `str` | Free text; unknown countries mapped to `"Other"` |
| `academic_level` | `Literal` | `High School`, `Undergraduate`, `Graduate` |
| `most_used_platform` | `Literal` | Facebook, Instagram, YouTube, TikTok, LinkedIn, Snapchat, Twitter, WhatsApp, WeChat, LINE, KakaoTalk, VKontakte |
| `purpose_of_use` | `Literal` | `Networking`, `Education`, `Entertainment`, `News` |
| `avg_daily_usage_hours` | `float` | 0–24 |
| `daily_unlocks` | `int` | >= 0 |
| `study_hours` | `float` | 0–24 |
| `physical_activity_hours` | `float` | 0–24 |
| `sleep_hours_per_night` | `float` | 0–24 |
| `stress_level` | `Literal` | `Low`, `Medium`, `High`, `Very High` |

### Output Schema (`PredictionResponse`)

```json
{
  "predicted_mental_health_score": 7.43
}
```

The model raw float output is rounded to 2 decimal places.

### Country Grouping Logic

Countries not in the top-9 list (`India`, `USA`, `Canada`, `Australia`, `UK`, `Germany`, `Mexico`, `Turkey`, `France`) are automatically mapped to `"Other"` before being passed to the model — matching the feature engineering done during training.

### CORS

The API uses `CORSMiddleware` with `allow_origins=["*"]` to enable cross-origin requests from the frontend when running locally.

---

## 🖥️ Frontend (`index.html` + `style.css` + `script.js`)

### Design System

| Token | Value |
|-------|-------|
| Primary (Pine) | `#21594A` |
| Background | `#EEF2EE` |
| Accent (Amber) | `#E3B341` |
| Danger (Coral) | `#D9534F` |
| Display Font | Fraunces (serif) |
| Body Font | Inter (sans-serif) |
| Mono Font | JetBrains Mono |

### UI Sections

The form is organized into three fieldsets:

1. **Profile** — Age, Gender, Country
2. **Academic & Digital Habits** — Academic level, Platform, Purpose, Daily screen time, Daily unlocks
3. **Lifestyle & Stress** — Study hours, Physical activity, Sleep, Stress level (segmented button control)

### Result Panel

Displays a real-time animated **SVG arc gauge** (0–10 scale) with:

| Score Band | Label | Meaning |
|---|---|---|
| 0 – 3.9 | Signal: strained | Elevated strain — sleep/screen time adjustments recommended |
| 4 – 6.9 | Signal: balanced | Fairly steady rhythm with room to recover |
| 7 – 10 | Signal: strong | Well-supported, resilient baseline |

### Frontend States

- **Idle** — Placeholder gauge with instructions
- **Loading** — Animated pulse ring while awaiting API response
- **Result** — Animated arc gauge + score number + band label + context text
- **Error** — Error icon + description + retry button

### Client-Side Validation

The JavaScript mirrors the Pydantic schema exactly:
- All numeric fields are range-checked before any network call
- Server-side `422` Pydantic errors are parsed and mapped back to individual form fields
- Errors clear live as the user edits each field

---

## 📦 Dependencies (`requirements.txt`)

```
fastapi
uvicorn
pydantic
joblib
pandas
scikit-learn
```

---

## 🚀 Running Locally

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Mental-Health-Score
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the API server

```bash
uvicorn main:app --port 2200 --reload
```

### 4. Open the frontend

Open `index.html` directly in your browser, or navigate to:

```
http://localhost:2200
```

> The `API_BASE` in `script.js` is currently pointed to the live Render deployment (`https://mansik-santulan-score.onrender.com`). To use your local server, update this constant to `http://localhost:2200`.

---

## ☁️ Deployment (Render)

The app is deployed as a single **Web Service** on [Render](https://render.com).

| Setting | Value |
|---------|-------|
| **Build command** | `pip install -r requirements.txt` |
| **Start command** | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| **Live URL** | `https://mansik-santulan-score.onrender.com` |

> **Free tier note:** The service spins down after inactivity. The first request after idle may take **30–50 seconds** to wake — this is expected behaviour, not a bug.

---

## 🗺️ Build Blueprint (`ML Project.html`)

The project also includes an interactive 5-phase **construction guide** rendered as a self-contained HTML document with:

- An animated SVG pipeline diagram (Data → Model → FastAPI → UI → Ship)
- Scroll-spy sidebar navigation
- Per-phase interactive checklists with overall progress tracking
- Key callouts and gotchas for each phase

Open `ML Project.html` in any browser to use it.

---

## 🏗️ Architecture

```
Browser  (index.html + style.css + script.js)
   │
   │  POST /predict  { StudentData JSON }
   ▼
FastAPI  (main.py)
   │  Pydantic validates input
   │  Country grouping applied
   │  pd.DataFrame constructed
   │
   │  Pipeline.predict(input_row)
   ▼
Mental_Health_Model.pkl
   sklearn Pipeline:
     ColumnTransformer (impute + scale + encode)
     Estimator (tuned with RandomizedSearchCV)
   │
   │  Returns float score
   ▼
FastAPI → { predicted_mental_health_score: 7.43 }
   │
   ▼
Browser renders animated SVG gauge + band label
```

---

## 📄 License

This project was built for educational and demonstration purposes.
