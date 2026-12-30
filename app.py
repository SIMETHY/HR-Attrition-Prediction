"""HR Attrition dashboard. Run: streamlit run app.py (keep the CSV in the same folder)."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LOG_COLS = ["MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
            "YearsInCurrentRole", "YearsSinceLastPromotion"]
COLORS = {"No": "#8A9BB0", "Yes": "#C2412D"}

st.set_page_config(page_title="HR Attrition", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "HR-Employee-Attrition.csv")


def encode(features):
    X = features.copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS])
    return pd.get_dummies(X)


@st.cache_resource
def train(df):
    raw = df.drop(columns="Attrition")
    # Drop one level per category, as in the notebook
    cats = raw.select_dtypes(exclude="number").columns
    drop = [f"{c}_{sorted(raw[c].unique())[0]}" for c in cats]
    X = encode(raw).drop(columns=drop)
    y = (df["Attrition"] == "Yes").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_split=5,
                                                min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestClassifier(max_depth=10, min_samples_split=5,
                                                random_state=42),
        "KNN": KNeighborsClassifier(),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models, rows = {}, []
    for name, est in estimators.items():
        # Scaling and SMOTE sit inside the pipeline, so test folds never leak in
        pipe = make_pipeline(StandardScaler(), SMOTE(random_state=42), est)
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1").mean()
        pipe.fit(X_tr, y_tr)
        pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        models[name] = pipe
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred, zero_division=0),
                     "Recall": recall_score(y_te, pred),
                     "F1": f1_score(y_te, pred),
                     "ROC-AUC": roc_auc_score(y_te, prob),
                     "CV F1": cv_f1})
    scores = pd.DataFrame(rows).set_index("Model")
    return models, scores, X.columns, X_te, y_te


df = load_data()
models, scores, columns, X_te, y_te = train(df)
# Choose on cross-validation, so the test set stays an honest final check
best = scores["CV F1"].idxmax()

st.title("Employee attrition")

with st.sidebar:
    st.header("Filters")
    view = df
    for col, label in [("Department", "Department"), ("JobRole", "Job role"),
                       ("Gender", "Gender"), ("OverTime", "Overtime")]:
        picked = st.multiselect(label, sorted(df[col].unique()))
        if picked:
            view = view[view[col].isin(picked)]
    st.caption("Filters apply to the Overview and Drivers tabs.")

overview, drivers, performance, predict = st.tabs(
    ["Overview", "Drivers", "Model performance", "Predict"])

with overview:
    if view.empty:
        st.info("No employees match these filters. Remove one to see data.")
    else:
        left = (view["Attrition"] == "Yes").sum()
        a, b, c, d = st.columns(4)
        a.metric("Employees", f"{len(view):,}")
        b.metric("Left", f"{left:,}")
        c.metric("Attrition rate", f"{left / len(view):.1%}")
        d.metric("Median monthly income", f"{view['MonthlyIncome'].median():,.0f}")
        col = st.selectbox("Distribution of", ["Age", "MonthlyIncome", "TotalWorkingYears",
                                               "YearsAtCompany", "DistanceFromHome"])
        st.plotly_chart(px.histogram(view, x=col, color="Attrition",
                                     color_discrete_map=COLORS), width="stretch")

with drivers:
    if view.empty:
        st.info("No employees match these filters. Remove one to see data.")
    else:
        col = st.selectbox("Attrition rate by", ["OverTime", "JobRole", "JobSatisfaction",
                                                 "WorkLifeBalance", "MaritalStatus",
                                                 "Department", "BusinessTravel"])
        rate = (view.assign(left=view["Attrition"].eq("Yes"))
                .groupby(col)["left"].agg(["mean", "size"]).reset_index())
        fig = px.bar(rate, x=col, y="mean", hover_data=["size"],
                     labels={"mean": "Attrition rate", "size": "Employees"},
                     color_discrete_sequence=[COLORS["Yes"]])
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        num = st.selectbox("Compare", ["MonthlyIncome", "Age", "YearsAtCompany",
                                       "TotalWorkingYears", "DistanceFromHome"])
        st.plotly_chart(px.box(view, x="Attrition", y=num, color="Attrition",
                               color_discrete_map=COLORS), width="stretch")

with performance:
    st.success(f"Best model by cross-validated F1: {best}")
    st.dataframe(scores.style.format("{:.3f}"), width="stretch")
    name = st.selectbox("Confusion matrix for", scores.index,
                        index=list(scores.index).index(best))
    cm = confusion_matrix(y_te, models[name].predict(X_te))
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Stays", "Leaves"],
                              y=["Stayed", "Left"], color_continuous_scale="Blues",
                              labels={"x": "Predicted", "y": "Actual"}),
                    width="stretch")

with predict:
    st.caption("Fields not shown here use the typical employee (median or most common value).")
    raw = df.drop(columns="Attrition")
    row = {c: (raw[c].median() if pd.api.types.is_numeric_dtype(raw[c])
               else raw[c].mode()[0]) for c in raw}
    cols = st.columns(3)
    for i, c in enumerate(["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
                           "DistanceFromHome", "JobSatisfaction", "WorkLifeBalance",
                           "OverTime", "JobRole", "Department", "MaritalStatus",
                           "BusinessTravel"]):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(raw[c]):
                row[c] = st.slider(c, int(raw[c].min()), int(raw[c].max()), int(row[c]))
            else:
                options = sorted(raw[c].unique())
                row[c] = st.selectbox(c, options, index=options.index(row[c]))
    x = encode(pd.DataFrame([row])).reindex(columns=columns, fill_value=0)
    score = models[best].predict_proba(x)[0, 1]
    st.metric("Attrition risk score", f"{score:.0%}")
    st.progress(float(score))
    st.caption("A ranking score from a SMOTE-balanced model, not a calibrated probability.")
