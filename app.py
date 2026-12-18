import calendar
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import prepare_features

st.set_page_config(page_title="Term Deposit Predictor", page_icon="🏦")


@st.cache_resource
def load_model():
    """Load the saved pipeline once. Nothing is trained here."""
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- Options and ready-made examples ----------
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]
AVERAGE_RATE = 0.117  # share of subscribers in the dataset

# Three real clients from the test set. The model is right about the first two
# and wrong about the third, who did subscribe (row 891 in our error analysis).
EXAMPLES = {
    "Retiree, past success": dict(
        age=68, job="retired", marital="married", education="secondary", balance=1146,
        housing="no", loan="no", default="no", contact="cellular", month="mar", day=3,
        calls_made=1, contacted="Yes", poutcome="success", pdays=110, previous=3),
    "Worker, no history": dict(
        age=40, job="blue-collar", marital="divorced", education="secondary", balance=125,
        housing="yes", loan="no", default="no", contact="unknown", month="may", day=19,
        calls_made=1, contacted="No"),
    "Missed subscriber": dict(
        age=53, job="services", marital="divorced", education="primary", balance=-291,
        housing="yes", loan="yes", default="no", contact="unknown", month="may", day=7,
        calls_made=0, contacted="No"),
}
DEFAULTS = dict(
    age=40, job="technician", marital="married", education="secondary", balance=450,
    housing="yes", loan="no", default="no", contact="cellular", month="jul", day=15,
    calls_made=0, contacted="No", poutcome="failure", pdays=180, previous=1)

# Every input reads its value from session_state, so an example can fill the form.
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)


def fill_form(example):
    st.session_state.update(example)


def nice(text):
    return text.replace(".", "").capitalize()


# ---------- Title and description ----------
st.title("Will this client open a term deposit?")
st.write(
    "This app predicts whether a bank client will subscribe to a term deposit if the bank "
    "calls them. Use information known before the call. Enter one client or upload a file."
)

mode = st.radio("Prediction mode", ["Single client", "Batch upload"], horizontal=True)
if mode == "Batch upload":
    from batch import render_batch
    render_batch(st, model)
else:
    st.write("Start from an example, or fill in the form yourself:")
    for column, (label, example) in zip(st.columns(3), EXAMPLES.items()):
        column.button(label, on_click=fill_form, args=(example,), width="stretch")

    # ---------- Inputs ----------
    st.subheader("Client")
    left, right = st.columns(2)
    left.slider("Age", 18, 95, key="age")
    right.number_input("Average yearly balance (€)", -8019, 102127, step=100, key="balance",
                       help="Can be negative if the account is overdrawn.")
    left.selectbox("Job", JOBS, key="job", format_func=nice)
    right.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"],
                    key="education", format_func=nice)
    left.selectbox("Marital status", ["single", "married", "divorced"],
                   key="marital", format_func=nice,
                   help="“Divorced” also covers widowed clients.")
    right.selectbox("Credit in default?", ["no", "yes"], key="default", format_func=nice)
    left.selectbox("Housing loan?", ["no", "yes"], key="housing", format_func=nice)
    right.selectbox("Personal loan?", ["no", "yes"], key="loan", format_func=nice)

    st.subheader("Planned call")
    left, right = st.columns(2)
    left.selectbox("Month", MONTHS, key="month",
                   format_func=lambda m: calendar.month_name[MONTHS.index(m) + 1])
    right.number_input("Day of the month", 1, 31, key="day")
    left.selectbox("Contact type", ["cellular", "telephone", "unknown"],
                   key="contact", format_func=nice)
    right.number_input("Calls already made in this campaign", 0, 62, key="calls_made",
                       help="Do not count the call you are planning now.")

    st.subheader("Previous campaigns")
    st.radio("Was the client contacted in an earlier campaign?", ["No", "Yes"],
             key="contacted", horizontal=True)
    was_contacted = st.session_state.contacted == "Yes"
    if was_contacted:
        left, middle, right = st.columns(3)
        left.selectbox("Outcome", ["success", "failure", "other"],
                       key="poutcome", format_func=nice)
        middle.number_input("Days since last contact", 1, 871, key="pdays")
        right.number_input("Number of contacts", 1, 275, key="previous")

    # ---------- Prediction ----------
    if st.button("Predict", type="primary", width="stretch"):
        form = st.session_state
        last_day = calendar.monthrange(2012, MONTHS.index(form.month) + 1)[1]
        if form.day > last_day:
            st.error(f"This month has only {last_day} days. Change the day and press Predict.")
            st.stop()

        # One row with the same raw columns as the UCI file.
        client = pd.DataFrame([{
            "age": form.age, "job": form.job, "marital": form.marital,
            "education": form.education, "default": form.default, "balance": form.balance,
            "housing": form.housing, "loan": form.loan, "contact": form.contact,
            "day": form.day, "month": form.month,
            "campaign": form.calls_made + 1,  # UCI counts the planned call too
            "pdays": form.pdays if was_contacted else -1,
            "previous": form.previous if was_contacted else 0,
            "poutcome": form.poutcome if was_contacted else "unknown",
        }])
        features = prepare_features(client)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0, 1]

        if prediction == 1:
            st.success("### Prediction: Yes\nThe client is likely to subscribe.")
        else:
            st.info("### Prediction: No\nThe client is unlikely to subscribe.")

        left, right = st.columns(2)
        left.metric("Probability of subscribing", f"{probability:.1%}")
        right.metric("Compared with the average client (11.7%)",
                     f"{probability / AVERAGE_RATE:.1f} times")
        st.progress(float(probability))
        st.caption("The model answers Yes when the probability is 50% or higher.")
        if prediction == 0 and not was_contacted:
            st.warning("Be careful with a No here: for clients without earlier contact, the "
                       "model found only 22 of 666 real subscribers in the test set.")

# ---------- About the model ----------
with st.expander("About the model"):
    st.markdown(
        """
**Model:** Logistic Regression in a scikit-learn pipeline (scaling, one-hot encoding,
classifier), loaded from `model.joblib`.

**Data:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
44,923 phone contacts of a Portuguese bank after cleaning, 2008–2010.
Trained on 80%, tested on 20%.

| Test metric | Value |
|---|---|
| Accuracy | 0.894 (always answering No gives 0.883) |
| Precision (Yes) | 0.659 |
| Recall (Yes) | 0.187 |
| F1 (Yes) | 0.292 |
| ROC-AUC | 0.770 |

**Does well:** about two of three clients it marks Yes really subscribe.

**Limitation:** it misses about four of five subscribers, mostly clients with no earlier
contact.

**Not used:** call duration, because it is known only after the call.
"""
    )
st.caption("Team 67, Predict & Conquer: Azamat Alipbek, Dariga Beisenbay, "
           "Galymzhomart Bekmuratov. Course project, not for real banking decisions.")

