"""T08: inference-only Streamlit interface for the frozen T06 pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from src.canonical_model import load_canonical_model, check_reference_scores, RECONCILED

# Names and meanings come from T01's data dictionary; no excluded inputs.
FIELDS = {
    "Call  Failure": ("Call failures", "Number of failed calls."),
    "Complains": ("Complaint recorded", "0: no complaint; 1: complaint."),
    "Subscription  Length": ("Subscription length (months)", "Total months subscribed."),
    "Charge  Amount": ("Charge amount code", "Ordinal code: 0 lowest, 9 highest. Source code 10 is also present but its meaning is undocumented; no currency is specified."),
    "Seconds of Use": ("Call duration (seconds)", "Total call duration in seconds."),
    "Frequency of use": ("Number of calls", "Total call count."),
    "Frequency of SMS": ("Number of text messages", "Total SMS count."),
    "Distinct Called Numbers": ("Distinct called numbers", "UCI describes a count of distinct phone calls; no further definition is supplied."),
    "Tariff Plan": ("Tariff plan", "1: pay as you go; 2: contractual."),
    "Age": ("Age (source value)", "Integer age demographic as supplied by the source. Units and precise age interpretation are undocumented; do not substitute an age-group code."),
}
CATEGORIES = {
    "Complains": {0: "No complaint", 1: "Complaint"},
    "Tariff Plan": {1: "Pay as you go", 2: "Contractual"},
    "Charge  Amount": {i: str(i) for i in range(11)},
}


@st.cache_resource
def load_artifacts():
    """Use the same checksum-verified canonical binary as reconciled T06/T07."""
    model, config = load_canonical_model()
    if config["features"] != list(FIELDS) or config["required_raw_input_variables"] != list(FIELDS):
        raise ValueError("Unexpected input schema.")
    # Synthetic cases include a tied-neighbor input; no holdout dataset is loaded.
    cases = pd.read_csv(RECONCILED / "app_reference_cases.csv")
    scores = check_reference_scores(model, cases)
    if not np.array_equal((scores >= config["decision_threshold"]).astype(int), cases["y_pred"]):
        raise ValueError("Canonical reference decisions differ on this environment.")
    return model, config


def customer_frame(values, feature_names):
    """Require complete integer inputs; preserve original column order and types."""
    if set(values) != set(feature_names) or feature_names != list(FIELDS):
        raise ValueError("Customer fields do not match the required input schema.")
    checked = {}
    for name in feature_names:
        value = values[name]
        if value is None:
            raise ValueError("Complete every customer field before predicting.")
        if isinstance(value, (bool, str)) or not np.isfinite(value) or value != int(value):
            raise ValueError(f"{FIELDS[name][0]} must be a whole number.")
        if value < 0 or value > np.iinfo(np.int64).max:
            raise ValueError(f"{FIELDS[name][0]} must be a nonnegative integer supported by the input format.")
        if name in CATEGORIES and value not in CATEGORIES[name]:
            raise ValueError(f"Choose a listed option for {FIELDS[name][0]}.")
        checked[name] = int(value)
    return pd.DataFrame([checked], columns=feature_names, dtype="int64")


def predict_customer(model, config, frame):
    """Use the saved positive-class score and the T06 inclusive threshold rule."""
    if list(frame.columns) != config["features"] or not all(dtype == np.dtype("int64") for dtype in frame.dtypes):
        raise ValueError("Prediction input names or types do not match T06.")
    scores = np.asarray(model.predict_proba(frame), dtype=float)
    column = list(model.classes_).index(config["positive_class"]["label"])
    if scores.shape != (1, len(model.classes_)) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("The saved model returned an invalid score.")
    score = float(scores[0, column])
    return score, score >= config["decision_threshold"]


def show_model_information(config):
    with st.expander("Model information and limitations"):
        st.write(f"Canonical frozen classifier: {config['classifier']}; "
                 f"neighbors: {config['hyperparameters']['n_neighbors']}; "
                 f"voting weights: {config['hyperparameters']['weights']}.")
        st.markdown("Source: [Iranian Churn, UCI ID 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), "
                    "2020, [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0.")
        costs = config["error_costs"]
        st.write(f"The saved cost-sensitive threshold ({config['decision_threshold']:.2f}) balances missed churners "
                 f"and false alarms using illustrative costs: false positive = {costs['false_positive']}, "
                 f"false negative = {costs['false_negative']} ({costs['units']}). These are not measured financial costs.")
        try:
            historical = pd.read_csv(RECONCILED / "t06_holdout_comparison.csv")
            row = historical.loc[np.isclose(historical["threshold"], config["decision_threshold"])].iloc[0]
            st.write("Canonical reconciled T06 results (639 customers; already examined holdout, not a new independent evaluation): "
                     f"accuracy {row['accuracy']:.2%}, precision {row['precision']:.2%}, "
                     f"recall {row['recall']:.2%}, F1 {row['f1']:.4f}, ROC-AUC {row['roc_auc']:.4f}; "
                     f"illustrative total error cost {row['total_error_cost']:.0f}.")
            robustness = pd.read_csv(RECONCILED / "t07_robustness_metrics.csv")
            missing = robustness.loc[(robustness["scenario"] == "Missingness") & np.isclose(robustness["level"], .3)].iloc[0]
            st.write(f"Canonical T07 synthetic stress test: 30% randomly missing input cells reduced F1 to {missing['f1']:.4f} "
                     f"and increased illustrative error cost to {missing['total_error_cost']:.0f}. "
                     "Noise and synthetic usage shifts also changed performance. These experiments do not predict actual future performance.")
        except (OSError, ValueError, KeyError, IndexError):
            st.info("Canonical evaluation details could not be loaded. See results/reconciled/ and the experiment log.")
        st.write("Reconciled results are not guarantees for unseen customers. Historical T06/T07 results remain archived separately; exact original scores were not recovered. This is one Iranian telecom dataset and one holdout split, "
                 "with class imbalance, repeated feature vectors and no customer identifiers. "
                 "Operational input timing and some source definitions remain unverified. "
                 "The model may become less reliable when customer behavior or input data quality changes.")


def main():
    st.set_page_config(page_title="Telecom Customer Churn", page_icon="📞", layout="centered")
    st.title("Telecom Customer Churn Prediction")
    st.write("Customer churn means a customer stops using the telecom service. "
             "This decision-support tool helps retention staff prioritize customer review and outreach.")
    st.caption("An-Najah National University · Mohammed and Suad")
    try:
        model, config = load_artifacts()
    except FileNotFoundError:
        st.error("A required canonical model artifact is missing. Restore "
                 "results/t06_final_pipeline.joblib and results/reconciled/ configuration/reference files, then restart the application.")
        st.stop()
    except Exception:
        st.error("The saved T06 model could not be loaded or does not match its configuration. "
                 "Use the canonical artifacts and pinned dependencies, then restart. If the reference scores differ across computers, use the recorded canonical execution environment.")
        st.stop()
    st.caption("Canonical reconstructed model: predefined T06 settings, not selected for better holdout performance. "
               "Reconciled evaluation reuses an already examined holdout; exact historical score reproduction is not claimed.")
    st.subheader("Customer information")
    st.write("Enter aggregates from the first nine months to support a month-12 churn prediction. "
             "Complete every field. Numerical counts are nonnegative integers; no undocumented upper ranges are imposed.")
    with st.form("customer_input"):
        values = {}
        columns = st.columns(2)
        for position, (name, (label, help_text)) in enumerate(FIELDS.items()):
            with columns[position % 2]:
                if name in CATEGORIES:
                    choices = CATEGORIES[name]
                    values[name] = st.selectbox(label, options=list(choices), index=None,
                        format_func=lambda code, labels=choices: labels[code], help=help_text, key=name,
                        placeholder="Choose an option")
                else:
                    values[name] = st.number_input(label, min_value=0, value=None, step=1,
                        format="%d", help=help_text, key=name, placeholder="Enter a whole number")
        submitted = st.form_submit_button("Predict Customer Churn", type="primary")
    if submitted:
        try:
            frame = customer_frame(values, config["features"])
        except (ValueError, TypeError, OverflowError) as error:
            st.error(str(error))
        else:
            try:
                score, churn = predict_customer(model, config, frame)
            except Exception:
                st.error("A prediction could not be produced. Check the customer inputs and canonical model artifacts.")
            else:
                st.subheader("Prediction result")
                if churn:
                    st.warning("Customer predicted to churn.")
                    st.write("Recommend reviewing this customer for targeted retention outreach.")
                else:
                    st.success("Customer predicted not to churn.")
                    st.write("No immediate targeted retention intervention is recommended based on this prediction.")
                left, right = st.columns(2)
                left.metric("Model-estimated churn score", f"{score:.4%}")
                right.metric("Decision threshold", f"{config['decision_threshold']:.2f}")
                st.caption("Churn is predicted when the score is greater than or equal to the saved threshold.")
                st.info("This uncalibrated model score is not a reliable real-world probability. "
                        "For example, an 80% score does not guarantee an 80% chance of churn. "
                        "Recommendations support human decisions and are not guaranteed outcomes.")
    show_model_information(config)


if __name__ == "__main__":
    main()
