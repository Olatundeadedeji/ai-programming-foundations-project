from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking",
    "time",
    "DEATH_EVENT",
]


def load_clinical_data(path):
    """Load the heart failure clinical records dataset from a CSV file."""
    return pd.read_csv(path)


def validate_required_columns(df, required_columns=None):
    """Validate that the dataframe contains every required clinical column."""
    required_columns = required_columns or REQUIRED_COLUMNS
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return True


def clean_clinical_records(df):
    """Return a cleaned clinical dataframe with standardized names and numeric values."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip().str.lower()

    numeric_columns = [
        "age",
        "anaemia",
        "creatinine_phosphokinase",
        "diabetes",
        "ejection_fraction",
        "high_blood_pressure",
        "platelets",
        "serum_creatinine",
        "serum_sodium",
        "sex",
        "smoking",
        "time",
        "death_event",
    ]
    for column in numeric_columns:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=[column for column in numeric_columns if column in cleaned.columns])
    return cleaned


def add_intake_features(df):
    """Add readable labels and rule-based descriptive risk indicators for summaries."""
    enhanced = df.copy()
    enhanced["outcome_label"] = enhanced["death_event"].map({0: "Survived Follow-up", 1: "Died During Follow-up"})
    enhanced["sex_label"] = enhanced["sex"].map({0: "Female", 1: "Male"})
    enhanced["anaemia_label"] = enhanced["anaemia"].map({0: "No Anaemia", 1: "Anaemia"})
    enhanced["diabetes_label"] = enhanced["diabetes"].map({0: "No Diabetes", 1: "Diabetes"})
    enhanced["high_blood_pressure_label"] = enhanced["high_blood_pressure"].map(
        {0: "No High Blood Pressure", 1: "High Blood Pressure"}
    )
    enhanced["smoking_label"] = enhanced["smoking"].map({0: "Non-smoker", 1: "Smoker"})

    enhanced["age_group"] = pd.cut(
        enhanced["age"],
        bins=[0, 50, 60, 70, 120],
        labels=["Under 50", "50-59", "60-69", "70+"],
        include_lowest=True,
    )
    enhanced["ejection_fraction_band"] = pd.cut(
        enhanced["ejection_fraction"],
        bins=[0, 30, 40, 100],
        labels=["30 or below", "31-40", "Above 40"],
        include_lowest=True,
    )
    enhanced["creatinine_flag"] = enhanced["serum_creatinine"].apply(
        lambda value: "Above 1.5" if value > 1.5 else "1.5 or below"
    )
    enhanced["sodium_flag"] = enhanced["serum_sodium"].apply(
        lambda value: "Below 135" if value < 135 else "135 or above"
    )

    return enhanced


def summarize_dataset(df):
    """Return basic dataset size, missingness, duplicate, and outcome summary values."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "death_event_rate": round(float(df["death_event"].mean() * 100), 2),
    }


def outcome_rate_by_group(df, group_column):
    """Return counts and death-event rates grouped by a selected feature."""
    summary = (
        df.groupby(group_column, observed=True)
        .agg(records=("death_event", "size"), death_event_rate=("death_event", "mean"))
        .reset_index()
    )
    summary["death_event_rate"] = (summary["death_event_rate"] * 100).round(2)
    return summary.sort_values("death_event_rate", ascending=False)


def numeric_summary_by_outcome(df, columns):
    """Return mean, median, and standard deviation for numeric fields by outcome."""
    return df.groupby("outcome_label")[columns].agg(["mean", "median", "std"]).round(2)


def export_text_report(path, lines):
    """Write a plain-text summary report to the requested path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
