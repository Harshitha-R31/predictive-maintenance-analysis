
import os
import hmac
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Predictive Maintenance Analytics",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f6fb;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #302b63;
    text-align: center;
}

.subtitle {
    color: #777;
    text-align: center;
    font-size: 15px;
}

.login-card {
    background: white;
    padding: 30px;
    border-radius: 18px;
    box-shadow: 0 5px 25px rgba(0,0,0,0.08);
}

.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border-left: 5px solid #6c63ff;
    box-shadow: 0 2px 10px rgba(0,0,0,0.04);
}

.section-title {
    color: #302b63;
    font-size: 23px;
    font-weight: 700;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOGIN AUTHENTICATION
# =====================================================

def get_login_credentials():
    """Read login details from Streamlit secrets or environment."""
    try:
        username = st.secrets.get("LOGIN_USERNAME", "")
        password = st.secrets.get("LOGIN_PASSWORD", "")
    except Exception:
        username = ""
        password = ""

    username = username or os.environ.get("LOGIN_USERNAME", "")
    password = password or os.environ.get("LOGIN_PASSWORD", "")

    # Local/demo fallback so the dashboard can be opened before secrets
    # are configured. Override these with Streamlit secrets or environment
    # variables before deploying the app publicly.
    username = username or "admin"
    password = password or "Admin@12345"

    return str(username), str(password)


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


def login_page():
    st.markdown("<br><br>", unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.3, 1])

    with center:
        st.markdown(
            '<div class="main-title">⚙️ Predictive Maintenance</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="subtitle">AI-Based Machine Health Monitoring System</div>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("### Welcome Back!")
            st.write("Please sign in to access your analytics dashboard.")

            with st.form("login_form"):
                username = st.text_input(
                    "Username",
                    placeholder="Enter your username"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                submitted = st.form_submit_button(
                    "Login",
                    use_container_width=True
                )

            if submitted:
                correct_username, correct_password = get_login_credentials()

                if not correct_username or not correct_password:
                    st.error(
                        "Login credentials are not configured. "
                        "Add LOGIN_USERNAME and LOGIN_PASSWORD "
                        "to your Streamlit secrets."
                    )
                elif (
                    hmac.compare_digest(username, correct_username)
                    and hmac.compare_digest(password, correct_password)
                ):
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        st.markdown(
            '<div class="subtitle">Secure Dashboard Access</div>',
            unsafe_allow_html=True
        )


if not st.session_state.logged_in:
    login_page()
    st.stop()


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.sidebar.title("⚙️ Predictive Maintenance")
st.sidebar.caption("AI-Based Analytics Dashboard")

if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state.logged_in = False
    st.rerun()

st.title("⚙️ Predictive Maintenance Analytics")
st.caption(
    "Monitor machine health, detect unusual sensor readings "
    "and analyze machine failures."
)


# =====================================================
# DATASET LOADING
# =====================================================

st.sidebar.divider()
st.sidebar.subheader("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload maintenance CSV",
    type=["csv"]
)

default_file = Path("data/sensor_maintenance_data.csv")

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Uploaded dataset loaded.")
    elif default_file.exists():
        df = pd.read_csv(default_file)
        st.sidebar.success("Default dataset loaded.")
    else:
        st.info(
            "Upload your maintenance CSV file from the sidebar "
            "to start using the dashboard."
        )
        st.stop()

except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()


# =====================================================
# DATA CLEANING AND VALIDATION
# =====================================================

df.columns = df.columns.astype(str).str.strip()

required_columns = [
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "Your dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.write("Available columns:", df.columns.tolist())
    st.stop()

sensor_columns = [
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for col in sensor_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Machine failure"] = pd.to_numeric(
    df["Machine failure"], errors="coerce"
)

df = df.dropna(subset=required_columns).copy()

df = df[
    df["Machine failure"].isin([0, 1])
].copy()

df["Machine failure"] = df["Machine failure"].astype(int)

if df.empty:
    st.error("No valid records were found in the uploaded dataset.")
    st.stop()

df = df.reset_index(drop=True)
df["Record Number"] = np.arange(1, len(df) + 1)


# =====================================================
# SIDEBAR FILTERS
# =====================================================

st.sidebar.divider()
st.sidebar.subheader("Analysis Settings")

z_threshold = st.sidebar.slider(
    "Anomaly detection threshold",
    min_value=1.0,
    max_value=5.0,
    value=3.0,
    step=0.5
)

equipment_column = next(
    (
        col for col in ["UDI", "Product ID", "Equipment ID"]
        if col in df.columns
    ),
    None
)

filtered_df = df.copy()

if equipment_column:
    equipment_values = sorted(
        df[equipment_column].dropna().unique().tolist(),
        key=lambda x: str(x)
    )

    selected_equipment = st.sidebar.selectbox(
        "Select equipment",
        ["All Equipment"] + equipment_values
    )

    if selected_equipment != "All Equipment":
        filtered_df = df[
            df[equipment_column] == selected_equipment
        ].copy()

if filtered_df.empty:
    st.warning("No records found for the selected equipment.")
    st.stop()


# =====================================================
# ANOMALY DETECTION
# =====================================================

anomaly_df = filtered_df.copy()

z_scores = pd.DataFrame(index=anomaly_df.index)

for col in sensor_columns:
    mean_value = anomaly_df[col].mean()
    std_value = anomaly_df[col].std(ddof=0)

    if pd.isna(std_value) or std_value == 0:
        z_scores[col] = 0.0
    else:
        z_scores[col] = (
            anomaly_df[col] - mean_value
        ) / std_value

anomaly_df["Anomaly Score"] = (
    z_scores.abs().sum(axis=1)
)

anomaly_df["Anomaly Alert"] = (
    z_scores.abs().gt(z_threshold).any(axis=1)
)

anomaly_df["Status"] = np.where(
    anomaly_df["Anomaly Alert"],
    "Anomaly Detected",
    "Normal"
)


# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

st.markdown(
    '<p class="section-title">Dashboard Overview</p>',
    unsafe_allow_html=True
)

total_records = len(filtered_df)
failure_count = int(filtered_df["Machine failure"].sum())
normal_count = total_records - failure_count
anomaly_count = int(anomaly_df["Anomaly Alert"].sum())

failure_percentage = (
    failure_count / total_records * 100
    if total_records else 0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", f"{total_records:,}")
c2.metric("Normal Records", f"{normal_count:,}")
c3.metric("Machine Failures", f"{failure_count:,}")
c4.metric("Anomaly Alerts", f"{anomaly_count:,}")

st.caption(
    f"Observed machine failure rate: {failure_percentage:.2f}%"
)

st.divider()


# =====================================================
# DATASET PREVIEW
# =====================================================

with st.expander("📁 View Dataset Preview"):
    st.dataframe(
        filtered_df.head(100),
        width="stretch"
    )

    st.write("Dataset shape:", filtered_df.shape)
    st.write("Available columns:", filtered_df.columns.tolist())


# =====================================================
# SENSOR ANALYSIS
# =====================================================

st.markdown(
    '<p class="section-title">📊 Sensor Analysis</p>',
    unsafe_allow_html=True
)

plot_df = filtered_df.copy()

# Use record order for the X-axis. A single machine can have many
# readings with identical/near-identical timestamps, which compresses
# the chart into a tiny time window and makes trends appear blank.
plot_df["Chart Record"] = np.arange(1, len(plot_df) + 1)
x_axis = "Chart Record"

# Preserve the existing AI4I sensor features and add common sensor
# fields when they are present in a different uploaded sensor CSV.
candidate_sensor_columns = [
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature_C",
    "Vibration_ms2",
    "Voltage_V",
    "Temperature (°C)",
    "Vibration (m/s²)",
    "Voltage (V)",
    "Air temperature [K]",
    "Process temperature [K]",
]

available_sensor_columns = [
    col for col in candidate_sensor_columns if col in plot_df.columns
]

if not available_sensor_columns:
    st.warning(
        "No supported sensor columns were found in the selected machine data. "
        "Available columns: " + ", ".join(map(str, plot_df.columns))
    )
else:
    for sensor in available_sensor_columns:
        plot_df[sensor] = pd.to_numeric(plot_df[sensor], errors="coerce")

    # Keep records with at least one valid sensor value.
    plot_df = plot_df.dropna(
        subset=available_sensor_columns,
        how="all"
    ).copy()

    if plot_df.empty:
        st.warning("The selected machine has no numeric sensor readings to plot.")
    else:
        # Match anomaly flags by original dataframe index, so the red
        # markers correspond to the exact records flagged by detection.
        if "Anomaly Alert" in anomaly_df.columns:
            plot_df["Anomaly Alert"] = (
                anomaly_df["Anomaly Alert"]
                .reindex(plot_df.index)
                .fillna(False)
                .astype(bool)
            )
        else:
            plot_df["Anomaly Alert"] = False

        anomaly_points = plot_df[plot_df["Anomaly Alert"]]

        st.caption(
            f"Machine records shown: {len(plot_df):,} | "
            f"Anomalous records highlighted: {len(anomaly_points):,}. "
            "Red markers indicate readings flagged by the Z-score detector."
        )

        chart_df = plot_df
        if len(chart_df) > 5000:
            sample_positions = np.linspace(
                0, len(chart_df) - 1, 5000
            ).astype(int)
            chart_df = chart_df.iloc[sample_positions].copy()

        # Show every available sensor trend, with red anomaly markers.
        chart_columns = st.columns(2)
        for index, sensor in enumerate(available_sensor_columns):
            sensor_chart = chart_df.dropna(subset=[sensor]).copy()
            if sensor_chart.empty:
                continue

            with chart_columns[index % 2]:
                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=sensor_chart[x_axis],
                        y=sensor_chart[sensor],
                        mode="lines",
                        name="Sensor reading",
                        line={"color": "#2878B5", "width": 1.8},
                        connectgaps=False,
                        hovertemplate=(
                            "Record: %{x}<br>"
                            + sensor
                            + ": %{y:.3f}<extra></extra>"
                        ),
                    )
                )

                sensor_anomalies = sensor_chart[
                    sensor_chart["Anomaly Alert"]
                ]
                if not sensor_anomalies.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=sensor_anomalies[x_axis],
                            y=sensor_anomalies[sensor],
                            mode="markers",
                            name="Anomaly detected",
                            marker={
                                "color": "red",
                                "size": 9,
                                "symbol": "x",
                                "line": {"width": 1.5, "color": "darkred"},
                            },
                            hovertemplate=(
                                "⚠ Anomaly detected<br>"
                                "Record: %{x}<br>"
                                + sensor
                                + ": %{y:.3f}<extra></extra>"
                            ),
                        )
                    )

                fig.update_layout(
                    title=sensor,
                    xaxis_title="Record Number",
                    yaxis_title=sensor,
                    template="plotly_white",
                    height=360,
                    margin={"l": 35, "r": 20, "t": 55, "b": 45},
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.12, "x": 0},
                )
                fig.update_xaxes(showgrid=True)
                fig.update_yaxes(showgrid=True)
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"sensor_trend_{index}"
                )

        if anomaly_points.empty:
            st.info(
                "No readings crossed the current anomaly threshold for "
                "this machine. Lower the anomaly threshold to make detection "
                "more sensitive."
            )
        else:
            st.warning(
                f"{len(anomaly_points):,} anomalous record(s) are highlighted "
                "with red X markers on the sensor graphs."
            )

# =====================================================
# MACHINE FAILURE ANALYSIS
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">🔧 Machine Failure Analysis</p>',
    unsafe_allow_html=True
)

failure_data = pd.DataFrame({
    "Machine Status": [
        "Normal Equipment",
        "Machine Failure"
    ],
    "Count": [
        normal_count,
        failure_count
    ]
})

col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        failure_data,
        names="Machine Status",
        values="Count",
        title="Normal vs Failed Machines",
        hole=0.45
    )
    st.plotly_chart(fig, width="stretch")

with col2:
    fig = px.bar(
        failure_data,
        x="Machine Status",
        y="Count",
        color="Machine Status",
        title="Machine Failure Count"
    )
    st.plotly_chart(fig, width="stretch")


# =====================================================
# FAILURE TYPE ANALYSIS
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">⚠️ Failure Type Analysis</p>',
    unsafe_allow_html=True
)

failure_flags = ["TWF", "HDF", "PWF", "OSF"]

available_flags = [
    col for col in failure_flags if col in filtered_df.columns
]

if available_flags:
    failure_counts = []

    for col in available_flags:
        values = pd.to_numeric(
            filtered_df[col],
            errors="coerce"
        ).fillna(0)

        failure_counts.append({
            "Failure Type": col,
            "Count": int((values == 1).sum())
        })

    failure_type_df = pd.DataFrame(failure_counts)

    fig = px.bar(
        failure_type_df,
        x="Failure Type",
        y="Count",
        color="Failure Type",
        title="Failure Type Distribution"
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(failure_type_df, width="stretch")

    st.caption(
        "Failure flags may overlap. Their counts should not be "
        "added together to calculate total machine failures."
    )
else:
    st.info("No TWF, HDF, PWF or OSF columns were found.")


# =====================================================
# ANOMALY DETECTION RESULTS
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">🚨 Anomaly Detection</p>',
    unsafe_allow_html=True
)

st.write(
    "The dashboard uses sensor Z-scores to identify readings "
    "that are unusually far from the selected dataset's average."
)

alert_df = anomaly_df[
    anomaly_df["Anomaly Alert"]
].copy()

if not alert_df.empty:
    st.warning(f"{len(alert_df)} unusual records detected.")

    display_columns = [
        "Record Number",
        *sensor_columns,
        "Anomaly Score",
        "Status"
    ]

    st.dataframe(
        alert_df[display_columns],
        width="stretch"
    )

    csv_data = alert_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Anomaly Report",
        data=csv_data,
        file_name="anomaly_report.csv",
        mime="text/csv"
    )
else:
    st.success("No unusual sensor readings detected.")

st.caption(
    "An anomaly is a statistical alert, not proof of a machine failure."
)


# =====================================================
# ROOT CAUSE ANALYSIS
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">🔍 Root Cause Analysis</p>',
    unsafe_allow_html=True
)

normal_data = filtered_df[
    filtered_df["Machine failure"] == 0
]

failed_data = filtered_df[
    filtered_df["Machine failure"] == 1
]

if not normal_data.empty and not failed_data.empty:

    root_cause_data = []

    for col in sensor_columns:
        root_cause_data.append({
            "Sensor": col,
            "Normal Average": normal_data[col].mean(),
            "Failure Average": failed_data[col].mean()
        })

    root_df = pd.DataFrame(root_cause_data)

    melted_df = root_df.melt(
        id_vars="Sensor",
        var_name="Machine Status",
        value_name="Average Value"
    )

    fig = px.bar(
        melted_df,
        x="Sensor",
        y="Average Value",
        color="Machine Status",
        barmode="group",
        title="Sensor Average: Normal vs Failed Records"
    )

    st.plotly_chart(fig, width="stretch")
    st.dataframe(root_df, width="stretch")

    st.caption(
        "These comparisons show associations in the dataset; "
        "they do not prove the cause of a failure."
    )
else:
    st.info(
        "Root cause comparison requires both normal and failed records."
    )


# =====================================================
# MACHINE LEARNING MODEL
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">🤖 Machine Learning Prediction</p>',
    unsafe_allow_html=True
)

st.write(
    "A Random Forest classifier is trained to predict the "
    "Machine failure label using the three available sensor features."
)

features = sensor_columns
target = "Machine failure"

model_data = filtered_df[
    features + [target]
].dropna()

X = model_data[features]
y = model_data[target]

class_counts = y.value_counts()

if len(class_counts) < 2 or class_counts.min() < 2:
    st.warning(
        "The selected data needs at least two records in each "
        "machine failure class to train and evaluate the model."
    )
else:
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        m2.metric("Precision", f"{precision * 100:.2f}%")
        m3.metric("Recall", f"{recall * 100:.2f}%")
        m4.metric("F1 Score", f"{f1 * 100:.2f}%")

        col1, col2 = st.columns(2)

        with col1:
            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            fig = px.imshow(
                cm,
                x=["Predicted Normal", "Predicted Failure"],
                y=["Actual Normal", "Actual Failure"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix"
            )

            st.plotly_chart(fig, width="stretch")

        with col2:
            importance_df = pd.DataFrame({
                "Sensor": features,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Sensor",
                orientation="h",
                title="Feature Importance"
            )

            st.plotly_chart(fig, width="stretch")

        with st.expander("View Classification Report"):
            report = classification_report(
                y_test,
                predictions,
                zero_division=0
            )
            st.text(report)

        st.success("Random Forest model trained and evaluated.")

        st.caption(
            "These scores are evaluation results on a held-out test set. "
            "They are not a guarantee of future machine performance."
        )

    except Exception as e:
        st.error(f"Machine learning error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#777;padding:15px;">
        <b>Predictive Maintenance Analytics</b><br>
        AI-Based Machine Health Monitoring System<br>
        Built using Python, Streamlit and Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
