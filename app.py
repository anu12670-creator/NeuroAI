
import os
import tempfile
from io import BytesIO
from datetime import datetime

import mne
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)


# ==========================================
# 1. APPLICATION SETTINGS
# ==========================================

st.set_page_config(
    page_title="NeuroAI | EEG Analysis",
    page_icon="🧠",
    layout="wide"
)

MODEL_PATH = "models/neuroai_v3_best.keras"
NORMALIZATION_PATH = "models/neuroai_v3_normalization.npz"

THRESHOLD = 0.470
SAMPLE_RATE = 256
WINDOW_SECONDS = 10
WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS

EXPECTED_CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8-0",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
    "P7-T7",
    "T7-FT9",
    "FT9-FT10",
    "FT10-T8"
]

EXPECTED_ALL_CHANNELS = EXPECTED_CHANNELS + ["T8-P8-1"]


# ==========================================
# 2. LOAD V3 MODEL
# ==========================================

@st.cache_resource
def load_neuroai():

    model = load_model(MODEL_PATH)

    normalization = np.load(NORMALIZATION_PATH)

    mean = normalization["mean"]
    std = normalization["std"]

    if mean.shape != (22,) or std.shape != (22,):
        raise ValueError("Invalid V3 normalization dimensions.")

    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("Invalid normalization values.")

    if np.any(std <= 0):
        raise ValueError("Invalid normalization standard deviation.")

    return model, mean, std


# ==========================================
# 3. READ AND VALIDATE EDF
# ==========================================

def read_edf(uploaded_file):

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".edf",
            delete=False
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        raw = mne.io.read_raw_edf(
            temp_path,
            preload=True,
            verbose=False
        )

        # Select EEG channels only.
        raw.pick(picks="eeg")

        channel_names = list(raw.ch_names)

        if channel_names != EXPECTED_ALL_CHANNELS:

            raise ValueError(
                "EEG channel names or order do not match "
                "the CHB-MIT V3 training configuration.\n\n"
                f"Expected 23 channels, received: {channel_names}"
            )

        if not np.isclose(raw.info["sfreq"], SAMPLE_RATE):

            raise ValueError(
                f"Expected sampling rate of 256 Hz. "
                f"Received {raw.info['sfreq']} Hz."
            )

        if raw.n_times < WINDOW_SIZE:

            raise ValueError(
                "EDF recording is shorter than 10 seconds."
            )

        return raw

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# 4. ANALYZE EEG RECORDING
# ==========================================

def analyze_recording(raw, model, mean, std):

    number_of_windows = raw.n_times // WINDOW_SIZE

    results = []

    quality_results = []

    batch_size = 64

    for batch_start in range(0, number_of_windows, batch_size):

        batch_end = min(
            batch_start + batch_size,
            number_of_windows
        )

        start_sample = batch_start * WINDOW_SIZE
        end_sample = batch_end * WINDOW_SIZE

        # Read the first 22 channels in training order.
        data = raw.get_data(
            picks=list(range(22)),
            start=start_sample,
            stop=end_sample
        )

        batch_count = batch_end - batch_start

        windows = data.reshape(
            22,
            batch_count,
            WINDOW_SIZE
        ).transpose(1, 2, 0)

        # Basic signal-quality checks.
        finite = np.isfinite(windows).all(axis=(1, 2))

        channel_std = np.std(windows, axis=1)

        flatline = np.any(
            channel_std < 1e-8,
            axis=1
        )

        quality = finite & (~flatline)

        # Replace non-finite values only to prevent
        # numerical errors during model inference.
        windows = np.nan_to_num(
            windows,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Apply V3 training normalization.
        windows = (
            windows - mean.reshape(1, 1, 22)
        ) / std.reshape(1, 1, 22)

        predictions = model.predict(
            windows,
            verbose=0
        ).reshape(-1)

        for i, score in enumerate(predictions):

            window_number = batch_start + i

            results.append({
                "Window": window_number,
                "Start (seconds)": window_number * WINDOW_SECONDS,
                "End (seconds)": (window_number + 1) * WINDOW_SECONDS,
                "Model Score": float(score),
                "Flagged": bool(score >= THRESHOLD)
            })

            quality_results.append({
                "Window": window_number,
                "Signal Quality Check": (
                    "Passed" if quality[i] else "Review"
                )
            })

    return (
        pd.DataFrame(results),
        pd.DataFrame(quality_results)
    )


# ==========================================
# 5. MERGE FLAGGED INTERVALS
# ==========================================

def get_flagged_intervals(results):

    intervals = []

    active_start = None
    active_end = None

    for _, row in results.iterrows():

        if row["Flagged"]:

            if active_start is None:
                active_start = row["Start (seconds)"]

            active_end = row["End (seconds)"]

        else:

            if active_start is not None:

                intervals.append({
                    "Start (seconds)": active_start,
                    "End (seconds)": active_end,
                    "Duration (seconds)": active_end - active_start
                })

                active_start = None
                active_end = None

    if active_start is not None:

        intervals.append({
            "Start (seconds)": active_start,
            "End (seconds)": active_end,
            "Duration (seconds)": active_end - active_start
        })

    return pd.DataFrame(intervals)




# ==========================================
# 6. BUILD PROFESSIONAL PDF REPORT
# ==========================================

def build_pdf_report(report, intervals, edf_name, raw_info):
    """Create a downloadable PDF containing experimental EEG results."""

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NeuroAITitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        fontSize=20,
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        "NeuroAISubtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#526477"),
        fontSize=9,
        spaceAfter=14
    )
    section_style = ParagraphStyle(
        "NeuroAISection",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=6
    )
    small_style = ParagraphStyle(
        "NeuroAISmall",
        parent=styles["Normal"],
        fontSize=8,
        leading=10
    )
    warning_style = ParagraphStyle(
        "NeuroAIWarning",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#8A1C1C"),
        borderColor=colors.HexColor("#D9A3A3"),
        borderWidth=0.7,
        borderPadding=7,
        spaceBefore=8,
        spaceAfter=8
    )

    total_windows = len(report)
    flagged_windows = int(report["Flagged"].sum()) if total_windows else 0
    passed_checks = int(
        (report["Signal Quality Check"] == "Passed").sum()
    ) if total_windows else 0
    review_checks = total_windows - passed_checks
    duration = float(raw_info.get("duration", 0))
    channels = raw_info.get("channels", [])

    story = [
        Paragraph("NeuroAI", title_style),
        Paragraph(
            "AI-Powered EEG Seizure Detection Research System",
            subtitle_style
        ),
        Paragraph(
            "<b>RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DIAGNOSTIC TOOL.</b> "
            "This model has demonstrated substantial false-positive rates. "
            "Its outputs must not be used for diagnosis, treatment, or clinical decisions.",
            warning_style
        ),
        Paragraph("Recording and Analysis Information", section_style)
    ]

    metadata = [
        ["Recording file", str(edf_name)],
        ["Report generated", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")],
        ["Recording duration", f"{duration:.2f} seconds ({duration / 60:.2f} minutes)"],
        ["EEG channels used", str(len(channels))],
        ["Sampling rate", f"{SAMPLE_RATE} Hz"],
        ["Window length", f"{WINDOW_SECONDS} seconds"],
        ["V3 research threshold", f"{THRESHOLD:.3f}"]
    ]
    metadata_table = Table(metadata, colWidths=[1.8 * inch, 7.5 * inch])
    metadata_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF0F6")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#17365D")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D2DC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))
    story.extend([metadata_table, Paragraph("Analysis Summary", section_style)])

    summary = [
        ["Total windows", "Model-flagged windows", "Flagged intervals",
         "Quality checks passed", "Quality checks requiring review"],
        [str(total_windows), str(flagged_windows), str(len(intervals)),
         str(passed_checks), str(review_checks)]
    ]
    summary_table = Table(
        summary,
        colWidths=[1.85 * inch, 2.0 * inch, 1.65 * inch, 1.8 * inch, 2.0 * inch]
    )
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F1F5F9")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D2DC")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))
    story.append(summary_table)

    story.append(Paragraph("Model-Flagged Intervals", section_style))
    if len(intervals) > 0:
        interval_data = [[
            "Interval", "Start (seconds)", "End (seconds)", "Duration (seconds)"
        ]]
        for index, row in intervals.iterrows():
            interval_data.append([
                str(index + 1),
                f"{float(row['Start (seconds)']):.2f}",
                f"{float(row['End (seconds)']):.2f}",
                f"{float(row['Duration (seconds)']):.2f}"
            ])
        interval_table = Table(
            interval_data,
            repeatRows=1,
            colWidths=[1.2 * inch, 2.0 * inch, 2.0 * inch, 2.2 * inch]
        )
        interval_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D2DC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]))
        story.append(interval_table)
    else:
        story.append(Paragraph(
            "No model-flagged intervals were identified in this recording.",
            styles["Normal"]
        ))

    story.append(Paragraph("Flagged Window Details", section_style))
    flagged = report[report["Flagged"]].copy()
    if len(flagged) > 0:
        detail_data = [[
            "Window", "Start (s)", "End (s)", "Model score", "Signal quality"
        ]]
        for _, row in flagged.iterrows():
            detail_data.append([
                str(int(row["Window"])),
                f"{float(row['Start (seconds)']):.2f}",
                f"{float(row['End (seconds)']):.2f}",
                f"{float(row['Model Score']):.4f}",
                str(row["Signal Quality Check"])
            ])
        detail_table = Table(
            detail_data,
            repeatRows=1,
            colWidths=[1.2 * inch, 1.6 * inch, 1.6 * inch, 1.6 * inch, 2.0 * inch]
        )
        detail_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D2DC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F5F9")]),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]))
        story.append(detail_table)
    else:
        story.append(Paragraph(
            "There are no flagged windows to list.",
            styles["Normal"]
        ))

    story.extend([
        Spacer(1, 14),
        Paragraph(
            "<b>Interpretation:</b> A flagged window indicates only that the "
            "model score met or exceeded the configured research threshold. "
            "It does not establish that a seizure occurred. Signal-quality "
            "checks are basic numerical checks and are not a clinical EEG "
            "quality assessment.",
            small_style
        ),
        Spacer(1, 6),
        Paragraph(
            "This document is an experimental research output generated by "
            "NeuroAI V3. It is not a medical report and must not be used to "
            "make clinical decisions.",
            warning_style
        )
    ])

    document.build(story)
    buffer.seek(0)
    return buffer.getvalue()



# ==========================================
# 7. APPLICATION INTERFACE
# ==========================================

st.title("🧠 NeuroAI")

st.subheader(
    "AI-Powered EEG Seizure Detection Research System"
)

st.warning(
    "RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DIAGNOSTIC TOOL. "
    "This model has demonstrated substantial false-positive "
    "rates and must not be used for clinical decisions."
)

st.markdown(
    """
    Upload an EEG recording in EDF format to analyze
    the signal using the NeuroAI V3 research model.
    """
)

# Load model.

try:

    model, mean, std = load_neuroai()

    st.success("NeuroAI V3 model loaded successfully.")

except Exception as error:

    st.error(f"Model loading error: {error}")
    st.stop()


# ==========================================
# 7. EDF UPLOAD
# ==========================================

st.header("1. Upload EEG Recording")

uploaded_file = st.file_uploader(
    "Choose an EEG EDF file",
    type=["edf"]
)

if uploaded_file is not None:

    st.write("Uploaded file:", uploaded_file.name)

    if st.button("Start EEG Analysis", type="primary"):

        try:

            with st.spinner("Reading and validating EEG recording..."):

                raw = read_edf(uploaded_file)

            st.success("EDF validation completed.")

            with st.spinner("Analyzing EEG windows using V3 CNN..."):

                results, quality = analyze_recording(
                    raw,
                    model,
                    mean,
                    std
                )

                intervals = get_flagged_intervals(results)

            st.session_state["results"] = results
            st.session_state["quality"] = quality
            st.session_state["intervals"] = intervals
            st.session_state["edf_name"] = uploaded_file.name
            st.session_state["raw_info"] = {
                "duration": raw.n_times / SAMPLE_RATE,
                "channels": list(raw.ch_names[:22])
            }

            raw.close()

            st.success("EEG analysis completed.")

        except Exception as error:

            st.error(f"Analysis error: {error}")


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

if "results" in st.session_state:

    results = st.session_state["results"]
    quality = st.session_state["quality"]
    intervals = st.session_state["intervals"]

    st.divider()

    st.header("2. Analysis Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Windows",
            len(results)
        )

    with col2:
        st.metric(
            "Flagged Windows",
            int(results["Flagged"].sum())
        )

    with col3:
        st.metric(
            "Flagged Intervals",
            len(intervals)
        )

    with col4:
        passed = int(
            (quality["Signal Quality Check"] == "Passed").sum()
        )

        st.metric(
            "Quality Checks Passed",
            f"{passed}/{len(quality)}"
        )

    st.caption(
        "A flagged window means the model score met or exceeded "
        "the research threshold. It does not confirm a seizure."
    )

    # --------------------------------------
    # EEG TIMELINE
    # --------------------------------------

    st.header("3. EEG Detection Timeline")

    timeline = results.set_index("Start (seconds)")[
        ["Model Score"]
    ]

    st.line_chart(timeline)

    st.caption(
        f"Research threshold: {THRESHOLD:.3f}"
    )

    # --------------------------------------
    # WINDOW SELECTION
    # --------------------------------------

    st.header("4. Individual EEG Window")

    selected_window = st.slider(
        "Select EEG window",
        min_value=0,
        max_value=len(results) - 1,
        value=0
    )

    selected_result = results.iloc[selected_window]

    st.write(
        f"Window time: "
        f"{selected_result['Start (seconds)']}–"
        f"{selected_result['End (seconds)']} seconds"
    )

    st.metric(
        "Model Output Score",
        f"{selected_result['Model Score'] * 100:.2f}%"
    )

    if selected_result["Flagged"]:

        st.warning("Model-flagged window")

    else:

        st.info("Window not flagged by the model")

    # --------------------------------------
    # INTERVAL TABLE
    # --------------------------------------

    st.header("5. Model-Flagged Intervals")

    if len(intervals) > 0:

        st.dataframe(
            intervals,
            use_container_width=True
        )

    else:

        st.info("No model-flagged intervals found.")

    # --------------------------------------
    # SIGNAL QUALITY
    # --------------------------------------

    st.header("6. Signal Quality Checks")

    st.dataframe(
        quality,
        use_container_width=True
    )

    st.caption(
        "These are basic numerical checks for non-finite "
        "values and nearly flat channels. They are not a "
        "clinical EEG signal-quality assessment."
    )

    # --------------------------------------
    # EEG WAVEFORM
    # --------------------------------------

    st.header("7. EEG Waveform Visualization")

    channel_name = st.selectbox(
        "Select EEG channel",
        options=EXPECTED_CHANNELS
    )

    channel_index = EXPECTED_CHANNELS.index(channel_name)

    window_start = selected_window * WINDOW_SIZE

    # Reopen the uploaded file for the selected waveform.
    if st.button("Display Selected EEG Waveform"):

        try:

            raw = read_edf(uploaded_file)

            signal = raw.get_data(
                picks=[channel_index],
                start=window_start,
                stop=window_start + WINDOW_SIZE
            )[0]

            raw.close()

            waveform = pd.DataFrame({
                "Amplitude (µV)": signal * 1e6
            })

            st.line_chart(waveform)

            st.caption(
                f"Channel: {channel_name} | "
                f"Duration: {WINDOW_SECONDS} seconds | "
                f"Sampling rate: {SAMPLE_RATE} Hz"
            )

        except Exception as error:

            st.error(f"Waveform error: {error}")

    # --------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------

    st.divider()

    st.header("8. Download Analysis Report")

    report = results.merge(
        quality,
        on="Window"
    )

    report_csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download EEG Analysis CSV",
        data=report_csv,
        file_name="NeuroAI_V3_EEG_Report.csv",
        mime="text/csv"
    )

    interval_csv = intervals.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Flagged Intervals CSV",
        data=interval_csv,
        file_name="NeuroAI_Flagged_Intervals.csv",
        mime="text/csv"
    )

    pdf_bytes = build_pdf_report(
        report=report,
        intervals=intervals,
        edf_name=st.session_state.get("edf_name", "uploaded_recording.edf"),
        raw_info=st.session_state.get("raw_info", {})
    )

    st.download_button(
        label="Download Professional PDF Report",
        data=pdf_bytes,
        file_name="NeuroAI_V3_Professional_Report.pdf",
        mime="application/pdf",
        type="primary"
    )

    st.caption(
        "The report contains experimental model outputs, "
        "not medical findings or diagnoses."
    )
