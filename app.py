import io
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

from fuel_gas_dynamic_model import (
    ATM_KGCM2,
    kgcm2g_to_pa_abs,
    run_simulation,
    get_activation_time,
)

st.set_page_config(page_title="Fuel Gas Dynamic PSV Screening Tool", layout="wide")

APP_TITLE = "Fuel Gas Dynamic Simulation — Total Power Failure / Blocked Outlet"
st.title(APP_TITLE)
st.caption("Pressure build-up, PSV activation timing, relief load and report generation for fuel gas systems.")

st.warning(
    "This tool is for engineering screening and sensitivity studies only. "
    "It is not a certified PSV sizing tool and must not be used as the sole basis for final design."
)

ASSUMPTIONS = [
    "Gas phase only; no liquid carryover or two-phase relief is considered.",
    "Two lumped, perfectly mixed control volumes are used: KOD vapour system and HRSG downstream fuel gas section.",
    "Ideal/pseudo-real gas equation is used with constant compressibility factor Z.",
    "Isothermal behaviour is assumed; temperature is constant during the transient.",
    "Valve and PSV flows are calculated using simplified compressible gas orifice equations.",
    "PSV lift is represented by a linear lift fraction between set pressure and full-lift overpressure.",
    "PSV backpressure is fixed and flare/header dynamics are not modelled.",
    "Valve closure/failure response is represented by simple linear movement to a final open fraction.",
    "No control loop dynamics, actuator air failure delay, solenoid response, acoustic wave propagation, or line-packing discretisation is included.",
]

LIMITATIONS = [
    "Do not use directly for final PSV sizing, flare design, SIS verification, HAZOP closeout, or vendor guarantee cases.",
    "Equivalent valve areas should be calibrated against plant data, vendor Cv data, or Aspen/HYSYS steady-state results.",
    "For final relief evaluation, apply applicable project standards, API 520/521 methods, vendor-certified capacity, inlet-loss and backpressure checks.",
]


def make_input_table(params_display):
    return pd.DataFrame(list(params_display.items()), columns=["Input", "Value"])


def make_summary_df(results, psv1_open_time, psv2_open_time):
    p1 = results["p1_kgcm2g"]
    p2 = results["p2_kgcm2g"]
    psv1_rate = results["mdot_psv1_kg_h"]
    psv2_rate = results["mdot_psv2_kg_h"]
    return pd.DataFrame(
        {
            "Item": [
                "Peak KOD pressure",
                "Peak HRSG downstream pressure",
                "KOD PSV opened",
                "HRSG PSV opened",
                "KOD PSV activation time",
                "HRSG PSV activation time",
                "Max KOD PSV relieving rate",
                "Max HRSG PSV relieving rate",
                "Final KOD pressure",
                "Final HRSG downstream pressure",
            ],
            "Value": [
                f"{np.max(p1):.3f}",
                f"{np.max(p2):.3f}",
                "Yes" if psv1_open_time is not None else "No",
                "Yes" if psv2_open_time is not None else "No",
                "-" if psv1_open_time is None else f"{psv1_open_time:.2f}",
                "-" if psv2_open_time is None else f"{psv2_open_time:.2f}",
                f"{np.max(psv1_rate):.2f}",
                f"{np.max(psv2_rate):.2f}",
                f"{p1[-1]:.3f}",
                f"{p2[-1]:.3f}",
            ],
            "Unit": ["kg/cm²g", "kg/cm²g", "-", "-", "s", "s", "kg/h", "kg/h", "kg/cm²g", "kg/cm²g"],
        }
    )


def make_results_df(results):
    return pd.DataFrame(
        {
            "Time_s": results["time_s"],
            "KOD_Pressure_kgcm2g": results["p1_kgcm2g"],
            "HRSG_Pressure_kgcm2g": results["p2_kgcm2g"],
            "Inlet_Flow_kg_h": results["mdot_in_kg_s"] * 3600.0,
            "KOD_to_HRSG_Flow_kg_h": results["mdot_12_kg_s"] * 3600.0,
            "KOD_PSV_Relief_kg_h": results["mdot_psv1_kg_h"],
            "HRSG_PSV_Relief_kg_h": results["mdot_psv2_kg_h"],
            "KOD_PSV_Lift_fraction": results["psv1_lift_fraction"],
            "HRSG_PSV_Lift_fraction": results["psv2_lift_fraction"],
        }
    )


def pressure_plot(results, psv1_set_g, psv2_set_g):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(results["time_s"], results["p1_kgcm2g"], label="KOD pressure")
    ax.plot(results["time_s"], results["p2_kgcm2g"], label="HRSG downstream pressure")
    ax.axhline(psv1_set_g, linestyle="--", label="KOD PSV set")
    ax.axhline(psv2_set_g, linestyle="--", label="HRSG PSV set")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Pressure, kg/cm²g")
    ax.set_title("Pressure vs Time")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def relief_plot(results):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(results["time_s"], results["mdot_psv1_kg_h"], label="KOD PSV relief rate")
    ax.plot(results["time_s"], results["mdot_psv2_kg_h"], label="HRSG PSV relief rate")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Relieving rate, kg/h")
    ax.set_title("PSV Relieving Rate vs Time")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def flow_plot(results):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(results["time_s"], results["mdot_in_kg_s"] * 3600.0, label="OSBL to KOD")
    ax.plot(results["time_s"], results["mdot_12_kg_s"] * 3600.0, label="KOD to HRSG section")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Flow, kg/h")
    ax.set_title("Internal Gas Flow vs Time")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def add_table_page(pdf, title, df, max_rows=32):
    rows = min(len(df), max_rows)
    fig_h = max(4, 1.0 + 0.35 * (rows + 1))
    fig, ax = plt.subplots(figsize=(11.69, fig_h))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=12)
    table = ax.table(
        cellText=df.head(max_rows).values,
        colLabels=df.columns,
        loc="upper left",
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 0.92],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_bullets_page(pdf, title, bullets):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.text(0.02, 0.96, title, fontsize=16, fontweight="bold", va="top")
    y = 0.88
    for b in bullets:
        ax.text(0.04, y, u"• " + b, fontsize=10, va="top", wrap=True)
        y -= 0.065
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def generate_pdf_report(results, input_df, summary_df, params_display, psv1_set_g, psv2_set_g):
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        # Cover page
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.text(0.5, 0.78, APP_TITLE, ha="center", fontsize=18, fontweight="bold")
        ax.text(0.5, 0.70, "One-click PDF Report", ha="center", fontsize=14)
        ax.text(0.5, 0.63, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ha="center", fontsize=10)
        ax.text(0.08, 0.46, "Engineering Disclaimer", fontsize=13, fontweight="bold")
        ax.text(
            0.08,
            0.40,
            "This report is produced by a simplified screening model. It is not a certified PSV sizing calculation. "
            "Final design shall be verified using approved design basis, vendor data, applicable codes and formal process safety review.",
            fontsize=10,
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        add_table_page(pdf, "PSV Opening / Peak Result Summary", summary_df)
        add_table_page(pdf, "Input Data", input_df, max_rows=45)

        fig1 = pressure_plot(results, psv1_set_g, psv2_set_g)
        pdf.savefig(fig1, bbox_inches="tight")
        plt.close(fig1)

        fig2 = relief_plot(results)
        pdf.savefig(fig2, bbox_inches="tight")
        plt.close(fig2)

        fig3 = flow_plot(results)
        pdf.savefig(fig3, bbox_inches="tight")
        plt.close(fig3)

        add_bullets_page(pdf, "Assumptions", ASSUMPTIONS)
        add_bullets_page(pdf, "Limitations / Not for Final Design", LIMITATIONS)

    buffer.seek(0)
    return buffer.getvalue()


# Sidebar
st.sidebar.header("1. Gas Properties")
temperature_k = st.sidebar.number_input("Gas temperature, K", 200.0, 600.0, 303.15, 1.0)
mw = st.sidebar.number_input("Gas molecular weight, kg/kmol", 2.0, 100.0, 18.0, 0.5)
k = st.sidebar.number_input("Specific heat ratio, k = Cp/Cv", 1.01, 1.67, 1.27, 0.01)
z = st.sidebar.number_input("Compressibility factor, Z", 0.2, 1.5, 1.0, 0.01)

st.sidebar.header("2. Pressures")
p_osbl_g = st.sidebar.number_input("OSBL fuel gas pressure, kg/cm²g", 0.0, 100.0, 20.0, 0.5)
p1_initial_g = st.sidebar.number_input("Initial KOD pressure, kg/cm²g", 0.0, 50.0, 5.5, 0.1)
p2_initial_g = st.sidebar.number_input("Initial HRSG pressure, kg/cm²g", 0.0, 50.0, 3.0, 0.1)
p_back_g = st.sidebar.number_input("PSV backpressure, kg/cm²g", 0.0, 50.0, 0.0, 0.1)

st.sidebar.header("3. Control Volumes")
kod_volume = st.sidebar.number_input("KOD vapour + connected volume, m³", 0.1, 1000.0, 25.0, 1.0)
hrsg_volume = st.sidebar.number_input("HRSG downstream gas volume, m³", 0.1, 1000.0, 10.0, 1.0)

st.sidebar.header("4. Valve Effective Areas")
inlet_area = st.sidebar.number_input("Inlet PCV effective area, m²", 1e-8, 0.1, 2.0e-4, format="%.8f")
hrsg_area = st.sidebar.number_input("HRSG CV effective area, m²", 1e-8, 0.1, 1.0e-4, format="%.8f")
valve_cd = st.sidebar.number_input("Valve discharge coefficient", 0.1, 1.0, 0.75, 0.05)

st.sidebar.header("5. Valve Failure Action")
inlet_closure_time = st.sidebar.number_input("Inlet PCV closure time, s", 0.0, 10000.0, 9999.0, 1.0)
inlet_final_fraction = st.sidebar.slider("Inlet PCV final open fraction", 0.0, 1.0, 1.0, 0.05)
hrsg_closure_time = st.sidebar.number_input("HRSG CV closure time, s", 0.0, 10000.0, 1.0, 1.0)
hrsg_final_fraction = st.sidebar.slider("HRSG CV final open fraction", 0.0, 1.0, 0.0, 0.05)

st.sidebar.header("6. PSV Data")
psv1_set_g = st.sidebar.number_input("KOD PSV set pressure, kg/cm²g", 0.0, 100.0, 8.0, 0.1)
psv2_set_g = st.sidebar.number_input("HRSG PSV set pressure, kg/cm²g", 0.0, 100.0, 4.0, 0.1)
psv1_area = st.sidebar.number_input("KOD PSV effective area, m²", 1e-8, 0.1, 1.0e-4, format="%.8f")
psv2_area = st.sidebar.number_input("HRSG PSV effective area, m²", 1e-8, 0.1, 8.0e-5, format="%.8f")
psv_cd = st.sidebar.number_input("PSV discharge coefficient", 0.1, 1.0, 0.975, 0.005)
psv_overpressure = st.sidebar.number_input("PSV full-lift overpressure fraction", 0.01, 1.0, 0.10, 0.01)

st.sidebar.header("7. Simulation Settings")
simulation_time = st.sidebar.number_input("Simulation time, s", 1.0, 100000.0, 600.0, 10.0)
n_points = st.sidebar.number_input("Number of output points", 100, 10000, 1000, 100)

run_button = st.sidebar.button("Run Simulation", type="primary")

if run_button:
    params = {
        "temperature_k": temperature_k,
        "z": z,
        "mw_kg_per_kmol": mw,
        "k": k,
        "kod_volume_m3": kod_volume,
        "hrsg_volume_m3": hrsg_volume,
        "p_osbl_abs": kgcm2g_to_pa_abs(p_osbl_g),
        "p1_initial_abs": kgcm2g_to_pa_abs(p1_initial_g),
        "p2_initial_abs": kgcm2g_to_pa_abs(p2_initial_g),
        "p_atm_abs": kgcm2g_to_pa_abs(0.0),
        "inlet_valve_area_m2": inlet_area,
        "hrsg_valve_area_m2": hrsg_area,
        "valve_cd": valve_cd,
        "inlet_closure_time_s": inlet_closure_time,
        "inlet_final_fraction": inlet_final_fraction,
        "hrsg_cv_closure_time_s": hrsg_closure_time,
        "hrsg_cv_final_fraction": hrsg_final_fraction,
        "psv1_set_abs": kgcm2g_to_pa_abs(psv1_set_g),
        "psv2_set_abs": kgcm2g_to_pa_abs(psv2_set_g),
        "psv1_area_m2": psv1_area,
        "psv2_area_m2": psv2_area,
        "psv_cd": psv_cd,
        "psv_overpressure_fraction": psv_overpressure,
        "psv_backpressure_abs": kgcm2g_to_pa_abs(p_back_g),
        "simulation_time_s": simulation_time,
        "n_points": int(n_points),
    }

    params_display = {
        "Gas temperature": f"{temperature_k:.2f} K",
        "Molecular weight": f"{mw:.3f} kg/kmol",
        "k = Cp/Cv": f"{k:.3f}",
        "Compressibility factor Z": f"{z:.3f}",
        "OSBL fuel gas pressure": f"{p_osbl_g:.3f} kg/cm²g",
        "Initial KOD pressure": f"{p1_initial_g:.3f} kg/cm²g",
        "Initial HRSG downstream pressure": f"{p2_initial_g:.3f} kg/cm²g",
        "PSV backpressure": f"{p_back_g:.3f} kg/cm²g",
        "KOD vapour + connected volume": f"{kod_volume:.3f} m³",
        "HRSG downstream gas volume": f"{hrsg_volume:.3f} m³",
        "Inlet PCV effective area": f"{inlet_area:.8f} m²",
        "HRSG CV effective area": f"{hrsg_area:.8f} m²",
        "Valve Cd": f"{valve_cd:.3f}",
        "Inlet PCV closure time": f"{inlet_closure_time:.2f} s",
        "Inlet PCV final open fraction": f"{inlet_final_fraction:.3f}",
        "HRSG CV closure time": f"{hrsg_closure_time:.2f} s",
        "HRSG CV final open fraction": f"{hrsg_final_fraction:.3f}",
        "KOD PSV set pressure": f"{psv1_set_g:.3f} kg/cm²g",
        "HRSG PSV set pressure": f"{psv2_set_g:.3f} kg/cm²g",
        "KOD PSV effective area": f"{psv1_area:.8f} m²",
        "HRSG PSV effective area": f"{psv2_area:.8f} m²",
        "PSV Cd": f"{psv_cd:.3f}",
        "PSV full-lift overpressure fraction": f"{psv_overpressure:.3f}",
        "Simulation time": f"{simulation_time:.2f} s",
        "Output points": f"{int(n_points)}",
    }

    try:
        results = run_simulation(params)
        psv1_open_time = get_activation_time(results["time_s"], results["mdot_psv1_kg_s"])
        psv2_open_time = get_activation_time(results["time_s"], results["mdot_psv2_kg_s"])
        input_df = make_input_table(params_display)
        summary_df = make_summary_df(results, psv1_open_time, psv2_open_time)
        results_df = make_results_df(results)

        st.session_state["results"] = results
        st.session_state["summary_df"] = summary_df
        st.session_state["input_df"] = input_df
        st.session_state["results_df"] = results_df
        st.session_state["params_display"] = params_display
        st.session_state["psv1_set_g"] = psv1_set_g
        st.session_state["psv2_set_g"] = psv2_set_g

    except Exception as e:
        st.error(f"Simulation failed: {e}")

if "results" in st.session_state:
    results = st.session_state["results"]
    summary_df = st.session_state["summary_df"]
    input_df = st.session_state["input_df"]
    results_df = st.session_state["results_df"]
    psv1_set_g = st.session_state["psv1_set_g"]
    psv2_set_g = st.session_state["psv2_set_g"]

    st.subheader("Key Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak KOD Pressure", f"{np.max(results['p1_kgcm2g']):.2f} kg/cm²g")
    c2.metric("Peak HRSG Pressure", f"{np.max(results['p2_kgcm2g']):.2f} kg/cm²g")
    psv1_row = summary_df.loc[summary_df["Item"] == "KOD PSV activation time", "Value"].iloc[0]
    psv2_row = summary_df.loc[summary_df["Item"] == "HRSG PSV activation time", "Value"].iloc[0]
    c3.metric("KOD PSV Opens At", psv1_row if psv1_row != "-" else "Did not open")
    c4.metric("HRSG PSV Opens At", psv2_row if psv2_row != "-" else "Did not open")

    st.subheader("PSV Opening Summary")
    st.dataframe(summary_df, use_container_width=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Plots", "Input Table", "Simulation Data", "Assumptions"])

    with tab1:
        st.pyplot(pressure_plot(results, psv1_set_g, psv2_set_g))
        st.pyplot(relief_plot(results))
        st.pyplot(flow_plot(results))

    with tab2:
        st.dataframe(input_df, use_container_width=True)

    with tab3:
        st.dataframe(results_df, use_container_width=True)

    with tab4:
        st.markdown("### Assumptions")
        for a in ASSUMPTIONS:
            st.markdown(f"- {a}")
        st.markdown("### Limitations")
        for l in LIMITATIONS:
            st.markdown(f"- {l}")

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Simulation CSV",
        data=csv_bytes,
        file_name="fuel_gas_dynamic_simulation_results.csv",
        mime="text/csv",
    )

    pdf_bytes = generate_pdf_report(results, input_df, summary_df, st.session_state["params_display"], psv1_set_g, psv2_set_g)
    st.download_button(
        "Download One-Click PDF Report",
        data=pdf_bytes,
        file_name="fuel_gas_dynamic_psv_report.pdf",
        mime="application/pdf",
    )
else:
    st.info("Set inputs in the sidebar and click **Run Simulation**. PDF and CSV download buttons will appear after the run.")
