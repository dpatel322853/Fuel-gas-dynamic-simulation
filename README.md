# Fuel Gas Dynamic PSV Screening Tool

A Python + Streamlit application for preliminary dynamic simulation of a fuel gas system during total power failure / blocked outlet scenario.

## Features

- Two-lumped-volume dynamic pressure simulation
- Compressible gas flow through equivalent valve/orifice areas
- Simplified PSV opening and relief flow calculation
- Pressure vs time plot
- PSV relieving rate vs time plot
- Internal gas flow plot
- PSV opening summary
- Input table display
- Simulation data table
- CSV export
- One-click PDF report with:
  - Cover page
  - Input table
  - PSV opening / peak pressure summary
  - Pressure plot
  - PSV relief plot
  - Internal flow plot
  - Assumptions and limitations

## Files

- `app.py` — Streamlit user interface and report generator
- `fuel_gas_dynamic_model.py` — engineering calculation model
- `requirements.txt` — dependencies for local/Streamlit Cloud deployment
- `.streamlit/config.toml` — optional Streamlit theme/configuration

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload all package files to the repository root.
3. Go to Streamlit Community Cloud.
4. Create a new app.
5. Select this repository.
6. Main file path: `app.py`
7. Deploy.

## Engineering Disclaimer

This application is intended for screening and sensitivity studies only. It is not a certified PSV sizing program. Final design shall be verified using approved project basis, company standards, latest applicable codes, vendor-certified capacity, inlet loss checks, backpressure checks and formal process safety review.

## Main Assumptions

- Gas phase only
- Isothermal behaviour
- Constant gas Z-factor
- Two lumped control volumes
- Simplified compressible orifice/valve equations
- Simplified linear PSV lift model
- Fixed PSV backpressure
- No flare header dynamics
- No two-phase flow, condensation, hydrate, or JT cooling effects

## Suggested Validation

For engineering use, calibrate equivalent valve areas against one of the following:

- Vendor valve Cv data
- Operating plant steady-state data
- Aspen HYSYS steady-state model
- Aspen HYSYS Dynamics transient validation
