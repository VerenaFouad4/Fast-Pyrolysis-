import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go


class PyrolysisLCAEngine:
    def __init__(self, eta_thermal=0.65, ef_grid=0.45, f_c=0.75, r_100=0.85):
        self.eta_thermal = eta_thermal
        self.ef_grid = ef_grid
        self.f_c = f_c
        self.r_100 = r_100

    def compute_heat_duties(self, temperature_c, biomass_feed_kg=1000.0):
        cp_biomass = 1.5
        delta_h_pyrolysis = 450.0
        sensible_heat = biomass_feed_kg * cp_biomass * (temperature_c - 25.0) / 3600.0
        reaction_heat = (biomass_feed_kg * delta_h_pyrolysis) / 3600.0
        total_thermal_energy = (sensible_heat + reaction_heat) / self.eta_thermal
        return total_thermal_energy

    def calculate_carbon_footprint(self, row):
        temp = row.get("Temperature (C )", 500.0)
        y_solid = row.get("Biochar Yield (%)", 30.0) / 100.0
        feedstock_mass = 1000.0

        heat_duty_kwh = self.compute_heat_duties(temp, feedstock_mass)
        utility_emissions = heat_duty_kwh * self.ef_grid

        biochar_mass = feedstock_mass * y_solid
        char_carbon = biochar_mass * self.f_c
        stable_carbon_kg = char_carbon * self.r_100
        carbon_storage_offset = stable_carbon_kg * (44.0 / 12.0)

        net_carbon_index = (utility_emissions - carbon_storage_offset) / (feedstock_mass / 1000.0)

        return pd.Series({
            "Utility_Emissions_kgCO2": utility_emissions,
            "Soil_Carbon_Storage_Offset_kgCO2": carbon_storage_offset,
            "Net_Carbon_Index_kgCO2_per_ton": net_carbon_index,
        })


class PyrolysisEconomicsModel:
    def __init__(
        self,
        feed_rate_tph=2.0,
        operating_hours_per_year=8000.0,
        eur_to_usd=1.08,
        biomass_cost_usd_per_t=80.0,
        opex_other_usd_per_t_feed=45.0,
        bio_oil_price_usd_per_t=550.0,
        biochar_price_usd_per_t=2060.0,
        h_factor=0.20,
    ):
        self.feed_rate_tph = max(float(feed_rate_tph), 1e-6)
        self.operating_hours_per_year = max(float(operating_hours_per_year), 0.0)
        self.eur_to_usd = max(float(eur_to_usd), 1e-6)
        self.biomass_cost_usd_per_t = float(biomass_cost_usd_per_t)
        self.opex_other_usd_per_t_feed = float(opex_other_usd_per_t_feed)
        self.bio_oil_price_usd_per_t = float(bio_oil_price_usd_per_t)
        self.biochar_price_usd_per_t = float(biochar_price_usd_per_t)
        self.h_factor = float(h_factor)

    def calculate_capex_usd(self):
        capex_million_eur = 6.98 * (self.feed_rate_tph ** 0.67)
        return capex_million_eur * 1e6 * self.eur_to_usd

    def calculate_reference_bio_oil_unit_cost_usd(self, bio_oil_yield_pct):
        y_frac = max(float(bio_oil_yield_pct) / 100.0, 1e-4)
        b_eur = self.biomass_cost_usd_per_t / self.eur_to_usd
        unit_cost_eur_per_t_oil = (
            1.1 * (b_eur + (self.h_factor * 16.935 * (self.feed_rate_tph ** -0.33))) / y_frac
        )
        return unit_cost_eur_per_t_oil * self.eur_to_usd

    def calculate_economics(self, biochar_yield_pct, bio_oil_yield_pct):
        annual_feed_t = self.feed_rate_tph * self.operating_hours_per_year
        annual_bio_oil_t = annual_feed_t * (max(float(bio_oil_yield_pct), 0.0) / 100.0)
        annual_biochar_t = annual_feed_t * (max(float(biochar_yield_pct), 0.0) / 100.0)

        capex_usd = self.calculate_capex_usd()

        feedstock_cost_usd = annual_feed_t * self.biomass_cost_usd_per_t
        other_opex_usd = annual_feed_t * self.opex_other_usd_per_t_feed
        total_annual_opex_usd = feedstock_cost_usd + other_opex_usd

        bio_oil_revenue_usd = annual_bio_oil_t * self.bio_oil_price_usd_per_t
        biochar_revenue_usd = annual_biochar_t * self.biochar_price_usd_per_t
        total_annual_revenue_usd = bio_oil_revenue_usd + biochar_revenue_usd

        annual_net_profit_usd = total_annual_revenue_usd - total_annual_opex_usd
        ref_oil_cost_per_t_usd = self.calculate_reference_bio_oil_unit_cost_usd(bio_oil_yield_pct)
        payback_years = (capex_usd / annual_net_profit_usd) if annual_net_profit_usd > 0 else float("inf")

        return {
            "annual_feed_t": annual_feed_t,
            "annual_bio_oil_t": annual_bio_oil_t,
            "annual_biochar_t": annual_biochar_t,
            "capex_usd": capex_usd,
            "feedstock_cost_usd": feedstock_cost_usd,
            "other_opex_usd": other_opex_usd,
            "total_annual_opex_usd": total_annual_opex_usd,
            "bio_oil_revenue_usd": bio_oil_revenue_usd,
            "biochar_revenue_usd": biochar_revenue_usd,
            "total_annual_revenue_usd": total_annual_revenue_usd,
            "annual_net_profit_usd": annual_net_profit_usd,
            "ref_oil_cost_per_t_usd": ref_oil_cost_per_t_usd,
            "payback_years": payback_years,
        }


st.set_page_config(
    page_title="Pyrolysis Yield & LCA Decision Support System",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def load_models():
    bundle = joblib.load("model.pkl")
    return bundle["model_char"], bundle["model_oil"], bundle["best_algorithm"]


model_char, model_oil, best_algo = load_models()

st.title("⚡ Fast Pyrolysis Yield & Net Carbon LCA Dashboard")
st.markdown("---")

st.sidebar.header("Process Operating & Feedstock Inputs")

with st.sidebar.expander("Operating Conditions", expanded=True):
    temp = st.number_input("Final Temperature (C)", min_value=200.0, max_value=1000.0, value=550.0, step=10.0)
    heating_rate = st.number_input("Heating Rate (C/min)", min_value=1.0, max_value=500.0, value=10.0, step=1.0)
    particle_size = st.number_input("Particle Size (mm)", min_value=0.01, max_value=50.0, value=1.0, step=0.1)

with st.sidebar.expander("Ultimate Analysis (%)", expanded=True):
    carbon = st.number_input("Carbon (C %)", min_value=0.0, max_value=100.0, value=45.0, step=0.5)
    hydrogen = st.number_input("Hydrogen (H %)", min_value=0.0, max_value=100.0, value=6.0, step=0.1)
    nitrogen = st.number_input("Nitrogen (N %)", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
    oxygen = max(0.0, 100.0 - carbon - hydrogen - nitrogen)
    st.info(f"Auto-calculated Oxygen (O): {oxygen:.2f}%")

with st.sidebar.expander("Proximate Analysis (%)", expanded=True):
    moisture = st.number_input("Moisture (M %)", min_value=0.0, max_value=100.0, value=15.76, step=0.1)
    ash = st.number_input("Ash (%)", min_value=0.0, max_value=100.0, value=3.34, step=0.1)
    vm = st.number_input("Volatile Matter (VM %)", min_value=0.0, max_value=100.0, value=67.4, step=0.5)
    fc = max(0.0, 100.0 - moisture - ash - vm)
    st.info(f"Auto-calculated Fixed Carbon (FC): {fc:.2f}%")

with st.sidebar.expander("Cost & Market Prices (USD)", expanded=True):
    bio_oil_price = st.number_input("Bio-Oil Price (USD / t)", min_value=0.0, max_value=10000.0, value=550.0, step=25.0)
    biochar_price = st.number_input("Biochar Price (USD / t)", min_value=0.0, max_value=10000.0, value=2060.0, step=50.0)
    feed_rate_tph = st.number_input("Feed Rate (dry t/h)", min_value=0.1, max_value=200.0, value=2.0, step=0.5)
    op_hours = st.number_input("Operating Hours / Year", min_value=100.0, max_value=8760.0, value=8000.0, step=100.0)
    biomass_cost = st.number_input("Biomass Cost (USD / dry t)", min_value=0.0, max_value=2000.0, value=80.0, step=5.0)
    other_opex = st.number_input("Other OPEX (USD / t feed)", min_value=0.0, max_value=1000.0, value=45.0, step=5.0)
    h_factor = st.number_input("Capital Charge Factor (H)", min_value=0.01, max_value=2.0, value=0.20, step=0.01)
    eur_to_usd = st.number_input("EUR to USD Rate", min_value=0.5, max_value=2.5, value=1.08, step=0.01)

st.sidebar.markdown("---")
with st.sidebar.expander("Advanced LCA Settings"):
    eta_thermal = st.number_input("Thermal Efficiency (eta_thermal)", min_value=0.1, max_value=1.0, value=0.65, step=0.05)
    ef_grid = st.number_input("Grid Emission Factor (EF_grid kg CO2/kWh)", min_value=0.01, max_value=2.0, value=0.45, step=0.05)
    f_c = st.number_input("Fixed Carbon Fraction (f_c)", min_value=0.1, max_value=1.0, value=0.75, step=0.05)
    r_100 = st.number_input("Biochar Stability Factor (R100)", min_value=0.1, max_value=1.0, value=0.85, step=0.05)

input_data = pd.DataFrame([{
    "Carbon": carbon,
    "Hydrogen": hydrogen,
    "Nitrogen": nitrogen,
    "Oxygen": oxygen,
    "Temperature (C )": temp,
    "Heating Rate (C/min)": heating_rate,
    "Moisture (%)": moisture,
    "VM": vm,
    "Ash": ash,
    "FC": fc,
    "Particle Size (mm)": particle_size,
}])

raw_solid = model_char.predict(input_data)[0]
raw_liquid = model_oil.predict(input_data)[0]

pred_solid = float(np.clip(raw_solid, 0.0, 100.0))
pred_liquid = float(np.clip(raw_liquid, 0.0, 100.0))
if pred_solid + pred_liquid > 100.0:
    total_sum = pred_solid + pred_liquid
    pred_solid = (pred_solid / total_sum) * 100.0
    pred_liquid = (pred_liquid / total_sum) * 100.0

pred_gas_losses = max(0.0, 100.0 - (pred_solid + pred_liquid))

lca_engine = PyrolysisLCAEngine(eta_thermal=eta_thermal, ef_grid=ef_grid, f_c=f_c, r_100=r_100)
simulated_row = {
    "Temperature (C )": temp,
    "Biochar Yield (%)": pred_solid,
    "Bio Oil Yield (%)": pred_liquid,
    "Carbon": carbon,
}
lca_results = lca_engine.calculate_carbon_footprint(simulated_row)

econ_model = PyrolysisEconomicsModel(
    feed_rate_tph=feed_rate_tph,
    operating_hours_per_year=op_hours,
    eur_to_usd=eur_to_usd,
    biomass_cost_usd_per_t=biomass_cost,
    opex_other_usd_per_t_feed=other_opex,
    bio_oil_price_usd_per_t=bio_oil_price,
    biochar_price_usd_per_t=biochar_price,
    h_factor=h_factor,
)
econ_results = econ_model.calculate_economics(pred_solid, pred_liquid)

st.subheader("Predicted Yield Performance & Mass Balance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted Biochar (Solid)", f"{pred_solid:.2f}%")
col2.metric("Predicted Bio-Oil (Liquid)", f"{pred_liquid:.2f}%")
col3.metric("Derived Gas + Losses", f"{pred_gas_losses:.2f}%")
col4.metric("Net Carbon Index", f"{lca_results['Net_Carbon_Index_kgCO2_per_ton']:.1f} kg CO2-eq/t")

st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("### 3-Slice Mass Balance Donut Chart")
    fig_donut = go.Figure(data=[go.Pie(
        labels=["Biochar (Solid)", "Bio-Oil (Liquid)", "Gas + Losses"],
        values=[pred_solid, pred_liquid, pred_gas_losses],
        hole=0.5,
        marker_colors=["#2b580c", "#e67e22", "#95a5a6"],
    )])
    fig_donut.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
    st.plotly_chart(fig_donut, use_container_width=True)

with col_right:
    st.markdown("### LCA Waterfall / Emissions vs Sequestration")
    emissions = lca_results["Utility_Emissions_kgCO2"]
    sequestration = -lca_results["Soil_Carbon_Storage_Offset_kgCO2"]
    net_total = lca_results["Net_Carbon_Index_kgCO2_per_ton"]

    fig_waterfall = go.Figure(go.Waterfall(
        name="Carbon Balance",
        orientation="v",
        measure=["relative", "relative", "total"],
        x=["Process Emissions", "Soil Carbon Offset", "Net Carbon Footprint"],
        y=[emissions, sequestration, net_total],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
    ))
    fig_waterfall.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
    st.plotly_chart(fig_waterfall, use_container_width=True)

st.markdown("---")
st.subheader("Cost, Revenue & Profit Analysis (USD)")
e1, e2, e3, e4 = st.columns(4)
e1.metric("Total CAPEX", f"${econ_results.get('capex_usd', 0.0)/1e6:.2f} M")
e2.metric("Annual OPEX (Cost)", f"${econ_results.get('total_annual_opex_usd', 0.0)/1e6:.2f} M/yr")
e3.metric("Annual Revenue", f"${econ_results.get('total_annual_revenue_usd', 0.0)/1e6:.2f} M/yr")
pb_val = econ_results.get("payback_years", float("inf"))
pb_str = f"{pb_val:.2f} yrs" if pb_val != float("inf") else "N/A"
profit_val = econ_results.get("annual_net_profit_usd", 0.0)
e4.metric("Annual Net Profit", f"${profit_val/1e6:.2f} M/yr", delta=f"Payback: {pb_str}")

ec1, ec2, ec3 = st.columns(3)
ec1.metric("Bio-Oil Revenue / yr", f"${econ_results.get('bio_oil_revenue_usd', 0.0)/1e6:.2f} M")
ec2.metric("Biochar Revenue / yr", f"${econ_results.get('biochar_revenue_usd', 0.0)/1e6:.2f} M")
ec3.metric("Ref. Bio-Oil Unit Cost", f"${econ_results.get('ref_oil_cost_per_t_usd', 0.0):.1f} / t")

fig_econ = go.Figure(data=[
    go.Bar(
        x=["Annual OPEX", "Bio-Oil Revenue", "Biochar Revenue", "Net Profit"],
        y=[
            econ_results.get("total_annual_opex_usd", 0.0) / 1e6,
            econ_results.get("bio_oil_revenue_usd", 0.0) / 1e6,
            econ_results.get("biochar_revenue_usd", 0.0) / 1e6,
            profit_val / 1e6,
        ],
        marker_color=["#c0392b", "#e67e22", "#2b580c", "#2980b9"],
    )
])
fig_econ.update_layout(title="Annual Cost, Product Revenues & Net Profit (Million USD)", height=330, margin=dict(t=40, b=20, l=20, r=20))
st.plotly_chart(fig_econ, use_container_width=True)

st.markdown("---")
st.success(f"Model architecture loaded successfully: {best_algo} (Independent Dual-Model Pipeline)")
