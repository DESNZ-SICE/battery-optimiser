#%%
"""Least-cost operation of a battery, with optional solar, against a time-varying import price.

Perfect foresight: the whole period is optimised at once (a linear programme, with a few binaries to stop
simultaneous charging and discharging when the price is negative). Solved with HiGHS through Pyomo
(pip install pyomo highspy).

Inputs, all on the same time steps (half-hourly by default):
  - import price (p/kWh), from a tariff CSV
  - demand (kWh per step), from a CSV
  - optionally a solar generation profile (kWh per step, panel DC output or inverter AC output) and an
    export price (p/kWh)
Energies are kWh per time step; prices p/kWh; costs are printed in £.
"""
import pandas as pd
import numpy as np
import pyomo.environ as pyo
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- settings
tariff_file="your/tariff/file/here.csv"      # no header: date, time, -, -, price (p/kWh)
demand_file="your/demand/file/here.csv"
demand_column="avg_kwh"                      # kWh per time step
year=2023                                    # tariff rows to keep

dt_h=0.5                # length of a time step (hours)
battery_kwh=5           # usable capacity
inverter_kw=0.8         # battery inverter rating (AC), for charging and discharging
charge_eff=0.95         # AC in to stored energy
discharge_eff=0.95      # stored energy to AC out
flat_rate_p=27          # a flat import price to compare against (p/kWh)

# Solar: a generation profile, taken as given (no solar simulation here), in kWh per time step, same length
# and timing as the demand. Whatever can't be used, stored or exported is curtailed.
# coupling="dc": the panels share the battery's inverter (a hybrid inverter). Solar charges the battery
#   directly (pv_to_battery_eff) or goes through that inverter (inverter_eff), and inverter_kw covers
#   battery and solar output together.
# coupling="ac": the panels have their own inverter (pv_inverter_kw), e.g. existing solar with a battery
#   added. Solar output is not limited by the battery's inverter, and the battery charges from any
#   surplus on the AC side through its own inverter (charge_eff), like grid power.
# pv_profile="dc": panel output before any inverter (e.g. a modelled profile). With coupling="ac" it then
#   goes through a solar inverter of pv_inverter_kw, which clips it: set that to the real rating, as
#   inverters are usually smaller than the array's kWp.
# pv_profile="ac": the inverter's output (e.g. a generation meter), already net of inverter losses and
#   clipping, so pv_inverter_kw and the solar inverter_eff are not applied again with coupling="ac". With
#   coupling="dc" it is turned back into panel output (divided by inverter_eff); any clipping by the
#   original inverter stays in it.
pv_file=None            # None = no solar
pv_column="pv_kwh"      # kWh per time step
pv_profile="dc"         # "dc" (panel output) or "ac" (inverter output)
pv_scale=1.0            # e.g. 4.0 to turn a per-kWp profile into a 4 kWp array
coupling="dc"           # "dc" or "ac"
inverter_eff=0.96       # solar DC to AC (through the battery's inverter if "dc", the solar inverter if "ac")
pv_to_battery_eff=0.98  # solar into the battery on the DC side ("dc" only)
pv_inverter_kw=3.68     # solar inverter AC rating (coupling "ac" with a "dc" profile only; 3.68 kW is the UK
                        # G98 single-phase limit)

# Export: set allow_export=True and give an export price per time step (p/kWh) to let solar (and, if
# battery_export=True, battery) output beyond the demand go to the grid. With battery export on and a
# flat export price, the battery will buy cheap grid power to sell; many export tariffs pay for solar only.
allow_export=False
battery_export=False
export_price_p=0.0      # a flat export price here; replace export_price below with a series if needed

# ---------------------------------------------------------------- data
tariff_data=pd.read_csv(tariff_file, header=None, names=["date","time","c","zone","price (p)"])
tariff_data["date"]=pd.to_datetime(tariff_data["date"])
tariff_data_subset=tariff_data[tariff_data["date"].dt.year == year].copy()
demand_data=pd.read_csv(demand_file)

#%%
import_price=tariff_data_subset["price (p)"].to_numpy(dtype=float)
demand=demand_data[demand_column].to_numpy(dtype=float)
n_steps=len(demand)
assert len(import_price)==n_steps, "price and demand must have the same number of time steps"
inverter_kwh=inverter_kw*dt_h       # most energy the battery inverter can pass in one time step

if pv_file is None:
    pv=np.zeros(n_steps)
else:
    pv=pd.read_csv(pv_file)[pv_column].to_numpy(dtype=float)*pv_scale
assert len(pv)==n_steps
assert coupling in ("dc", "ac") and pv_profile in ("dc", "ac")
if pv_profile == "ac" and coupling == "dc":
    pv = pv/inverter_eff                # back to panel (DC) output
# efficiency from model.pv (as loaded, or converted above) to AC: 1 for an AC profile on its own inverter
pv_ac_eff = 1.0 if (coupling == "ac" and pv_profile == "ac") else inverter_eff
export_price=np.full(n_steps, export_price_p)
assert len(export_price)==n_steps


# %% ---------------------------------------------------------------- model
model = pyo.ConcreteModel()
model.T = range(n_steps)

model.import_price=pyo.Param(model.T, initialize=dict(enumerate(import_price)), within=pyo.Reals)
model.export_price=pyo.Param(model.T, initialize=dict(enumerate(export_price)), within=pyo.Reals)
model.demand=pyo.Param(model.T, initialize=dict(enumerate(demand)), within=pyo.Reals)
model.pv=pyo.Param(model.T, initialize=dict(enumerate(pv)))

zero = {t: 0.0 for t in model.T}
model.soc=pyo.Var(model.T, initialize=zero, bounds=(0, battery_kwh))              # stored energy, end of step
model.charge=pyo.Var(model.T, initialize=zero, bounds=(0, inverter_kwh))          # AC into the battery
model.discharge=pyo.Var(model.T, initialize=zero, bounds=(0, inverter_kwh))       # AC out of the battery
model.grid_import=pyo.Var(model.T, initialize=zero, within=pyo.NonNegativeReals)
# pv_to_ac: solar sent to the AC side (in the units of pv), through the battery's inverter ("dc") or its
#   own ("ac"); its AC output pv_ac_eff * pv_to_ac meets demand, is exported, or (if "ac") charges the battery.
# pv_to_battery: solar into the battery on the DC side ("dc" only; fixed at 0 for "ac").
model.pv_to_ac=pyo.Var(model.T, initialize=zero, bounds=lambda model, t: (0, pv[t]))
model.pv_to_battery=pyo.Var(model.T, initialize=zero, bounds=lambda model, t: (0, pv[t] if coupling == "dc" else 0))
# export, split by source
model.export_pv=pyo.Var(model.T, initialize=zero, bounds=(0, None if allow_export else 0))
model.export_battery=pyo.Var(model.T, initialize=zero, bounds=(0, None if allow_export and battery_export else 0))
model.grid_export=pyo.Expression(model.T, rule=lambda model, t: model.export_pv[t] + model.export_battery[t])

# no simultaneous charging and discharging when the import price is negative (otherwise the LP would
# waste energy through the round-trip losses to be paid for importing)
neg = [t for t in model.T if import_price[t] <= 0]
model.T_neg=pyo.Set(initialize=neg)
model.is_charging=pyo.Var(model.T_neg, within=pyo.Binary)
model.no_simultaneous_charge=pyo.Constraint(model.T_neg, rule=lambda model, t:
    model.charge[t] <= inverter_kwh * model.is_charging[t])
model.no_simultaneous_discharge=pyo.Constraint(model.T_neg, rule=lambda model, t:
    model.discharge[t] <= inverter_kwh * (1 - model.is_charging[t]))

# grid import - export = demand + battery charging - battery output - solar AC output
model.balance=pyo.Constraint(model.T, rule=lambda model, t:
    model.grid_import[t] - model.grid_export[t]
    == model.demand[t] + model.charge[t] - model.discharge[t] - pv_ac_eff*model.pv_to_ac[t])

# exports come from solar or battery output, not straight from the grid
model.export_pv_limit=pyo.Constraint(model.T, rule=lambda model, t: model.export_pv[t] <= pv_ac_eff*model.pv_to_ac[t])
model.export_battery_limit=pyo.Constraint(model.T, rule=lambda model, t: model.export_battery[t] <= model.discharge[t])

if coupling == "dc":
    # one inverter carries battery charging, battery output and solar output
    model.inverter_limit=pyo.Constraint(model.T, rule=lambda model, t:
        model.charge[t] + model.discharge[t] + pv_ac_eff*model.pv_to_ac[t] <= inverter_kwh)
else:
    # the battery's inverter carries its charging (from grid or solar surplus) and output;
    # the solar has its own inverter, which clips a DC profile (an AC profile is already clipped)
    model.inverter_limit=pyo.Constraint(model.T, rule=lambda model, t:
        model.charge[t] + model.discharge[t] <= inverter_kwh)
    if pv_profile == "dc":
        model.pv_inverter_limit=pyo.Constraint(model.T, rule=lambda model, t:
            pv_ac_eff*model.pv_to_ac[t] <= pv_inverter_kw*dt_h)

model.soc_balance=pyo.Constraint(model.T, rule=lambda model, t:
    model.soc[t] == (0 if t == 0 else model.soc[t-1])
                    + charge_eff*model.charge[t] + pv_to_battery_eff*model.pv_to_battery[t]
                    - model.discharge[t]/discharge_eff)

# solar goes to AC or into the battery; the rest is curtailed
model.pv_split=pyo.Constraint(model.T, rule=lambda model, t: model.pv_to_ac[t] + model.pv_to_battery[t] <= model.pv[t])

model.cost=pyo.Objective(
    expr=sum(model.grid_import[t]*model.import_price[t] - model.grid_export[t]*model.export_price[t]
             for t in model.T), sense=pyo.minimize)

res=pyo.SolverFactory("appsi_highs").solve(model)

#%% ---------------------------------------------------------------- results
T = list(model.T)
val = lambda v: np.array([pyo.value(v[t]) for t in T])
charge, discharge, soc = val(model.charge), val(model.discharge), val(model.soc)
pv_ac=val(model.pv_to_ac)*pv_ac_eff                  # solar delivered on the AC side (kWh)
pv_export=val(model.export_pv)
exported=pv_export+val(model.export_battery)
if coupling == "dc":
    pv_to_demand=pv_ac-pv_export                     # AC kWh from solar to the demand
    pv_stored=val(model.pv_to_battery)               # DC kWh into the battery
else:
    # AC side: solar meets the demand first; whatever is left and not exported charges the battery
    pv_to_demand=np.minimum(demand, pv_ac-pv_export)
    pv_stored=pv_ac-pv_export-pv_to_demand           # AC kWh into the battery's inverter
curtailed=pv-val(model.pv_to_ac)-val(model.pv_to_battery)

print(f"Demand {demand.sum():.0f} kWh; battery discharged {discharge.sum():.0f} kWh "
      f"({100*discharge.sum()/demand.sum():.0f}% of demand), {discharge.sum()/battery_kwh:.0f} full cycles")
print(f"Optimised cost: £{pyo.value(model.cost)/100:.2f}")
print(f"Same tariff, no battery or solar: £{float(demand @ import_price)/100:.2f}")
print(f"Flat rate {flat_rate_p}p, no battery or solar: £{demand.sum()*flat_rate_p/100:.2f}")
if pv.sum()>0:
    pv_side = "AC" if pv_ac_eff == 1.0 else "DC"
    print(f"Solar ({coupling}-coupled) generated {pv.sum():.0f} kWh {pv_side}: {pv_to_demand.sum():.0f} to the demand, "
          f"{pv_stored.sum():.0f} into the battery, {pv_export.sum():.0f} exported, {curtailed.sum():.0f} curtailed")
if allow_export:
    print(f"Exported {exported.sum():.0f} kWh in all, earning £{float(exported @ export_price)/100:.2f}")

#%% ---------------------------------------------------------------- plot one week

res_df = pd.DataFrame({
    "charge_kW":    charge / dt_h,
    "discharge_kW": discharge / dt_h,
    "soc_kWh":      soc,
    "price_p":      import_price,
    "demand_kW":    demand / dt_h,
    "pv_kW":        pv / dt_h,
}, index=pd.date_range(f"{year}-01-01", periods=n_steps, freq=pd.Timedelta(hours=dt_h)))

plot_from = pd.Timestamp(f"{year}-01-09")
wk = res_df.loc[plot_from:plot_from + pd.Timedelta(days=7) - pd.Timedelta(hours=dt_h)]
w = pd.Timedelta(hours=dt_h) * 0.9  # bar width

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

# Top: charge (+) / discharge (-) bars, demand line, state of charge on the right axis
ax1.bar(wk.index, wk["charge_kW"], width=w, color="tab:green", label="Charge")
ax1.bar(wk.index, -wk["discharge_kW"], width=w, color="tab:red", label="Discharge")
ax1.plot(wk.index, wk["demand_kW"], color="k", lw=1, label="Demand")
if pv.sum()>0:
    ax1.plot(wk.index, wk["pv_kW"], color="tab:orange", lw=1, label="Solar generated")
ax1.axhline(0, color="grey", lw=0.5)
ax1.set_ylabel("Power (kW)")

ax1b = ax1.twinx()
ax1b.plot(wk.index, wk["soc_kWh"], color="tab:blue", lw=1.5, label="State of charge")
ax1b.set_ylabel("State of charge (kWh)")
ax1b.set_ylim(0, battery_kwh * 1.05)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1b.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=5, frameon=False)

# Bottom: price
ax2.step(wk.index, wk["price_p"], where="post", color="tab:purple")
ax2.axhline(0, color="grey", lw=0.5)
ax2.set_ylabel("Import price (p/kWh)")

fig.tight_layout()
plt.show()

# %%
