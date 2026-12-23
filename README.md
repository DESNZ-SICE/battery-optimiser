# Battery optimiser

Works out the cheapest way to run a battery, with or without solar, against a time-varying electricity price. The script sees the whole period in advance (perfect foresight) and optimises it in one go, as a linear programme solved with HiGHS through Pyomo.

## Setup

```
pip install pandas numpy matplotlib pyomo highspy
```

## Inputs

Everything goes on the same time steps (half-hourly by default):

- **Import price** (p/kWh): a tariff CSV with no header and the price in the fifth column. This is the Octopus energy-stats layout: `date, time, code, zone, price`. Rows are filtered to `year`. This could be adjusted to other tariffs or data.
- **Demand** (kWh per step): a CSV with a `demand_column`.
- **Solar** (optional): a CSV of generation in kWh per step, scaled by `pv_scale`. Set `pv_profile`:
  - `"dc"`: panel output before any inverter, e.g. a modelled profile. With AC coupling it is clipped at `pv_inverter_kw`. Set that to the real inverter rating, which is usually below the array's kWp.
  - `"ac"`: inverter output, e.g. a generation meter. Inverter losses and clipping are already in it, so they aren't applied again. With DC coupling it is converted back to panel output (divided by `inverter_eff`), and any clipping by the original inverter stays.
- **Export price** (optional): a flat `export_price_p`, or replace `export_price` with a series.



## What it models

- **Battery:** usable capacity `battery_kwh`; an inverter of `inverter_kw` that carries both charging and discharging; charge and discharge efficiencies. It starts empty.
- **Simultaneous charge and discharge:** blocked by binaries in negative-price steps, which would otherwise make it worth wasting energy.
- **Solar coupling:**
  - `coupling="dc"`: the panels share the battery's inverter (a hybrid inverter). Solar can charge the battery directly, and the inverter rating limits battery and solar output together.
  - `coupling="ac"`: the panels have their own inverter (`pv_inverter_kw`). The battery charges from surplus solar through its own inverter, like grid power.
- **Export:** off by default. With `allow_export=True`, solar beyond the demand is exported. `battery_export=True` lets the battery export too. On a flat export price it will then buy cheap grid power to sell.
- **Curtailment:** solar that can't be used, stored or exported is curtailed.

## Outputs

The script prints:

- the optimised cost;
- the cost on the same tariff with no battery or solar;
- the cost at a flat rate;
- how much the battery discharged and how many cycles that is;
- where the solar went, when there is solar.

It also plots one week of charging, discharging, state of charge, demand, solar and price.

## Limitations

- **Perfect foresight**, so the savings are an upper bound on what a real controller would achieve.
- **Steady power within each time step.** Short spikes in demand above the inverter rating aren't modelled, so with a small inverter the battery's output is overstated.
- **No battery degradation, standby losses or standing charges.**
