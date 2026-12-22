import numpy as np
import pandas as pd
import pypsa

excel_file = "Data/Data_File_Year.xlsx"


def crf(lifetime: float, discount_rate: float) -> float:
    r = discount_rate
    n = lifetime
    return (r * (1 + r) ** n) / ((1 + r) ** n - 1)


def generator_capital_cost(
    overnight_cost_per_mw: float,
    lifetime: float = 40,
    discount_rate: float = 0.085,
) -> float:
    return overnight_cost_per_mw * crf(lifetime, discount_rate)


def load_data(file_path: str = excel_file) -> dict[str, pd.DataFrame]:
    """Read all Excel sheets into a dictionary with clean lowercase keys."""
    raw = pd.read_excel(file_path, sheet_name=None)
    return {
        sheet.replace(" ", "_").replace("-", "_").lower(): df
        for sheet, df in raw.items()
    }


def Network_Base(
    IEX: float | np.ndarray | pd.Series,
    Cost_Scale: float,
    Hydro_Cost_per_MW: float,
    line_transformer_cost: dict,
    p_max_pu: np.ndarray | pd.Series | pd.DataFrame | None = None,
    load_growth_factor: float = 1.0,
    max_circuits: int = 6,
    file_path: str = excel_file,
) -> pypsa.Network:
    """
    Build and configure a PyPSA network with hydro/line/transformer annualized costs,
    expansion limits, fixed dispatch (p_set), load growth, and interconnection slack.
    """
    data = load_data(file_path)

    snapshots = data["snapshots"]
    buses = data["buses"].set_index("name")
    line_types = data["line_types"].set_index("name")
    lines = data["lines"].set_index("name")
    generators = data["generators"].set_index("name")
    transformers = data["transformers"].set_index("name")
    loads = data["loads"].set_index("name")
    carriers = data["carriers"]

    n = pypsa.Network(name="Eastern Interconnection")
    n.set_snapshots(snapshots["Snapshot"])
    n_snaps = len(n.snapshots)

    # 1. Snapshot weightings
    n.snapshot_weightings[["objective", "generators", "stores"]] = 1.0

    # 2. Carriers (deduplicated, added first)
    extra_carriers = [
        "Internal Load",
        "Khimti Interconnection",
        "Dhalkebar Interconnection",
        "Purnea Export",
        "Purnea Grid",
    ]
    all_carriers = list(dict.fromkeys(list(carriers["name"]) + extra_carriers))
    n.add("Carrier", all_carriers)

    # 3. Buses (vectorized)
    n.add(
        "Bus",
        buses.index,
        v_nom=buses["v_nom"],
        x=buses["x"],
        y=buses["y"],
    )

    # 4. LineTypes & Lines (vectorized)
    n.add(
        "LineType",
        line_types.index,
        f_nom=line_types["f_nom"],
        r_per_length=line_types["r_per_length"],
        x_per_length=line_types["x_per_length"],
        c_per_length=line_types["c_per_length"],
        i_nom=line_types["i_nom"],
        mounting=line_types["mounting"],
        cross_section=line_types["cross_section"],
        references=line_types["description"],
    )

    v_nom_bus0 = buses.loc[lines["bus0"], "v_nom"].to_numpy()
    i_nom_line = line_types.loc[lines["type"], "i_nom"].to_numpy()
    s_nom_lines = lines["num_parallel"].to_numpy() * np.sqrt(3) * i_nom_line * v_nom_bus0

    n.add(
        "Line",
        lines.index,
        bus0=lines["bus0"],
        bus1=lines["bus1"],
        length=lines["length"],
        type=lines["type"],
        carrier=lines["carrier"],
        num_parallel=lines["num_parallel"],
        s_nom=s_nom_lines,
        s_nom_extendable=False,
    )

    # 5. Transformers (vectorized)
    n.add(
        "Transformer",
        transformers.index,
        bus0=transformers["bus0"],
        bus1=transformers["bus1"],
        x=transformers["x"],
        r=transformers["r"],
        s_nom=transformers["s_nom"],
        s_nom_extendable=False,
    )

    # 6. Generators from Excel (fixed dispatch via p_set)
    n.add(
        "Generator",
        generators.index,
        bus=generators["bus"],
        p_nom=generators["p_nom"],
        marginal_cost=generators["marginal_cost"],
        carrier=generators["carrier"],
        lat=generators["x"],
        lon=generators["y"],
    )

    if p_max_pu is None:
        excel_pu = (
            data["p_max_pu"]
            .set_index("Snapshot")
            .reindex(n.snapshots)["mean"]
            .to_numpy(dtype=float)
        )
        pu_matrix = np.tile(excel_pu[:, None], (1, len(generators)))
    elif isinstance(p_max_pu, pd.DataFrame):
        aligned_df = (
            p_max_pu.reindex(n.snapshots)
            if len(p_max_pu.index) == n_snaps
            else p_max_pu
        )
        if set(generators.index).issubset(aligned_df.columns):
            pu_matrix = aligned_df[generators.index].to_numpy(dtype=float)
        else:
            pu_matrix = aligned_df.to_numpy(dtype=float)
    else:
        pu_1d = np.asarray(p_max_pu, dtype=float).ravel()
        if len(pu_1d) != n_snaps:
            raise ValueError(
                f"p_max_pu length ({len(pu_1d)}) does not match snapshots ({n_snaps})."
            )
        pu_matrix = np.tile(pu_1d[:, None], (1, len(generators)))

    pu_df = pd.DataFrame(pu_matrix, index=n.snapshots, columns=generators.index)
    n.generators_t.p_max_pu = pu_df
    n.generators_t.p_set = pu_df.multiply(generators["p_nom"], axis=1)

    # 7. Loads from Excel (scaled by load_growth_factor)
    n.add(
        "Load",
        loads.index,
        bus=loads["bus"],
        p_set = loads["p_set"],
        q_set = loads["q_set"],
        carrier="Internal Load",
    )
    loads_p_setv = data["loads_p_set"].set_index("Snapshot").reindex(n.snapshots)
    loads_p_setv = loads_p_setv.replace(0.0, np.nan).fillna(loads_p_setv.mean())
    n.loads_t.p_set = loads_p_setv[loads.index] * float(load_growth_factor)

    n.calculate_dependent_values()

    # 8. Interconnections & Slack
    MC_India = (
        np.asarray(IEX, dtype=float) / Cost_Scale
        if np.ndim(IEX) > 0
        else float(IEX) / Cost_Scale
    )
    MC_High_Load_Shedding = 20000 / Cost_Scale     ###limiting the interporvincial power exchange to the average hydro cost

    if "Khimti Slack" not in n.generators.index:
        n.add(
            "Generator",
            "Khimti Slack",
            bus="Khimti_400",
            p_nom=0000,
            p_max_pu=1.0,
            carrier="Khimti Interconnection",
            marginal_cost=MC_High_Load_Shedding,
        )

    if "Dhalkabar Slack" not in n.generators.index:
        n.add(
            "Generator",
            "Dhalkabar Slack",
            bus="Dhalkabar_400",
            p_nom=2000,
            p_max_pu=1.0,
            carrier="Dhalkebar Interconnection",
            marginal_cost=MC_India,
        )

    if "India Slack Purnea" not in n.generators.index:
        n.add(
            "Load",
            "India Demand Purnea",
            bus="Purnea_400",
            carrier="Purnea Export",
            p_set=5000,
        )
        n.add(
            "Generator",
            "India Slack Purnea",
            bus="Purnea_400",
            p_nom=5000,
            p_min_pu=-1.0,
            p_max_pu=1.0,
            marginal_cost=MC_India,
            carrier="Purnea Grid",
            control="Slack",
        )

    # 9. Hydro generator costs
    hydro_lifetime = 35 ### 35 years licdnse and 5 years construction
    discount_rate = 0.085*0.7 + 0.15*0.3
    hydro_mask = n.generators["carrier"] == "Hydro"
    n.generators.loc[hydro_mask, "capital_cost"] = generator_capital_cost(
        overnight_cost_per_mw=Hydro_Cost_per_MW / Cost_Scale,
        lifetime=hydro_lifetime,
        discount_rate=discount_rate,
    )
    n.generators.loc[hydro_mask, "marginal_cost"] = 0.0

    # 10. Transmission line costs and expansion limits
    line_lifetime = 25
    line_crf = crf(line_lifetime, discount_rate)

    overnight_cost_per_km_mw = {
        132: line_transformer_cost[132][0] / Cost_Scale,
        220: line_transformer_cost[220][0] / Cost_Scale,
        400: line_transformer_cost[400][0] / Cost_Scale,
    }

    line_voltages = (
        n.lines["bus0"].map(n.buses["v_nom"]).round().astype(int)
    )
    unmatched = ~line_voltages.isin(overnight_cost_per_km_mw)
    if unmatched.any():
        print("WARNING — unmatched voltages:")
        print(n.lines.loc[unmatched, ["bus0"]].assign(v_nom=line_voltages[unmatched]))

    n.lines["capital_cost"] = (
        line_voltages.map(overnight_cost_per_km_mw)
        * n.lines["length"]
        * line_crf
    )
    n.lines["s_nom_min"] = 0.0
    n.lines["s_nom_max"] = n.lines["s_nom"] * max_circuits
    n.lines["s_nom_extendable"] = True
    n.lines['s_max_pu'] = 0.7

    # 11. Transformer costs and expansion limits
    annual_transformer_cost = (
        line_transformer_cost["Transformer"][0] * line_crf
    ) / Cost_Scale

    n.transformers["s_nom_extendable"] = True
    n.transformers["s_nom_min"] = 0.0
    n.transformers["s_nom_max"] = 1000.0 * n.transformers["s_nom"]
    n.transformers["capital_cost"] = annual_transformer_cost

    print("Network Created:")
    print(n)
    return n