import os
import matplotlib.pyplot as plt
import statsmodels.api as sm

from nardl_example import (
    prepare_nardl_data,
    estimate_nardl_model,
    create_nardl_data,
    calculate_nardl_long_run_effects,
)

EXCEL_PATH = "/Users/user/Downloads/251206/sorted data filtered/sorted_data_filtered.xlsx"
COUNTRIES = None  # auto-detect from data; set list to restrict
TRANSPORT_TYPES = ["freight", "passenger"]
OUT_DIR = "/Users/user/Downloads/251206/thesis_figures_nardl"


def plot_nardl_results_thesis(results, data, country, transport_type, output_dir):
    """Two-panel NARDL plot: fit + long-run asymmetry bars."""
    # Panel 1 – actual vs fitted
    y, X = create_nardl_data(data, p=4)
    X = sm.add_constant(X)
    fitted = results.fittedvalues
    years = data.index[4:]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5))

    ax1.plot(years, y, marker="o", label="Actual")
    ax1.plot(years, fitted, marker="s", linestyle="--", label="Fitted")
    ax1.set_title(f"NARDL Model Fit – {country} ({transport_type.title()})", fontsize=11)
    ax1.set_ylabel(f"ln({transport_type.title()} Transport)")
    ax1.legend(loc="best")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2 – long-run positive vs negative effects
    long_run = calculate_nardl_long_run_effects(results.params, results.bse)

    gdp_pos = long_run.get("GDP_pos", (float("nan"),))[0]
    gdp_neg = long_run.get("GDP_neg", (float("nan"),))[0]
    er_pos = long_run.get("Exchange_Rate_pos", (float("nan"),))[0]
    er_neg = long_run.get("Exchange_Rate_neg", (float("nan"),))[0]

    vars_ = ["GDP", "Exchange Rate"]
    pos = [gdp_pos, er_pos]
    neg = [gdp_neg, er_neg]

    x = range(len(vars_))
    width = 0.35
    ax2.bar(x, pos, width=width, label="Positive shocks", color="#4CAF50", alpha=0.8)
    ax2.bar([i + width for i in x], neg, width=width, label="Negative shocks", color="#E64A19", alpha=0.8)

    ax2.axhline(0, linestyle="--", linewidth=1, color="black")
    ax2.set_xticks([i + width / 2 for i in x])
    ax2.set_xticklabels(vars_)
    ax2.set_ylabel("Long-run effect")
    ax2.set_title("Asymmetric Effects (Positive vs Negative)")
    ax2.legend(loc="best")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"{country}_{transport_type}_nardl_thesis.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"Saved NARDL thesis plot: {fname}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Prepare dataset via nardl_example utilities
    # nardl_example.prepare_nardl_data loads from multi_transport_analysis.load_data()
    # Here we loop countries; if custom data needed, adapt prepare_nardl_data.
    sample_country = "Bangladesh" if COUNTRIES is None else COUNTRIES[0]
    sample_data = prepare_nardl_data(sample_country, transport_type="freight")
    country_list = COUNTRIES or ["Bangladesh", "Bhutan", "India", "Sri Lanka", "Maldives", "Myanmar", "Nepal", "Pakistan"]

    for country in country_list:
        for ttype in TRANSPORT_TYPES:
            try:
                data = prepare_nardl_data(country, transport_type=ttype)
                if len(data) < 6 or data["AF"].std() == 0:
                    print(f"Skipping {country} ({ttype}) insufficient data.")
                    continue
                results, coeffs = estimate_nardl_model(data, country, transport_type=ttype)
                if results is None:
                    continue
                plot_nardl_results_thesis(results, data, country, ttype, OUT_DIR)
            except Exception as e:
                print(f"Error {country} ({ttype}): {e}")


if __name__ == "__main__":
    main()

