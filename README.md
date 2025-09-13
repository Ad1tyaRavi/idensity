# idensity

`idensity` is a command-line tool for deriving the risk-neutral, options-implied terminal probability density function (PDF) from a single options chain. It provides insights into the market's expectation of an asset's future price distribution.

The tool performs the following pipeline:
1.  Calculates the forward price and discount factor using spread-weighted put-call parity.
2.  Applies data-driven microstructure filters to select the most reliable options data.
3.  Fits a volatility smile using SVI (Stochastic Volatility Inspired) or a cubic spline.
4.  Constructs the terminal PDF using the Breeden-Litzenberger formula.
5.  Generates bucketed probabilities and diagnostic information.
6.  Optionally saves plots for visualization.

## Installation

Install the package using pip:

```bash
pip install .
```

## Usage

You can run the analysis using the `idensity` command:

```bash
idensity --csv <path_to_chain.csv> --snapshot <yyyy-mm-dd> --expiry <yyyy-mm-dd> [options]
```

### Example

An example options chain is provided in `example_data/options_chain.csv`.

```bash
idensity --csv example_data/options_chain.csv --snapshot 2025-09-03 --expiry 2025-12-31 --save-plots --outdir artifacts
```

### Arguments

*   `--csv`: (Required) Path to the options chain CSV file.
*   `--snapshot`: (Required) The date of the options data snapshot (YYYY-MM-DD).
*   `--expiry`: (Required) The expiry date of the options (YYYY-MM-DD).
*   `--bucket-width`: (Optional) The width of the price buckets for the output probabilities. Default is 200.
*   `--outdir`: (Optional) The directory to save the output artifacts. Default is `artifacts`.
*   `--save-plots`: (Optional) If specified, saves plots of the analysis.

### Input CSV Format

The input CSV file must contain the following columns (case-insensitive):

*   `type`: 'Call' or 'Put'
*   `strike`: The strike price.
*   `bid`: The bid price.
*   `ask`: The ask price.
*   `iv`: Implied volatility.
*   `delta`: (Optional) The option's delta.
*   `mid`: (Optional) The mid price. If not provided, it's calculated as `(bid + ask) / 2`.

## Outputs

The tool generates the following files in the specified output directory:

*   `buckets.csv`: A CSV file containing the probabilities for different price brackets.
*   `diagnostics.csv`: A CSV file with diagnostic information about the analysis, such as the calculated forward price, discount factor, and smile model parameters.

If `--save-plots` is specified, the following plots are also generated:

*   `spread_hist.png`: A histogram of the relative bid-ask spreads and the cutoff used for filtering.
*   `smile.png`: A plot of the fitted volatility smile.
*   `pdf.png`: A plot of the calculated terminal probability density function.
*   `buckets.png`: A bar chart of the bucketed probabilities.

## License

This project is licensed under the MIT License.
