# Reading the exhibits

Two public repositories informed the presentation of this study. The links below point to the versions reviewed. The estimates and figures in this project come from a separate analysis of ETH/BTC event times.

## Rob Carver · reports

[Carver](https://qoppac.blogspot.com/p/about-me.html) describes himself as an independent systematic futures trader. His [reports repository](https://github.com/robcarver17/reports/tree/7ec0e3598dcb89d045ccdbcaad73734541370c95) illustrates two ways to make a comparison easy to check.

- The [account curve report](https://github.com/robcarver17/reports/blob/7ec0e3598dcb89d045ccdbcaad73734541370c95/Account_curve_report.pdf) gives each chart a page and puts summary statistics in its title. The [optimisation report](https://github.com/robcarver17/reports/blob/7ec0e3598dcb89d045ccdbcaad73734541370c95/Dynamic_Optimisation_Graphical.pdf) opens with paired bars for two sets of weights on a common scale.
- The [instrument risk report](https://github.com/robcarver17/reports/blob/7ec0e3598dcb89d045ccdbcaad73734541370c95/Instrument_risk_report) defines the columns, units and calculations before the first data row.

For the Hawkes study, the key comparison is the change in log likelihood per event when the background rate varies by hour. Comparing both Hawkes models against a Poisson reference alone can obscure that small difference.

## Artur Sepp · QuantInvestStrats

[Sepp](https://artursepp.com/) leads quantitative analytics at LGT Private Banking. The first page of the [all-weather portfolio factsheet](https://github.com/ArturSepp/QuantInvestStrats/blob/bca5679791ed0f3f03e6fb9060ee68fda72214a9/examples/all_weather_portfolio/results/aw6040_factsheet.pdf) pairs benchmark charts with dated tables for two evaluation windows. The same colors identify the two portfolios across panels.

Here, the analogous check is to read the pooled score alongside the scores for individual days. An event-weighted average gives a busy day greater influence. The timing diagnostic asks a separate question about how well the fitted model describes the gaps between events.
