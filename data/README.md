# Data

The data are not included in this repository. Place two files in this folder.

**`risklab_84398.txt`**: daily realised measures for the SPDR S&P 500 ETF (SPY, Risk Lab identifier 84398) from the Risk Lab maintained by Dacheng Xiu (https://dachxiu.chicagobooth.edu). The file has six header lines (ticker, identifier, name, number of days, first date, last date) followed by one line per trading day with the identifier, the date (YYYYMMDD) and ten columns `c2` to `c11`. The paper uses 7,711 trading days, from 2 January 1996 to 9 October 2026.

| Column | Content | Use |
|---|---|---|
| c2, c7 | quasi-maximum-likelihood estimates, from trades and from mid-quotes | estimator enlargement |
| c3, c8 | integer codes accompanying c2 and c7 | not used |
| c4, c9 | reported standard errors of c2 and c7 | data cleaning only |
| c5 | five-minute subsampled realised volatility from trades | **target** |
| c6, c10, c11 | the other subsampled realised volatilities (five and fifteen minutes, trades and mid-quotes) | estimator enlargement |

Each value v is converted to log daily variance, log(v^2/252); zeros are missing. The cleaning rule for the
quasi-maximum-likelihood columns is in `clean_risklab()` of `code/p2_application.py` (Section 6.1 of the paper).

**`VIXCLS.csv`**: the CBOE Volatility Index, daily close, from FRED (series VIXCLS,
https://fred.stlouisfed.org/series/VIXCLS), downloaded as CSV with the columns `observation_date,VIXCLS`.
