# Iranian Churn data dictionary

Source: [UCI Iranian Churn, ID 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).
Attribution: Iranian Churn [Dataset] (2020), UCI Machine Learning Repository,
[DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). License: CC BY 4.0.
The API metadata is preserved in `source_metadata.json`. No named creators are
returned by the API. Column names below preserve spaces exactly (including double
spaces). Storage types describe the fetched CSV; encoded integers are not all
continuous measurements.

| Variable | Role / storage type | Official meaning and documented codes | T01 treatment |
| --- | --- | --- | --- |
| `Call  Failure` | Input / int64 | Count of failed calls | Numerical |
| `Complains` | Input / int64 | Complaint indicator: 0 absent, 1 present | Nominal one-hot |
| `Subscription  Length` | Input / int64 | Subscription duration in months | Numerical |
| `Charge  Amount` | Input / int64 | Ordered charge code: 0 lowest through 9 highest; currency and intermediate thresholds unspecified | Ordinal numerical |
| `Seconds of Use` | Input / int64 | Accumulated call duration in seconds | Numerical |
| `Frequency of use` | Input / int64 | Call count | Numerical |
| `Frequency of SMS` | Input / int64 | Text-message count | Numerical |
| `Distinct Called Numbers` | Input / int64 | UCI describes a count of distinct phone calls; no further definition supplied | Numerical |
| `Age Group` | Input / int64 | Ordered age category, 1 younger through 5 older; bin boundaries unspecified | Excluded: redundant with Age |
| `Tariff Plan` | Input / int64 | 1 pay-as-you-go, 2 contract | Nominal one-hot |
| `Status` | Input / int64 | 1 active, 2 inactive | Excluded: possible churn proxy |
| `Age` | Input / int64 | Listed by UCI as an integer age demographic; units and further description not supplied | Numerical; preserve supplied values |
| `Customer Value` | Input / float64 | Derived customer valuation; formula, units and components unspecified | Excluded: construction unverified |
| `Churn` | Target / int64 | 0 retained, 1 churned; measured at month 12 | Never an input |

UCI states that input aggregation covers the first nine months, with the target
at the end of month 12, allowing three months for planning. The operational
availability of each input must still be verified before deployment. Status is
not proven leakage, and Age Group redundancy is distinct from target leakage.
The mention of an anonymous customer ID in UCI's narrative does not correspond
to a column in the downloaded features; no identifier is invented.

Missing values are investigated in the notebook. Future numerical nulls use
training medians; nominal nulls use training modes. No source records are removed
or altered. Age-group ranges shown by the notebook are empirical observations,
not official category definitions.

Observed discrepancy: Charge Amount includes code 10, outside the documented
0–9 endpoints. It is retained unchanged; its meaning is not invented.
