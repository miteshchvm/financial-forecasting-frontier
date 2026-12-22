# Data: UCI Bank Marketing (`bank.csv`)

## Source

- Dataset: Bank Marketing (Moro, Laureano & Cortez, 2011; updated 2014)
- Repository: UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- DOI: <https://doi.org/10.24432/C5K306>
- Download used: <https://archive.ics.uci.edu/static/public/222/bank+marketing.zip> (accessed 21 December 2026)
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). The UCI page asks users to cite the dataset. The original `bank-names.txt` with the citation request is included unchanged.
- Citation:

  > S. Moro, R. Laureano and P. Cortez. Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology. In P. Novais et al. (Eds.), Proceedings of the European Simulation and Modelling Conference: ESM'2011, pp. 117–121, Guimarães, Portugal, October 2011. EUROSIS.

  > S. Moro, P. Cortez and P. Novais. A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, 62: 22–31, 2014. <https://doi.org/10.1016/j.dss.2014.03.001>

## Files in this folder

| File | Rows × cols | Size | SHA-256 | Role |
|---|---:|---:|---|---|
| `bank.csv` | 4,521 × 17 | 461 KB | `DC8D576E9BDA0F41EE891251BD84BAB9A39CE576CBA715AAC08ADC2374A01FDE` | Main dataset with the 17 columns described in the brief. The brief links its own copy on Google Drive, which I did not compare byte by byte. Used for the EDA, the Hive queries and the models |
| `bank-full.csv` | 45,211 × 17 | 4.6 MB | `D1513EC63B385506F7CFCE9F2C5CAA9FE99E7BA4E8C3FA264B3AAF0F849ED32D` | Workload for the parallelism benchmark, resource monitoring and scheduling, and the comparison between years. Never used to evaluate a model |
| `bank-names.txt` | - | 3.9 KB | `3899A77082573ED676A7DFCE3765A5307915C7F11B1FE2F6F55FD3C5467C12F7` | Original UCI variable documentation and citation request |

`bank.csv` is the 10% random sample of `bank-full.csv` supplied by UCI (see `bank-names.txt`). This is why `bank-full.csv` is not used to test models: it contains the `bank.csv` rows. The brief's columns match `bank.csv` exactly (17 columns: 16 inputs + target `y`).

## Schema

| Column | Type | Description |
|---|---|---|
| `age` | int | Age of the client (19–87) |
| `job` | string | Job type (12 levels: `admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown`) |
| `marital` | string | Marital status (`divorced`, `married`, `single`). Divorced includes widowed |
| `education` | string | Education level (`primary`, `secondary`, `tertiary`, `unknown`) |
| `default` | string | Has credit in default? (`no`, `yes`) |
| `balance` | int | Average yearly balance in euros (can be negative: −3,313 to 71,188) |
| `housing` | string | Has a housing loan? (`no`, `yes`) |
| `loan` | string | Has a personal loan? (`no`, `yes`) |
| `contact` | string | Contact communication type (`cellular`, `telephone`, `unknown`) |
| `day` | int | Last contact day of the month (1–31) |
| `month` | string | Last contact month (`jan` … `dec`) |
| `duration` | int | Last contact duration in seconds (4–3,025), known only after the call |
| `campaign` | int | Number of contacts performed during this campaign for this client (1–50) |
| `pdays` | int | Days since the client was last contacted in a previous campaign. `-1` means never contacted (81.95% of rows) |
| `previous` | int | Number of contacts performed before this campaign (0–25) |
| `poutcome` | string | Outcome of the previous marketing campaign (`failure`, `other`, `success`, `unknown`) |
| `y` | string | Target: did the client subscribe to a term deposit? (`no` = 4,000 / 88.48%, `yes` = 521 / 11.52%) |

## Quality checks (computed in Spark, see `artifacts/eda/data_quality.json`)

- Missing values: 0 across all 17 columns.
- Duplicate rows: 0.
- Target: 521 positive (11.52%), or 1 subscriber for every 7.7 non-subscribers.
- Ranges: age 19 to 87, balance −3,313 to 71,188 (366 negative, 357 zero), duration 4 to 3,025 seconds, campaign 1 to 50, previous 0 to 25, pdays −1 or 1 to 871.
- Special codes: `pdays = -1` for 3,705 clients (81.95%), `poutcome = unknown` for 3,705 and `contact = unknown` for 1,324.
- There is no identifier and no year column. `bank-full.csv` is ordered by date (May 2008 to November 2010), so the year can be rebuilt from the row order. The dataset has no transactions, account numbers, names or addresses.

## Licence and use

- The dataset is published for research under CC BY 4.0. The attribution is given above, in the report and in the main README.
- The records are anonymised and contain no direct identifiers. They come from the campaigns of one Portuguese bank between May 2008 and November 2010, so the patterns may not hold for another bank, product or period.
- This is a student project and should not be used for credit, marketing or fraud decisions. Real use would first need a data-protection review, a random control group in a campaign, a fairness check by age, marital status and education, and monitoring.
- The transaction stream used for the streaming section is simulated from real client profiles with the seed 42. It is not part of the UCI dataset.

## Re-downloading

```powershell
# From the project root; requires internet access
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip" -OutFile "data\bank_marketing.zip"
# Extract bank.zip -> bank.csv, bank-full.csv, bank-names.txt, then delete the zips.
```
