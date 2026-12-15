# Data: NASA C-MAPSS turbofan engine degradation

**Source:** NASA Prognostics Center of Excellence (PCoE) data set repository, "Turbofan Engine Degradation
Simulation" (C-MAPSS), freely available from NASA:
- https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data

**Citation:** A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", International Conference on Prognostics and Health Management (PHM08), 2008.

The files are stored here gzip-compressed (`*.txt.gz`, 12 MB instead of 43 MB). `pdm.data` reads them
directly. Plain `.txt` files from NASA's zip also work: drop them in this folder.

| Dataset | Training engines | Test engines | Flight conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 (sea level) | HPC degradation |
| FD002 | 260 | 259 | 6 | HPC degradation |
| FD003 | 100 | 100 | 1 (sea level) | HPC + fan degradation |
| FD004 | 249 | 248 | 6 | HPC + fan degradation |
| **Total** | **709** | **707** | | |

Each row is one engine at one cycle (one flight): engine number, cycle, 3 operating settings
(altitude, Mach number, throttle resolver angle) and 21 sensor readings. Training engines run until
failure. Test engines stop before failure; `RUL_FD00x.txt` holds their true remaining useful life.

**Excel version:** [`CMAPSS_training_data.xlsx`](CMAPSS_training_data.xlsx), written by `make_excel.py`, holds the
same training data for anyone who prefers a spreadsheet:

| Sheet | Contents |
|---|---|
| README | What the workbook holds, how the data was used, source and citation |
| Datasets | The four datasets side by side, and the test scores of the selected model |
| Columns | Every column with its sensor name, unit, and whether the model uses it |
| Flight regimes | The six operating points (altitude, Mach number, throttle) and the rows in each |
| Train FD001 to Train FD004 | All 160,359 training rows (709 engines), with the remaining-life label |
| Engines | One row per training engine with its life in cycles |
| Test results | The prediction, 80% / 90% interval and error for each of the 707 test engines |

The flight regime, the remaining-life label and every score are Excel formulas, so they can be traced and
checked without Python. The test-engine sensor data stays in `test_FD00x.txt.gz`.

SHA-256 of the original (uncompressed) files, to check a fresh download:

| File | SHA-256 (first 16 hex digits) |
|---|---|
| `RUL_FD001.txt` | `a19c8ec94931949d…` |
| `RUL_FD002.txt` | `c851dd96a6ea6998…` |
| `RUL_FD003.txt` | `df1e0566306b174a…` |
| `RUL_FD004.txt` | `196b836b85a95ac7…` |
| `test_FD001.txt` | `3cda7109ce17bafb…` |
| `test_FD002.txt` | `de7b5bf7e998a985…` |
| `test_FD003.txt` | `299babd63c8d987c…` |
| `test_FD004.txt` | `1dc675fff0624bac…` |
| `train_FD001.txt` | `963b5e22825b34d8…` |
| `train_FD002.txt` | `dac6c4dbc4e7c1bd…` |
| `train_FD003.txt` | `2abbe9968cc5e8eb…` |
| `train_FD004.txt` | `27ef6160b6a1dcb2…` |
