# Sentinel-1 Level-0 Stripmap Data Instructions

Raw Sentinel-1 data and Copernicus credentials are **never** stored in this repository (`data/*` is gitignored except `data/README.md` and `data/fetch_sentinel1.py`).

## 1. Download Requirements (User Action)

1. Register / sign in at the **Copernicus Data Space Ecosystem** (`https://dataspace.copernicus.eu/`).
2. Search for a **Sentinel-1 Level-0 Stripmap** product:
   - **Mission**: Sentinel-1 (`S1A` or `S1C`)
   - **Product Type**: `SM_RAW__0S` (Level-0 Stripmap RAW, e.g., `S1A_S1_RAW__0SDH_...SAFE` or `S1A_S3_RAW__0SDV_...SAFE`)
   - **Important**: Do **NOT** download `IW_RAW__0S` or `EW_RAW__0S` (Interferometric / Extra Wide TOPS burst modes are out of scope).
3. Download and extract the `.SAFE` archive into `data/s1_stripmap/` (e.g. `data/s1_stripmap/S1A_S1_RAW__0SDH_...SAFE/`).
4. Optional reference comparison: if an ESA Level-1 SLC (`S1*_S*_SLC__1S*`) exists for the same acquisition, download it alongside into `data/s1_slc/`.

## 2. Validate, Record Checksum, and Focus

Run the host loader script (`sentinel1decoder==2.1.0`):

```powershell
.\.venv\Scripts\python.exe data/fetch_sentinel1.py --product data/s1_stripmap/<PRODUCT>.SAFE
```

This script:
1. Verifies the product is Stripmap (rejects `IW`/`EW`/`WV`).
2. Computes and records the `.dat` SHA-256 checksum in `data/checksums.sha256`.
3. Decodes the echo chunk, estimates `f_dc` (ACCC) and `Ka` (ephemeris), runs the float64 golden RDA engine, and writes summary statistics (dynamic range, focus contrast, valid swath dimensions).

## 3. Optional Public RADARSAT-1 Vancouver Validation (`CDdata1.mat`)

Public stripmap sample data from Cumming & Wong (*Digital Processing of Synthetic Aperture Radar Data*) can be placed at `data/radarsat1/CDdata1.mat` (kept out of git by `data/*`). When present, `golden/tests/test_radarsat1.py`, `tools/radarsat1_stress_test.py`, and `tools/gen_vectors.py` automatically validate blind `-6` PRF ambiguity resolution, down-chirp range compression, hyperbolic RCMC/Az MF, and Size M (`M_RAD1`) HLS execution.
