# Case Runtime Inputs

`Allprepare` now reads runtime atmospheric and canopy inputs from this directory.

## Files

- `initial_profile.csv`
  - Columns: `z_m,u_ms,v_ms,t_k,q_kgkg`
  - Drives the base vertical profile for the internal initial fields `0/air/U`, `0/air/T`, `0/air/w`
  - Imported from the AOTI initial 3D atmosphere as domain-layer means so `profile + anomaly` reconstructs the old direct-mapping behavior

- `boundary_profile.csv`
  - Columns: `z_m,u_ms,v_ms,t_k,q_kgkg`
  - Keeps the AOTI start-time `Inflow1D` profile used by the east/north coded profile boundaries
  - Also refreshes the `Tambient` / `wambient` tables

- `initial_anomaly_4m.csv`
  - Optional
  - Columns: `ix,iy,z_m,du_ms,dv_ms,dT_k,dq_kgkg`
  - Adds smoothed low-frequency horizontal anomalies on the 4 m grid before the initial fields are written

- `canopy_model.json`
  - Holds canopy bulk parameters such as `H`, `kc`, fallback LAD, and imported reference layer metadata
  - Updates `constant/air/vegetationProperties` and the uniform LAD fallback in `system/air/setFieldsDict`

- `canopy_layout.csv`
  - Columns: `x_m,y_m,z0_m,z1_m,lad,tag`
  - Defines the aggregated 4 m canopy layout used to build `0/air/LAD`

## One-time import

To regenerate these files from the current AOTI reference dataset:

```bash
python3 scripts/import_aoti_reference.py --case .
```

Offline AOTI source paths live in `reference_sources.env`. Runtime scripts do not depend on that file once the files in this directory already exist.

## Internal cache

`reference/` contains the small local reference cache still needed by solid-region zoning during `Allprepare`. It is populated by the importer and keeps the main run path independent from external AOTI directories.
