# Data

## Source

**DWD RADOLAN-RW** — Radar Online Adjustment, hourly rain-rate composite.

- Provider: Deutscher Wetterdienst (DWD), Germany's national weather service.
- URL: https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Citation: *Deutscher Wetterdienst (DWD), RADOLAN-RW product, retrieved from DWD Open Data portal.*

## Product details

| Property | Value |
|---|---|
| Product | RW (hourly rain-rate composite) |
| Temporal resolution | 1 hour |
| Spatial resolution | ~1 km (1 km × 1 km Cartesian grid) |
| Grid size | 900 × 900 pixels |
| Unit | mm/h (original: 1/10 mm/h stored as int16) |
| Coverage | Germany + surrounding area |
| No-data flag | pixel value ≥ 4096 (raw) |

## What `prepare.py` does

1. Downloads hourly `.gz` binary files from the DWD open-data server for a requested date range.
2. Parses the RADOLAN binary format manually (ASCII header + packed int16 payload).
3. Crops a 256×256 pixel sub-region centred in Germany (row 322, col 322) to reduce data volume.
4. Saves each frame as a float32 `.npy` file in `data/processed/`.

Raw `.gz` files are cached in `data/raw/` but excluded from the Git repository (see `.gitignore`).

## Usage

```bash
python data/prepare.py --start 2023-06-01 --end 2023-06-14
```

Approximately 1–2 MB of compressed data per day; a 2-week download takes ~30 s on a typical connection.

## Acknowledgement

Data provided by the German Weather Service (DWD). Freely available at https://opendata.dwd.de under CC BY 4.0.
