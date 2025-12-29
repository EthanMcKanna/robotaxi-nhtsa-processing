# Robotaxi NHTSA Processing

Generate sanitized JSON summaries from NHTSA Standing General Order (SGO) 2021-01 ADS/ADAS incident report CSVs, with optional Gemini-based fault analysis for Waymo incidents.

## What this does
- Parses ADS CSV reports from NHTSA SGO 2021-01
- Optionally supplements with ADAS Tesla commercial/test incidents
- Deduplicates by incident ID / report version
- Normalizes fields and redacts sensitive values
- Outputs:
  - `output/nhtsa-sgo-2021-01-summary.json` (aggregations + KPIs)
  - `output/nhtsa-sgo-2021-01-incidents.json` (incident-level records)
- If `GEMINI_API_KEY` is set, analyzes Waymo narratives to assign fault and scenario types

## Prerequisites
- Node.js 18+
- NHTSA CSV files:
  - ADS: `SGO-2021-01_Incident_Reports_ADS.csv`
  - Optional ADAS: `SGO-2021-01_Incident_Reports_ADAS.csv`

## Setup
```bash
npm install
cp .env.example .env
```

If you want Gemini fault analysis, add your key to `.env`:
```
GEMINI_API_KEY=your_key_here
```

## Run
Default (expects the CSVs in repo root):
```bash
npm run generate:nhtsa
```

Custom paths:
```bash
npm run generate:nhtsa -- --input /path/to/ADS.csv --adas-input /path/to/ADAS.csv
```

Outputs are written to `output/`.

## Notes
- Incident data is self-reported by manufacturers to NHTSA and is not exhaustive.
- This repo does not include any NHTSA CSV data. You must download the CSVs yourself.
- Without `GEMINI_API_KEY`, the script skips AI fault analysis. If a previous summary file exists, it will reuse the prior Waymo fault summary.