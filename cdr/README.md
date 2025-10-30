# CDR Analysis Scripts

Comprehensive Call Detail Records (CDR) processing and analysis for Syrian refugee research in Lebanon.

## Scripts

### 1. cdr_processor.py
**Purpose**: Process aggregated CDR data for Touch (Syrian refugees) and Alfa (Lebanese) operators

**Features**:
- Loads aggregated site/cell-level CDR data
- Population distribution calculation
- Mobility pattern analysis (radius of gyration, inter-district movement)
- Economic indicators (work hour ratio, upload/download ratio, contact diversity)
- Border movement analysis
- Demographic pyramid creation
- Comparative analysis between populations

**Usage**:
```bash
# Place CDR files in data/
# - touch_aggregated_monthly.csv
# - alfa_aggregated_monthly.csv

python cdr_processor.py
```

**Output**:
- `data/analysis/cdr_population_TIMESTAMP.csv`
- `data/analysis/cdr_mobility_TIMESTAMP.csv`
- `data/analysis/cdr_economic_TIMESTAMP.csv`
- `data/analysis/cdr_border_movement_TIMESTAMP.csv`

---

### 2. visualizations.py
**Purpose**: Generate comprehensive visualizations for CDR analysis

**Features**:
- Population distribution charts and maps
- Mobility pattern visualizations
- Economic indicator trends
- Border movement analysis plots
- Comparative analysis between Touch and Alfa

**Usage**:
```bash
python visualizations.py
```

**Output**:
- `visualizations/population_distribution.png`
- `visualizations/mobility_patterns.png`
- `visualizations/economic_indicators.png`
- `visualizations/border_movement.png`

---

### 3. compare_with_ground_truth.py
**Purpose**: Compare CDR-derived indicators with ground truth economic surveys

**Features**:
- Aggregates CDR metrics by month
- Merges population, mobility, and economic indicators
- Multivariate linear regression
- Feature importance analysis
- Predictive power assessment

**Usage**:
```bash
python compare_with_ground_truth.py
```

**Output**:
- `visualizations/regression/regression_*.png`
- `visualizations/regression/summary_report.csv`

---

## Installation

```bash
cd cdr
pip install -r requirements.txt
```

## Workflow

1. **Process CDR data**: `python cdr_processor.py`
2. **Generate visualizations**: `python visualizations.py`
3. **Compare with ground truth**: `python compare_with_ground_truth.py`

## CDR Data Format

Expected CSV format for CDR files:

```csv
district,date,unique_subscribers,total_calls,total_sms,data_usage_mb,avg_call_duration,calls_during_work_hours,data_upload_mb,data_download_mb,unique_contacts,unique_sites_visited,radius_of_gyration,inter_district_calls,international_calls,age,gender
Beirut,2016-01-31,15000,450000,80000,1200000,5.2,220000,150000,800000,25,5,12.5,45000,2500,35,M
...
```

## Privacy & Ethics

**IMPORTANT**: All CDR data processing maintains privacy through:
- Site/cell-level aggregation (no individual records)
- Monthly temporal aggregation
- On-site processing (no internet-connected storage)
- Trusted personnel access only
- Compliance with CODE ethical standards

## Indicators Explained

### Population Indicators
- **Unique Subscribers**: Estimated population
- **Population Share**: Relative distribution

### Mobility Indicators
- **Radius of Gyration**: Average movement distance from center
- **Mobility Index**: Inter-district calls / total calls
- **Unique Sites Visited**: Number of different cell sites

### Economic Indicators
- **Work Hour Ratio**: Calls during 8am-6pm / total calls (employment proxy)
- **Upload/Download Ratio**: Economic activity indicator
- **Contact Diversity**: Social capital proxy
- **Call Duration**: Communication pattern indicator

### Border Indicators
- **Border Activity Index**: International calls / total calls
- **Cross-border Movement**: Activity in border districts

## Data Sources

- **Touch**: Al Tawasol operator (proxy for Syrian refugees)
- **Alfa**: Lebanese operator (proxy for Lebanese residents)

## Ground Truth Data

Expected surveys:
- **VASyR**: UNHCR Vulnerability Assessment of Syrian Refugees
- **CASLFS**: Central Administration of Statistics Labour Force Survey

## Notes

- CDR data provides **behavioral patterns**, not direct measurements
- Indicators are **proxies** for socioeconomic conditions
- Always validate findings with ground truth data
- Border districts: Akkar, Hermel, Baalbek, Rashaya
