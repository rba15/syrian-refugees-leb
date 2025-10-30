# GDELT Analysis Scripts

Comprehensive GDELT scraping and sentiment analysis for Syrian refugee research in Lebanon.

## Scripts

### 1. gdelt_scraper.py
**Purpose**: Query GDELT database via Google BigQuery

**Features**:
- Queries GDELT Events table (actor-based events)
- Queries Global Knowledge Graph (GKG) for articles
- Filters for Syrian refugee-related content in Lebanon
- CAMEO event coding
- Geographic tagging
- Pre-existing GDELT tone scores

**Usage**:
```bash
# Set Google Cloud credentials
export GCP_PROJECT_ID="your-project-id"
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"

# Run scraper
python gdelt_scraper.py
```

**Output**: 
- `data/events_TIMESTAMP.json`, `data/events_TIMESTAMP.csv`
- `data/gkg_TIMESTAMP.json`, `data/gkg_TIMESTAMP.csv`

---

### 2. sentiment_analysis.py
**Purpose**: Enhance GDELT sentiment with Mazajak (Arabic) and Google Cloud NLP (English) APIs

**Features**:
- Language detection
- Mazajak API for Arabic articles
- Google Cloud NLP API for English articles
- Compares API sentiment with GDELT tone scores
- Word cloud generation by sentiment
- Sentiment distribution comparisons
- Temporal trends
- Tone score distributions

**Usage**:
```bash
# Set Google Cloud credentials
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"

# Run analysis
python sentiment_analysis.py
```

**Output**:
- `data/gkg_analyzed_TIMESTAMP.csv`
- `visualizations/wordcloud_*.png`
- `visualizations/sentiment_*.png`
- `visualizations/tone_score_distribution.png`

---

### 3. compare_with_ground_truth.py
**Purpose**: Compare GDELT-derived indicators with ground truth economic data

**Features**:
- Aggregates GDELT events by month
- Calculates sentiment ratios, conflict indicators
- Multivariate linear regression
- Feature importance (tone, mentions, Goldstein scale)
- Comprehensive visualizations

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
cd gdelt
pip install -r requirements.txt
```

## Workflow

1. **Scrape GDELT**: `python gdelt_scraper.py`
2. **Analyze sentiment**: `python sentiment_analysis.py`
3. **Compare with ground truth**: `python compare_with_ground_truth.py`

## Ground Truth Data Format

Expected CSV format for `data/ground_truth_economic_data.csv`:

```csv
period,unemployment_rate,poverty_rate,average_income,humanitarian_aid
2016-01,25.5,65.2,450.0,125000
...
```

## API Requirements

1. **Google Cloud Platform**
   - BigQuery API enabled
   - Service account with BigQuery permissions
   - Natural Language API enabled (for sentiment)

2. **Mazajak API** (optional, for Arabic)
   - Endpoint: https://mazajak.inf.ed.ac.uk:8000/

## GDELT Tables

### Events Table
- Actor codes (country, organization)
- Event codes (CAMEO)
- Goldstein scale (conflict/cooperation)
- Average tone
- Geographic information

### Global Knowledge Graph (GKG)
- Themes, locations, persons, organizations
- Tone scores
- Document identifiers (URLs)

## Notes

- GDELT provides pre-existing tone scores (-100 to +100)
- Additional API sentiment analysis enhances accuracy
- BigQuery queries can be expensive; optimize date ranges
- Events table focuses on structured event coding
- GKG provides richer article-level data
