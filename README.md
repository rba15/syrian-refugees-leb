# Syrian Refugee Analysis - Complete Project

## Overview

This project contains Python scripts for analyzing Syrian refugees in Lebanon using three data sources:

1. **Twitter** - Social media sentiment and discourse
2. **GDELT** - Global news coverage and events
3. **CDR** - Call Detail Records for population and behavior patterns

Each data source has its own folder with dedicated scripts for:
- Data collection/scraping
- Sentiment analysis (Twitter & GDELT)
- Visualization generation
- Comparison with ground truth economic data using multivariate linear regression

## Project Structure

```
scripts/
├── twitter/
│   ├── twitter_scraper.py
│   ├── sentiment_analysis.py
│   ├── compare_with_ground_truth.py
│   ├── requirements.txt
│   └── README.md
│
├── gdelt/
│   ├── gdelt_scraper.py
│   ├── sentiment_analysis.py
│   ├── compare_with_ground_truth.py
│   ├── requirements.txt
│   └── README.md
│
└── cdr/
    ├── cdr_processor.py
    ├── visualizations.py
    ├── compare_with_ground_truth.py
    ├── requirements.txt
    └── README.md
```

## Common Data Directory Structure

```
data/
├── tweets_*.json/csv              # Twitter scraped data
├── tweets_analyzed_*.json        # Twitter with sentiment
├── events_*.json/csv             # GDELT events
├── gkg_*.json/csv                # GDELT Global Knowledge Graph
├── gkg_analyzed_*.csv            # GDELT with sentiment
├── touch_aggregated_monthly.csv  # CDR Syrian refugees
├── alfa_aggregated_monthly.csv   # CDR Lebanese residents
├── ground_truth_economic_data.csv # Survey data (VASyR, CASLFS)
└── analysis/                     # CDR analysis results
    ├── cdr_population_*.csv
    ├── cdr_mobility_*.csv
    ├── cdr_economic_*.csv
    └── cdr_border_movement_*.csv

visualizations/
├── wordcloud_*.png               # Word clouds
├── sentiment_*.png               # Sentiment charts
├── population_distribution.png   # CDR population
├── mobility_patterns.png         # CDR mobility
├── economic_indicators.png       # CDR economics
├── border_movement.png           # CDR borders
└── regression/                   # Comparison results
    ├── regression_*.png
    └── summary_report.csv
```

## Quick Start

### 1. Twitter Analysis

```bash
cd twitter
pip install -r requirements.txt

# Set credentials
export TWITTER_CONSUMER_KEY="..."
export TWITTER_CONSUMER_SECRET="..."
export TWITTER_ACCESS_TOKEN="..."
export TWITTER_ACCESS_TOKEN_SECRET="..."
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"

# Run workflow
python twitter_scraper.py
python sentiment_analysis.py
python compare_with_ground_truth.py
```

### 2. GDELT Analysis

```bash
cd gdelt
pip install -r requirements.txt

# Set credentials
export GCP_PROJECT_ID="your-project-id"
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"

# Run workflow
python gdelt_scraper.py
python sentiment_analysis.py
python compare_with_ground_truth.py
```

### 3. CDR Analysis

```bash
cd cdr
pip install -r requirements.txt

# Ensure CDR files exist in ../data/
python cdr_processor.py
python visualizations.py
python compare_with_ground_truth.py
```

## Key Features

### Sentiment Analysis
- **Mazajak API**: Arabic sentiment analysis
- **Google Cloud NLP**: English sentiment analysis
- **Word Clouds**: Visual representation of key themes
- **Temporal Trends**: Sentiment changes over time

### Visualizations
- **Word Clouds**: By sentiment and overall
- **Distribution Charts**: Sentiment breakdowns
- **Time Series**: Trends over time
- **Comparative Analysis**: Between populations
- **Geographic Mapping**: Regional patterns

### Regression Analysis
- **Multivariate Linear Regression**: Predict ground truth from indicators
- **Feature Importance**: Identify key predictive factors
- **Model Validation**: R², RMSE, MAE, cross-validation
- **Residual Analysis**: Model diagnostics

## API Requirements

### Required
1. **Google Cloud Platform**
   - BigQuery API (GDELT)
   - Natural Language API (sentiment)
   - Service account credentials

2. **Twitter API**
   - Consumer keys
   - Access tokens

3. **Mazajak API** (Arabic sentiment)
   - Endpoint: https://mazajak.inf.ed.ac.uk:8000/

## Ground Truth Data

All three methods compare indicators with ground truth economic surveys:

**Format**: `data/ground_truth_economic_data.csv`

```csv
period,unemployment_rate,poverty_rate,average_income,humanitarian_aid
2016-01,25.5,65.2,450.0,125000
2016-02,26.1,66.0,445.0,130000
...
```

**Sources**:
- VASyR: UNHCR Vulnerability Assessment of Syrian Refugees
- CASLFS: Central Administration of Statistics Labour Force Survey

## Research Context

**Objectives**:
- Use non-traditional data sources to understand refugee challenges
- Complement traditional surveys with real-time behavioral data
- Inform policy decisions with timely insights
- Predict socioeconomic indicators

**Target SDGs**:
- Goal 1: End poverty
- Goal 8: Decent work and economic growth
- Goal 10: Reduce inequality
- Goal 16: Peace, justice, and institutions

## Privacy & Ethics

**CDR Data**:
- Aggregated at site/cell level only
- No individual-level records
- On-site processing (no internet exposure)
- Ethical approval from CODE

**Social Media**:
- Public data only
- No personal identifiers stored
- Aggregate analysis