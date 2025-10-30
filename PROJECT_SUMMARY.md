# Syrian Refugee Analysis Project
## Complete Python Scripts Package

---

## Executive Summary

This package contains comprehensive Python scripts for analyzing Syrian refugees in Lebanon using three complementary data sources:

1. **Twitter** - Social media sentiment and public discourse
2. **GDELT** - Global news media coverage and events
3. **CDR (Call Detail Records)** - Population distribution and behavioral patterns

Each data source includes:
- Data collection/scraping scripts
- Sentiment analysis (Twitter & GDELT using Mazajak API and Google Cloud NLP)
- Word cloud generation and visualization
- Temporal trend analysis
- Multivariate linear regression comparison with ground truth economic data

---

## Project Organization

### Folder Structure

```
scripts/
├── README.md 
├── PROJECT_SUMMARY (this file)
│
├── twitter/
│   ├── twitter_scraper.py           # Scrape tweets
│   ├── sentiment_analysis.py        # Sentiment + word clouds + charts
│   ├── compare_with_ground_truth.py # Regression analysis
│   ├── requirements.txt
│   └── README.md
│
├── gdelt/
│   ├── gdelt_scraper.py             # Query BigQuery for events/articles
│   ├── sentiment_analysis.py        # Sentiment + word clouds + charts
│   ├── compare_with_ground_truth.py # Regression analysis
│   ├── requirements.txt
│   └── README.md
│
└── cdr/
    ├── cdr_processor.py             # Process aggregated CDR data
    ├── visualizations.py            # Generate all CDR charts
    ├── compare_with_ground_truth.py # Regression analysis
    ├── requirements.txt
    └── README.md
``` 

---

## Key Features

### Data Collection

#### Twitter
- **Multi-topic queries**: Security, economic, shelter-related keywords
- **Bilingual**: English and Arabic
- **Filters**: Excludes retweets, focuses on Lebanon
- **Output**: JSON and CSV formats

#### GDELT
- **Events Table**: Actor-based events with CAMEO codes
- **Global Knowledge Graph**: Rich article metadata
- **BigQuery Integration**: Efficient querying of massive datasets
- **Geographic Filtering**: Lebanon-focused with Syrian refugee keywords

#### CDR
- **Privacy-Preserving**: Aggregated site/cell-level data only
- **Dual Operators**: Touch (Syrian refugees proxy) and Alfa (Lebanese residents)
- **Comprehensive Metrics**: Population, mobility, economic indicators
- **Border Analysis**: Cross-border movement patterns

### Sentiment Analysis

#### APIs Used
1. **Mazajak API** - Arabic sentiment analysis
   - Endpoint: https://mazajak.inf.ed.ac.uk:8000/
   - Sentiment classification: positive/negative/neutral
   - Confidence scores

2. **Google Cloud Natural Language API** - English sentiment
   - Sentiment score: -1.0 (negative) to +1.0 (positive)
   - Magnitude: Emotional intensity
   - Document-level analysis

#### Analysis Features
- **Language Detection**: Automatic routing to appropriate API
- **Dual Scoring**: Compares API sentiment with GDELT tone scores
- **Temporal Analysis**: Sentiment trends over time
- **Topic Analysis**: Sentiment by keyword/theme

### Visualizations

#### Word Clouds
- Overall word cloud (all content)
- Positive sentiment word cloud (green theme)
- Negative sentiment word cloud (red theme)
- Neutral sentiment word cloud (blue theme)
- Automatic stopword filtering
- High-resolution output (1600x800, 300 DPI)

#### Charts Generated

**Twitter & GDELT:**
- Sentiment distribution (pie charts)
- Tweet/article count by sentiment (bar charts)
- Sentiment variation over time (line graphs)
- Sentiment score distribution (histograms)

**CDR:**
- Population distribution by district (stacked bars, maps)
- Population trends over time (line graphs)
- Mobility patterns (radius of gyration, inter-district movement)
- Economic indicators (work hour ratio, data usage patterns)
- Border movement analysis (activity indices, cross-border communication)
- Comparative analysis (Touch vs Alfa)

### Regression Analysis

All three methods include multivariate linear regression to compare derived indicators with ground truth economic data.

#### Methodology
- **Algorithm**: Multivariate Linear Regression
- **Validation**: 70/30 train-test split + 5-fold cross-validation
- **Feature Scaling**: StandardScaler normalization
- **Metrics**: R², RMSE, MAE, cross-validation scores

#### Features by Source

**Twitter:**
- Positive sentiment ratio
- Negative sentiment ratio
- Average sentiment score
- Tweet volume
- Average retweets
- Average favorites

**GDELT:**
- Positive sentiment ratio
- Negative sentiment ratio
- Average GDELT tone
- Total mentions
- Total articles
- Average Goldstein scale (conflict indicator)
- Conflict event ratio

**CDR:**
- Unique subscribers (population)
- Total calls
- Data usage
- Mobility index
- Radius of gyration
- Work hour ratio (employment proxy)
- Upload/download ratio (economic activity)
- Contact diversity (social capital)
- Average call duration

#### Target Variables (Ground Truth)
- Unemployment rate
- Poverty rate
- Average income
- Humanitarian aid received

#### Visualizations
For each target variable:
1. **Actual vs Predicted scatter plot** with R² and RMSE
2. **Residuals plot** for model diagnostics
3. **Feature importance bar chart** (coefficient values)
4. **Residuals distribution histogram**

#### Summary Report
CSV table with all models:
- R² (train and test)
- RMSE, MAE
- Cross-validation mean and std
- Top predictive feature

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager
- Google Cloud Platform account (for GDELT and sentiment APIs)
- Twitter Developer account (optional, for Twitter scraping)

### Step 1: Install Dependencies

**Option A: Install all at once**
```bash
cd scripts
pip install -r twitter/requirements.txt
pip install -r gdelt/requirements.txt
pip install -r cdr/requirements.txt
```

**Option B: Install per folder**
```bash
cd scripts/twitter
pip install -r requirements.txt
```

### Step 2: Set Up Credentials

#### Google Cloud Platform

1. Create a GCP project
2. Enable APIs:
   - BigQuery API
   - Cloud Natural Language API
3. Create a service account
4. Download JSON credentials
5. Set environment variable:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/credentials.json"
export GCP_PROJECT_ID="your-project-id"
```

#### Twitter API (Optional)

1. Apply for Twitter Developer account
2. Create an app
3. Get API keys
4. Set environment variables:

```bash
export TWITTER_CONSUMER_KEY="your_consumer_key"
export TWITTER_CONSUMER_SECRET="your_consumer_secret"
export TWITTER_ACCESS_TOKEN="your_access_token"
export TWITTER_ACCESS_TOKEN_SECRET="your_access_token_secret"
```

### Step 3: Prepare Data Directory

```bash
mkdir -p data data/analysis visualizations visualizations/regression
```

### Step 4: Ground Truth Data

Place ground truth economic data at:
```
data/ground_truth_economic_data.csv
```

Format:
```csv
period,unemployment_rate,poverty_rate,average_income,humanitarian_aid
2016-01,25.5,65.2,450.0,125000
2016-02,26.1,66.0,445.0,130000
...
```

**Sources:**
- VASyR: UNHCR Vulnerability Assessment of Syrian Refugees
- CASLFS: Central Administration of Statistics Labour Force Survey

---

## Usage

### Method 1: Run Everything

```bash
cd scripts
chmod +x run_all.sh
./run_all.sh
```

This executes all three analyses in sequence:
1. Twitter scraping → sentiment → regression
2. GDELT scraping → sentiment → regression
3. CDR processing → visualization → regression

### Method 2: Run Individual Analyses

#### Twitter
```bash
cd scripts/twitter
python twitter_scraper.py
python sentiment_analysis.py
python compare_with_ground_truth.py
```

#### GDELT
```bash
cd scripts/gdelt
python gdelt_scraper.py
python sentiment_analysis.py
python compare_with_ground_truth.py
```

#### CDR
```bash
cd scripts/cdr
python cdr_processor.py
python visualizations.py
python compare_with_ground_truth.py
```

### Method 3: Custom Analysis

Each script can be imported and used as a library:

```python
from twitter.twitter_scraper import TwitterScraper
from twitter.sentiment_analysis import TwitterSentimentAnalyzer

# Initialize
scraper = TwitterScraper()
analyzer = TwitterSentimentAnalyzer()

# Use methods
tweets = scraper.scrape_all_topics(max_tweets_per_query=100)
analyzed = analyzer.analyze_tweets(tweets)
```

---

## Outputs

### Data Files

```
data/
├── tweets_20240315_143022.json          # Raw tweets
├── tweets_20240315_143022.csv
├── tweets_analyzed_20240315_150000.json # With sentiment
├── events_20240315_143500.json          # GDELT events
├── events_20240315_143500.csv
├── gkg_20240315_143500.json             # GDELT GKG
├── gkg_20240315_143500.csv
├── gkg_analyzed_20240315_151000.csv     # With sentiment
├── touch_aggregated_monthly.csv         # CDR Touch
├── alfa_aggregated_monthly.csv          # CDR Alfa
└── analysis/
    ├── cdr_population_20240315_152000.csv
    ├── cdr_mobility_20240315_152000.csv
    ├── cdr_economic_20240315_152000.csv
    └── cdr_border_movement_20240315_152000.csv
```

### Visualizations

```
visualizations/
├── wordcloud_all.png
├── wordcloud_positive.png
├── wordcloud_negative.png
├── wordcloud_neutral.png
├── sentiment_distribution.png
├── sentiment_timeline.png
├── sentiment_score_distribution.png
├── population_distribution.png
├── mobility_patterns.png
├── economic_indicators.png
├── border_movement.png
└── regression/
    ├── regression_unemployment_rate.png
    ├── regression_poverty_rate.png
    ├── regression_average_income.png
    ├── regression_humanitarian_aid.png
    └── summary_report.csv
```

---

## Privacy & Ethics

### CDR Data Privacy

**CRITICAL**: All CDR processing maintains strict privacy standards:

1. **Aggregation**: Site/cell-level only (no individual records)
2. **Temporal**: Monthly aggregation (no real-time tracking)
3. **Storage**: On-site processing, no internet-connected databases
4. **Access**: Trusted personnel only
5. **Ethical Review**: Approved by CODE (Council for Orientation for Development and Ethics)

### Social Media Ethics

1. **Public Data Only**: No scraping of private accounts
2. **Anonymization**: No storage of personal identifiers beyond user IDs
3. **Aggregation**: Analysis at population level, not individual
4. **Purpose**: Research and humanitarian policy only

### Data Security

- Store API credentials in environment variables (never in code)
- Use `.gitignore` for credentials files
- Encrypt sensitive data at rest
- Follow GDPR/data protection regulations

---
## Important Note

This project was originally developed in **2020**, during a period when **Twitter (now X)** offered scraping APIs that allowed cost-effective access to public tweets.  
As of **February 2023**, Twitter discontinued or significantly restricted access to these APIs. The scraping functionality used in this project may therefore no longer be operational under the current API policies.

**End of Documentation**
