# Twitter Analysis Scripts

Comprehensive Twitter scraping and sentiment analysis for Syrian refugee research in Lebanon.

## Scripts

### 1. twitter_scraper.py
**Purpose**: Scrape tweets using Twitter API

**Features**:
- Multiple search queries (security, economic, shelter topics)
- English and Arabic language support
- Filters out retweets
- Exports to JSON and CSV

**Usage**:
```bash
# Set environment variables
export TWITTER_CONSUMER_KEY="your_key"
export TWITTER_CONSUMER_SECRET="your_secret"
export TWITTER_ACCESS_TOKEN="your_token"
export TWITTER_ACCESS_TOKEN_SECRET="your_token_secret"

# Run scraper
python twitter_scraper.py
```

**Output**: `data/tweets_TIMESTAMP.json`, `data/tweets_TIMESTAMP.csv`

---

### 2. sentiment_analysis.py
**Purpose**: Analyze sentiment of scraped tweets using Mazajak (Arabic) and Google Cloud NLP (English)

**Features**:
- Language detection
- Mazajak API integration for Arabic
- Google Cloud Natural Language API for English
- Word cloud generation (overall and by sentiment)
- Sentiment distribution charts
- Temporal sentiment trends
- Sentiment score distributions

**Usage**:
```bash
# Set Google Cloud credentials
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"

# Run analysis
python sentiment_analysis.py
```

**Output**: 
- `data/tweets_analyzed_TIMESTAMP.json`
- `visualizations/wordcloud_*.png`
- `visualizations/sentiment_*.png`

---

### 3. compare_with_ground_truth.py
**Purpose**: Compare Twitter-derived indicators with ground truth economic data using multivariate linear regression

**Features**:
- Loads analyzed Twitter data
- Merges with ground truth economic surveys (VASyR, CASLFS)
- Performs multivariate linear regression
- Calculates R², RMSE, MAE, cross-validation scores
- Feature importance analysis
- Comprehensive visualizations

**Usage**:
```bash
# Ensure ground_truth_economic_data.csv exists in data/
python compare_with_ground_truth.py
```

**Output**:
- `visualizations/regression/regression_*.png`
- `visualizations/regression/summary_report.csv`

---

## Installation

```bash
cd twitter
pip install -r requirements.txt
```

## Workflow

1. **Scrape tweets**: `python twitter_scraper.py`
2. **Analyze sentiment**: `python sentiment_analysis.py`
3. **Compare with ground truth**: `python compare_with_ground_truth.py`

## Ground Truth Data Format

Expected CSV format for `data/ground_truth_economic_data.csv`:

```csv
period,unemployment_rate,poverty_rate,average_income,humanitarian_aid
2016-01,25.5,65.2,450.0,125000
2016-02,26.1,66.0,445.0,130000
...
```

## API Requirements

1. **Twitter API **
   - Consumer Key & Secret
   - Access Token & Secret

2. **Google Cloud Natural Language API**
   - Service account credentials JSON
   - Natural Language API enabled

3. **Mazajak API** (optional, for Arabic sentiment)
   - API endpoint: https://mazajak.inf.ed.ac.uk:8000/

## Notes

- Twitter API is deprecated; scripts are for reference
- Consider migrating to Twitter API v2
- Word clouds automatically filter common stopwords
- Visualizations use color coding: green=positive, red=negative, blue=neutral
