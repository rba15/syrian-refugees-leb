#!/usr/bin/env python3
"""
GDELT Scraper using Google BigQuery

This script queries the GDELT database via Google BigQuery to extract
events and articles related to Syrian refugees in Lebanon.

GDELT provides:
- Global news coverage
- Event coding (CAMEO event codes)
- Sentiment analysis (tone)
- Geographic tagging
"""

from google.cloud import bigquery
import pandas as pd
import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup
import time

# Google Cloud credentials
GCP_PROJECT_ID = os.getenv('GCP_PROJECT_ID', 'your-project-id')
GCP_CREDENTIALS_PATH = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'path/to/credentials.json')

class GDELTScraper:
    """
    Scraper for GDELT data via Google BigQuery
    Focuses on Syrian refugee events in Lebanon
    """
    
    def __init__(self):
        """Initialize BigQuery client"""
        self.client = bigquery.Client(project=GCP_PROJECT_ID)
        self.dataset_id = 'gdelt-bq'
        
    def build_events_query(
        self,
        start_date: str,
        end_date: str,
        actor_codes: Optional[List[str]] = None
    ) -> str:
        """
        Build SQL query for GDELT events table
        
        Args:
            start_date: Start date in YYYYMMDD format
            end_date: End date in YYYYMMDD format
            actor_codes: List of actor country codes (e.g., ['SYR', 'LEB'])
            
        Returns:
            SQL query string
        """
        actor_filter = "('SYR', 'LEB')" if not actor_codes else str(tuple(actor_codes))
        
        query = f"""
        SELECT
            GLOBALEVENTID,
            SQLDATE,
            MonthYear,
            Year,
            FractionDate,
            Actor1Code,
            Actor1Name,
            Actor1CountryCode,
            Actor2Code,
            Actor2Name,
            Actor2CountryCode,
            IsRootEvent,
            EventCode,
            EventBaseCode,
            EventRootCode,
            QuadClass,
            GoldsteinScale,
            NumMentions,
            NumSources,
            NumArticles,
            AvgTone,
            Actor1Geo_Type,
            Actor1Geo_FullName,
            Actor1Geo_CountryCode,
            Actor1Geo_Lat,
            Actor1Geo_Long,
            Actor2Geo_Type,
            Actor2Geo_FullName,
            Actor2Geo_CountryCode,
            Actor2Geo_Lat,
            Actor2Geo_Long,
            ActionGeo_Type,
            ActionGeo_FullName,
            ActionGeo_CountryCode,
            ActionGeo_Lat,
            ActionGeo_Long,
            SOURCEURL
        FROM
            `gdelt-bq.gdeltv2.events`
        WHERE
            DATE(_PARTITIONTIME) BETWEEN '{start_date}' AND '{end_date}'
            AND (
                (Actor1CountryCode IN {actor_filter} OR Actor2CountryCode IN {actor_filter})
                OR (ActionGeo_CountryCode = 'LEB')
            )
            AND (
                -- Keywords for Syrian refugees
                LOWER(Actor1Name) LIKE '%refugee%'
                OR LOWER(Actor1Name) LIKE '%syria%'
                OR LOWER(Actor2Name) LIKE '%refugee%'
                OR LOWER(Actor2Name) LIKE '%syria%'
            )
        ORDER BY
            SQLDATE DESC
        """
        
        return query
    
    def build_gkg_query(
        self,
        start_date: str,
        end_date: str,
        keywords: Optional[List[str]] = None
    ) -> str:
        """
        Build SQL query for GDELT Global Knowledge Graph (GKG)
        
        Args:
            start_date: Start date in YYYYMMDD format
            end_date: End date in YYYYMMDD format
            keywords: List of keywords to search for
            
        Returns:
            SQL query string
        """
        # Default keywords related to Syrian refugees
        if not keywords:
            keywords = [
                'syrian refugee',
                'syria refugee',
                'refugee lebanon',
                'displacement',
                'humanitarian crisis',
                'refugee camp'
            ]
        
        keyword_conditions = ' OR '.join([
            f"LOWER(V2Themes) LIKE '%{kw.lower()}%'" for kw in keywords
        ])
        
        query = f"""
        SELECT
            GKGRECORDID,
            DATE,
            SourceCollectionIdentifier,
            SourceCommonName,
            DocumentIdentifier,
            V2Counts,
            V2Themes,
            V2Locations,
            V2Persons,
            V2Organizations,
            V2Tone,
            V2Dates,
            V2GCAM,
            V2SharingImage,
            V2RelatedImages,
            V2SocialImageEmbeds,
            V2SocialVideoEmbeds,
            V2Quotations,
            V2AllNames,
            V2Amounts,
            V2TranslationInfo,
            V2ExtrasXML
        FROM
            `gdelt-bq.gdeltv2.gkg`
        WHERE
            DATE(_PARTITIONTIME) BETWEEN '{start_date}' AND '{end_date}'
            AND (
                {keyword_conditions}
                OR LOWER(V2Locations) LIKE '%lebanon%'
            )
        ORDER BY
            DATE DESC
        LIMIT 10000
        """
        
        return query
    
    def query_events(
        self,
        start_date: str,
        end_date: str,
        actor_codes: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Query GDELT events data
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            actor_codes: List of actor country codes
            
        Returns:
            DataFrame with events data
        """
        query = self.build_events_query(start_date, end_date, actor_codes)
        
        print(f"Querying GDELT events from {start_date} to {end_date}...")
        
        try:
            query_job = self.client.query(query)
            df = query_job.to_dataframe()
            print(f"Retrieved {len(df)} events")
            return df
        except Exception as e:
            print(f"Error querying events: {e}")
            return pd.DataFrame()
    
    def query_gkg(
        self,
        start_date: str,
        end_date: str,
        keywords: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Query GDELT Global Knowledge Graph
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            keywords: List of keywords
            
        Returns:
            DataFrame with GKG data
        """
        query = self.build_gkg_query(start_date, end_date, keywords)
        
        print(f"Querying GDELT GKG from {start_date} to {end_date}...")
        
        try:
            query_job = self.client.query(query)
            df = query_job.to_dataframe()
            print(f"Retrieved {len(df)} GKG records")
            return df
        except Exception as e:
            print(f"Error querying GKG: {e}")
            return pd.DataFrame()
    
    def extract_article_content(self, url: str) -> Optional[str]:
        """
        Extract article content from URL
        
        Args:
            url: Article URL
            
        Returns:
            Article text content or None
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
        
        except Exception as e:
            # print(f"Error extracting content from {url}: {e}")
            return None
    
    def process_events_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process and enrich events data
        
        Args:
            df: Raw events DataFrame
            
        Returns:
            Processed DataFrame
        """
        if df.empty:
            return df
        
        # Convert date format
        df['Date'] = pd.to_datetime(df['SQLDATE'], format='%Y%m%d')
        
        # Categorize events by QuadClass
        quad_mapping = {
            1: 'Verbal Cooperation',
            2: 'Material Cooperation',
            3: 'Verbal Conflict',
            4: 'Material Conflict'
        }
        df['EventCategory'] = df['QuadClass'].map(quad_mapping)
        
        # Classify sentiment based on AvgTone (pre-existing GDELT tone)
        df['Sentiment'] = df['AvgTone'].apply(
            lambda x: 'Positive' if x > 2 else ('Negative' if x < -2 else 'Neutral')
        )
        
        # Extract district/region from geography
        df['District'] = df['ActionGeo_FullName'].apply(
            lambda x: x.split(',')[0] if pd.notna(x) else None
        )
        
        # Store for sentiment analysis later
        df['text_content'] = None  # Placeholder for article content
        df['language'] = None  # Placeholder for language detection
        
        return df
    
    def process_gkg_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process and extract key information from GKG data
        
        Args:
            df: Raw GKG DataFrame
            
        Returns:
            Processed DataFrame
        """
        if df.empty:
            return df
        
        # Parse V2Tone (format: tone,positive,negative,polarity,activity,self/group)
        if 'V2Tone' in df.columns:
            tone_split = df['V2Tone'].str.split(',', expand=True)
            df['Tone'] = pd.to_numeric(tone_split[0], errors='coerce')
            df['PositiveScore'] = pd.to_numeric(tone_split[1], errors='coerce')
            df['NegativeScore'] = pd.to_numeric(tone_split[2], errors='coerce')
            df['Polarity'] = pd.to_numeric(tone_split[3], errors='coerce')
        
        # Classify sentiment (pre-existing GDELT tone)
        df['Sentiment'] = df['Tone'].apply(
            lambda x: 'Positive' if x > 2 else ('Negative' if x < -2 else 'Neutral')
        )
        
        # Store for sentiment analysis later
        df['text_content'] = None
        df['language'] = None
        
        return df
    
    def save_results(self, df: pd.DataFrame, filename: str, format: str = 'csv'):
        """
        Save results to file
        
        Args:
            df: DataFrame to save
            filename: Output filename
            format: File format ('csv' or 'json')
        """
        if df.empty:
            print("No data to save")
            return
        
        os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
        
        if format == 'csv':
            df.to_csv(filename, index=False, encoding='utf-8')
        elif format == 'json':
            df.to_json(filename, orient='records', indent=2, force_ascii=False)
        
        print(f"Saved {len(df)} records to {filename}")


def main():
    """
    Main execution function
    """
    # Initialize scraper
    scraper = GDELTScraper()
    
    # Define date range (example: 2016-2019)
    start_date = '2016-01-01'
    end_date = '2019-12-31'
    
    print("Starting GDELT data extraction...")
    print(f"Date range: {start_date} to {end_date}\n")
    
    # Query events
    print("=" * 50)
    print("QUERYING GDELT EVENTS")
    print("=" * 50)
    events_df = scraper.query_events(start_date, end_date, actor_codes=['SYR', 'LEB'])
    
    if not events_df.empty:
        events_df = scraper.process_events_data(events_df)
        output_dir = 'data'
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        scraper.save_results(events_df, f'{output_dir}/events_{timestamp}.csv', format='csv')
        scraper.save_results(events_df, f'{output_dir}/events_{timestamp}.json', format='json')
    
    # Query GKG
    print("\n" + "=" * 50)
    print("QUERYING GDELT GLOBAL KNOWLEDGE GRAPH")
    print("=" * 50)
    
    keywords = [
        'syrian refugee',
        'refugee camp',
        'displacement',
        'humanitarian',
        'asylum seeker',
        'migration crisis'
    ]
    
    gkg_df = scraper.query_gkg(start_date, end_date, keywords=keywords)
    
    if not gkg_df.empty:
        gkg_df = scraper.process_gkg_data(gkg_df)
        scraper.save_results(gkg_df, f'{output_dir}/gkg_{timestamp}.csv', format='csv')
        scraper.save_results(gkg_df, f'{output_dir}/gkg_{timestamp}.json', format='json')
    
    print("\n" + "=" * 50)
    print("GDELT extraction completed!")
    print("=" * 50)
    print(f"\nEvents collected: {len(events_df)}")
    print(f"GKG records collected: {len(gkg_df)}")
    print(f"\nNext step: Run sentiment_analysis.py to perform detailed sentiment analysis")


if __name__ == '__main__':
    main()
