#!/usr/bin/env python3
"""
Sentiment Analysis for GDELT Data

Analyzes sentiment of GDELT articles and events using:
- Mazajak API for Arabic articles
- Google Cloud Natural Language API for English articles
- Enhances existing GDELT tone scores

Generates visualizations:
- Word clouds
- Sentiment distribution charts
- Temporal sentiment trends
- Geographic sentiment mapping
"""

import json
import os
import pandas as pd
import requests
from google.cloud import language_v1
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np
from datetime import datetime
import time
from collections import Counter
import re
from langdetect import detect, LangDetectException

# API Configuration
MAZAJAK_API_URL = os.getenv('MAZAJAK_API_URL', 'https://mazajak.inf.ed.ac.uk:8000/')
GOOGLE_CREDENTIALS = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'path/to/credentials.json')

class GDELTSentimentAnalyzer:
    """
    Sentiment analyzer for GDELT data
    Uses Mazajak for Arabic and Google Cloud NLP for English
    """
    
    def __init__(self):
        """Initialize sentiment analyzers"""
        self.google_client = language_v1.LanguageServiceClient()
        
    def detect_language(self, text: str) -> str:
        """
        Detect language of text
        
        Args:
            text: Text to analyze
            
        Returns:
            Language code (e.g., 'en', 'ar')
        """
        try:
            return detect(text)
        except LangDetectException:
            return 'unknown'
    
    def analyze_arabic_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment using Mazajak API for Arabic text
        
        Args:
            text: Arabic text to analyze
            
        Returns:
            Dictionary with sentiment results
        """
        try:
            response = requests.post(
                MAZAJAK_API_URL,
                json={'text': text[:1000]},  # Limit length
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'api_sentiment': result.get('sentiment', 'neutral'),
                    'api_score': result.get('score', 0.0),
                    'api_confidence': result.get('confidence', 0.0),
                    'sentiment_api': 'mazajak'
                }
        except Exception as e:
            print(f"Mazajak API error: {e}")
        
        return {
            'api_sentiment': 'neutral',
            'api_score': 0.0,
            'api_confidence': 0.0,
            'sentiment_api': 'mazajak'
        }
    
    def analyze_english_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment using Google Cloud Natural Language API
        
        Args:
            text: English text to analyze
            
        Returns:
            Dictionary with sentiment results
        """
        try:
            document = language_v1.Document(
                content=text[:1000],  # Limit length
                type_=language_v1.Document.Type.PLAIN_TEXT
            )
            
            sentiment = self.google_client.analyze_sentiment(
                request={'document': document}
            ).document_sentiment
            
            # Classify sentiment based on score
            if sentiment.score > 0.25:
                sentiment_label = 'positive'
            elif sentiment.score < -0.25:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            return {
                'api_sentiment': sentiment_label,
                'api_score': sentiment.score,
                'api_magnitude': sentiment.magnitude,
                'sentiment_api': 'google_nlp'
            }
        except Exception as e:
            print(f"Google NLP API error: {e}")
        
        return {
            'api_sentiment': 'neutral',
            'api_score': 0.0,
            'api_magnitude': 0.0,
            'sentiment_api': 'google_nlp'
        }
    
    def analyze_articles(self, articles: pd.DataFrame, text_column: str = 'DocumentIdentifier') -> pd.DataFrame:
        """
        Analyze sentiment for all articles
        
        Args:
            articles: DataFrame with GDELT articles
            text_column: Column containing text or URLs
            
        Returns:
            DataFrame with sentiment analysis added
        """
        print(f"Analyzing sentiment for {len(articles)} articles...")
        
        analyzed_articles = []
        
        for idx, row in articles.iterrows():
            if idx % 100 == 0 and idx > 0:
                print(f"Processed {idx}/{len(articles)} articles...")
            
            # Extract text (use themes/locations as proxy if no full text)
            text = ''
            if 'V2Themes' in row and pd.notna(row['V2Themes']):
                text += str(row['V2Themes']) + ' '
            if 'V2Locations' in row and pd.notna(row['V2Locations']):
                text += str(row['V2Locations'])
            
            if not text or len(text) < 10:
                # Skip if no meaningful text
                row_dict = row.to_dict()
                row_dict['api_sentiment'] = 'neutral'
                row_dict['api_score'] = 0.0
                row_dict['language'] = 'unknown'
                row_dict['sentiment_api'] = 'none'
                analyzed_articles.append(row_dict)
                continue
            
            # Detect language
            lang = self.detect_language(text)
            
            # Choose appropriate API based on language
            if lang == 'ar':
                sentiment_result = self.analyze_arabic_sentiment(text)
            else:
                sentiment_result = self.analyze_english_sentiment(text)
            
            # Add sentiment to article
            row_dict = row.to_dict()
            row_dict['language'] = lang
            row_dict.update(sentiment_result)
            analyzed_articles.append(row_dict)
            
            # Rate limiting
            time.sleep(0.1)
        
        print(f"Sentiment analysis complete!")
        return pd.DataFrame(analyzed_articles)
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load GDELT data from JSON or CSV file"""
        if filepath.endswith('.json'):
            return pd.read_json(filepath)
        else:
            return pd.read_csv(filepath)
    
    def save_analyzed_data(self, df: pd.DataFrame, filepath: str):
        """Save analyzed data to file"""
        if filepath.endswith('.json'):
            df.to_json(filepath, orient='records', indent=2, force_ascii=False)
        else:
            df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"Saved analyzed data to {filepath}")


class GDELTVisualizer:
    """
    Visualization generator for GDELT sentiment analysis
    """
    
    def __init__(self, output_dir: str = 'visualizations'):
        """Initialize visualizer"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def clean_text_for_wordcloud(self, texts: List[str]) -> str:
        """
        Clean and prepare text for word cloud
        
        Args:
            texts: List of text strings
            
        Returns:
            Combined cleaned text
        """
        # Common stopwords
        stopwords = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'is', 'was', 'are', 'been', 'be', 'have', 'has', 'had',
            'syrian', 'syria', 'refugee', 'refugees', 'lebanon', 'lebanese',
            'http', 'https', 'www', 'com'
        ])
        
        cleaned_texts = []
        for text in texts:
            if pd.isna(text):
                continue
            # Remove URLs
            text = re.sub(r'http\S+|www\S+|https\S+', '', str(text), flags=re.MULTILINE)
            # Remove special characters
            text = re.sub(r'[^\w\s]', '', text)
            # Convert to lowercase
            text = text.lower()
            # Remove stopwords
            words = [word for word in text.split() if word not in stopwords and len(word) > 3]
            cleaned_texts.append(' '.join(words))
        
        return ' '.join(cleaned_texts)
    
    def generate_wordcloud(self, df: pd.DataFrame, sentiment: Optional[str] = None, text_column: str = 'V2Themes'):
        """
        Generate word cloud from GDELT data
        
        Args:
            df: DataFrame with GDELT data
            sentiment: Filter by sentiment ('positive', 'negative', 'neutral')
            text_column: Column containing text data
        """
        # Filter by sentiment if specified
        if sentiment:
            # Use API sentiment if available, otherwise fall back to GDELT tone
            if 'api_sentiment' in df.columns:
                filtered_df = df[df['api_sentiment'] == sentiment]
            else:
                filtered_df = df[df['Sentiment'] == sentiment.title()]
        else:
            filtered_df = df
        
        if len(filtered_df) == 0:
            print(f"No articles found for sentiment: {sentiment}")
            return
        
        # Extract text
        texts = filtered_df[text_column].dropna().tolist()
        combined_text = self.clean_text_for_wordcloud(texts)
        
        if not combined_text:
            print(f"No valid text found for word cloud")
            return
        
        # Generate word cloud
        wordcloud = WordCloud(
            width=1600,
            height=800,
            background_color='white',
            colormap='viridis' if not sentiment else (
                'Greens' if sentiment == 'positive' else 
                'Reds' if sentiment == 'negative' else 'Blues'
            ),
            max_words=100,
            relative_scaling=0.5,
            normalize_plurals=True
        ).generate(combined_text)
        
        # Plot
        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        
        title = f'Word Cloud - {sentiment.title() if sentiment else "All"} Articles'
        plt.title(title, fontsize=20, fontweight='bold', pad=20)
        
        filename = f'wordcloud_{sentiment if sentiment else "all"}.png'
        plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Generated word cloud: {filename}")
    
    def plot_sentiment_distribution(self, df: pd.DataFrame):
        """
        Plot sentiment distribution comparing GDELT tone and API sentiment
        
        Args:
            df: DataFrame with sentiment data
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        colors = {'positive': '#2ecc71', 'Positive': '#2ecc71',
                  'negative': '#e74c3c', 'Negative': '#e74c3c',
                  'neutral': '#95a5a6', 'Neutral': '#95a5a6'}
        
        # GDELT Tone sentiment
        if 'Sentiment' in df.columns:
            sentiment_counts = df['Sentiment'].value_counts()
            pie_colors = [colors.get(s, '#95a5a6') for s in sentiment_counts.index]
            
            axes[0].pie(
                sentiment_counts.values,
                labels=sentiment_counts.index,
                autopct='%1.1f%%',
                colors=pie_colors,
                startangle=90,
                textprops={'fontsize': 11, 'fontweight': 'bold'}
            )
            axes[0].set_title('GDELT Tone Sentiment', fontsize=14, fontweight='bold', pad=15)
        
        # API sentiment
        if 'api_sentiment' in df.columns:
            api_sentiment_counts = df['api_sentiment'].value_counts()
            api_pie_colors = [colors.get(s, '#95a5a6') for s in api_sentiment_counts.index]
            
            axes[1].pie(
                api_sentiment_counts.values,
                labels=api_sentiment_counts.index,
                autopct='%1.1f%%',
                colors=api_pie_colors,
                startangle=90,
                textprops={'fontsize': 11, 'fontweight': 'bold'}
            )
            axes[1].set_title('API Sentiment Analysis', fontsize=14, fontweight='bold', pad=15)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated sentiment distribution charts")
    
    def plot_sentiment_timeline(self, df: pd.DataFrame, date_column: str = 'Date'):
        """
        Plot sentiment variation over time
        
        Args:
            df: DataFrame with sentiment and dates
            date_column: Name of date column
        """
        if date_column not in df.columns:
            # Try to parse from SQLDATE or DATE
            if 'SQLDATE' in df.columns:
                df['Date'] = pd.to_datetime(df['SQLDATE'], format='%Y%m%d')
            elif 'DATE' in df.columns:
                df['Date'] = pd.to_datetime(df['DATE'])
            else:
                print("No date column found")
                return
            date_column = 'Date'
        
        df[date_column] = pd.to_datetime(df[date_column])
        df['date_only'] = df[date_column].dt.date
        
        # Use API sentiment if available
        sentiment_col = 'api_sentiment' if 'api_sentiment' in df.columns else 'Sentiment'
        
        # Aggregate by date and sentiment
        daily_sentiment = df.groupby(['date_only', sentiment_col]).size().unstack(fill_value=0)
        
        # Plot
        fig, ax = plt.subplots(figsize=(16, 8))
        
        colors = {'positive': '#2ecc71', 'Positive': '#2ecc71',
                  'negative': '#e74c3c', 'Negative': '#e74c3c',
                  'neutral': '#95a5a6', 'Neutral': '#95a5a6'}
        
        for sentiment in daily_sentiment.columns:
            ax.plot(
                daily_sentiment.index,
                daily_sentiment[sentiment],
                label=str(sentiment).title(),
                color=colors.get(sentiment, '#95a5a6'),
                linewidth=2,
                marker='o',
                markersize=4
            )
        
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Articles', fontsize=12, fontweight='bold')
        ax.set_title('Sentiment Variation Over Time', fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sentiment_timeline.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated sentiment timeline chart")
    
    def plot_tone_score_distribution(self, df: pd.DataFrame):
        """
        Plot distribution of GDELT tone scores and API scores
        
        Args:
            df: DataFrame with tone scores
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # GDELT Tone
        if 'Tone' in df.columns or 'AvgTone' in df.columns:
            tone_col = 'Tone' if 'Tone' in df.columns else 'AvgTone'
            axes[0].hist(
                df[tone_col].dropna(),
                bins=50,
                color='#3498db',
                edgecolor='black',
                alpha=0.7
            )
            axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral (0)')
            axes[0].set_xlabel('GDELT Tone Score', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
            axes[0].set_title('GDELT Tone Distribution', fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        
        # API Score
        if 'api_score' in df.columns:
            axes[1].hist(
                df['api_score'].dropna(),
                bins=50,
                color='#9b59b6',
                edgecolor='black',
                alpha=0.7
            )
            axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral (0)')
            axes[1].set_xlabel('API Sentiment Score', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
            axes[1].set_title('API Sentiment Distribution', fontsize=14, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/tone_score_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated tone score distribution charts")
    
    def generate_all_visualizations(self, df: pd.DataFrame):
        """
        Generate all visualizations
        
        Args:
            df: Analyzed GDELT DataFrame
        """
        print(f"\nGenerating visualizations...")
        
        # Word clouds
        if 'V2Themes' in df.columns:
            self.generate_wordcloud(df)  # All articles
            self.generate_wordcloud(df, sentiment='positive')
            self.generate_wordcloud(df, sentiment='negative')
            self.generate_wordcloud(df, sentiment='neutral')
        
        # Charts
        self.plot_sentiment_distribution(df)
        self.plot_sentiment_timeline(df)
        self.plot_tone_score_distribution(df)
        
        print(f"\nAll visualizations saved to {self.output_dir}/")


def main():
    """
    Main execution function
    """
    print("=" * 60)
    print("GDELT SENTIMENT ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = GDELTSentimentAnalyzer()
    
    # Load most recent GDELT data
    data_dir = 'data'
    
    # Check for GKG files (more detailed than events)
    gkg_files = [f for f in os.listdir(data_dir) if f.startswith('gkg_') and (f.endswith('.json') or f.endswith('.csv'))]
    
    if not gkg_files:
        print("Error: No GDELT files found. Run gdelt_scraper.py first.")
        return
    
    # Use most recent file
    latest_file = sorted(gkg_files)[-1]
    filepath = os.path.join(data_dir, latest_file)
    
    print(f"\nLoading GDELT data from: {filepath}")
    df = analyzer.load_data(filepath)
    print(f"Loaded {len(df)} records")
    
    # Analyze sentiment
    print("\n" + "=" * 60)
    print("ANALYZING SENTIMENT")
    print("=" * 60)
    analyzed_df = analyzer.analyze_articles(df)
    
    # Save analyzed data
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'{data_dir}/gkg_analyzed_{timestamp}.csv'
    analyzer.save_analyzed_data(analyzed_df, output_file)
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    visualizer = GDELTVisualizer(output_dir='visualizations')
    visualizer.generate_all_visualizations(analyzed_df)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\nTotal articles analyzed: {len(analyzed_df)}")
    
    if 'api_sentiment' in analyzed_df.columns:
        print(f"\nAPI Sentiment distribution:")
        print(analyzed_df['api_sentiment'].value_counts())
    
    if 'Sentiment' in analyzed_df.columns:
        print(f"\nGDELT Tone Sentiment distribution:")
        print(analyzed_df['Sentiment'].value_counts())
    
    print(f"\nAnalysis complete!")


if __name__ == '__main__':
    main()
