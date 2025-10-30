#!/usr/bin/env python3
"""
Sentiment Analysis for Twitter Data

Analyzes sentiment of scraped tweets using:
- Mazajak API for Arabic tweets
- Google Cloud Natural Language API for English tweets

Generates visualizations:
- Word clouds
- Sentiment distribution charts
- Temporal sentiment trends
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

# API Configuration
MAZAJAK_API_URL = os.getenv('MAZAJAK_API_URL', 'https://mazajak.inf.ed.ac.uk:8000/')
GOOGLE_CREDENTIALS = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'path/to/credentials.json')

class TwitterSentimentAnalyzer:
    """
    Sentiment analyzer for Twitter data
    Uses Mazajak for Arabic and Google Cloud NLP for English
    """
    
    def __init__(self):
        """Initialize sentiment analyzers"""
        self.google_client = language_v1.LanguageServiceClient()
        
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
                json={'text': text},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'sentiment': result.get('sentiment', 'neutral'),
                    'score': result.get('score', 0.0),
                    'confidence': result.get('confidence', 0.0),
                    'api': 'mazajak'
                }
        except Exception as e:
            print(f"Mazajak API error: {e}")
        
        return {'sentiment': 'neutral', 'score': 0.0, 'confidence': 0.0, 'api': 'mazajak'}
    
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
                content=text,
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
                'sentiment': sentiment_label,
                'score': sentiment.score,
                'magnitude': sentiment.magnitude,
                'api': 'google_nlp'
            }
        except Exception as e:
            print(f"Google NLP API error: {e}")
        
        return {'sentiment': 'neutral', 'score': 0.0, 'magnitude': 0.0, 'api': 'google_nlp'}
    
    def analyze_tweets(self, tweets: List[Dict]) -> List[Dict]:
        """
        Analyze sentiment for all tweets
        
        Args:
            tweets: List of tweet dictionaries
            
        Returns:
            List of tweets with sentiment analysis added
        """
        print(f"Analyzing sentiment for {len(tweets)} tweets...")
        
        analyzed_tweets = []
        
        for idx, tweet in enumerate(tweets, 1):
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(tweets)} tweets...")
            
            text = tweet.get('text', '')
            lang = tweet.get('lang', 'en')
            
            # Choose appropriate API based on language
            if lang == 'ar':
                sentiment_result = self.analyze_arabic_sentiment(text)
            else:
                sentiment_result = self.analyze_english_sentiment(text)
            
            # Add sentiment to tweet
            tweet_with_sentiment = tweet.copy()
            tweet_with_sentiment.update(sentiment_result)
            analyzed_tweets.append(tweet_with_sentiment)
            
            # Rate limiting
            time.sleep(0.1)
        
        print(f"Sentiment analysis complete!")
        return analyzed_tweets
    
    def load_tweets(self, filepath: str) -> List[Dict]:
        """Load tweets from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def save_analyzed_tweets(self, tweets: List[Dict], filepath: str):
        """Save analyzed tweets to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(tweets, f, indent=2, ensure_ascii=False)
        print(f"Saved analyzed tweets to {filepath}")


class TwitterVisualizer:
    """
    Visualization generator for Twitter sentiment analysis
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
            'http', 'https', 't', 'co', 'rt'
        ])
        
        cleaned_texts = []
        for text in texts:
            # Remove URLs
            text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
            # Remove mentions and hashtags
            text = re.sub(r'@\w+|#', '', text)
            # Remove special characters
            text = re.sub(r'[^\w\s]', '', text)
            # Convert to lowercase
            text = text.lower()
            # Remove stopwords
            words = [word for word in text.split() if word not in stopwords and len(word) > 2]
            cleaned_texts.append(' '.join(words))
        
        return ' '.join(cleaned_texts)
    
    def generate_wordcloud(self, tweets: List[Dict], sentiment: Optional[str] = None):
        """
        Generate word cloud from tweets
        
        Args:
            tweets: List of tweet dictionaries
            sentiment: Filter by sentiment ('positive', 'negative', 'neutral')
        """
        # Filter tweets by sentiment if specified
        if sentiment:
            tweets = [t for t in tweets if t.get('sentiment') == sentiment]
        
        if not tweets:
            print(f"No tweets found for sentiment: {sentiment}")
            return
        
        # Extract text
        texts = [tweet.get('text', '') for tweet in tweets]
        combined_text = self.clean_text_for_wordcloud(texts)
        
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
        
        title = f'Word Cloud - {sentiment.title() if sentiment else "All"} Tweets'
        plt.title(title, fontsize=20, fontweight='bold', pad=20)
        
        filename = f'wordcloud_{sentiment if sentiment else "all"}.png'
        plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Generated word cloud: {filename}")
    
    def plot_sentiment_distribution(self, tweets: List[Dict]):
        """
        Plot sentiment distribution pie chart and bar chart
        
        Args:
            tweets: List of tweet dictionaries with sentiment
        """
        df = pd.DataFrame(tweets)
        sentiment_counts = df['sentiment'].value_counts()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Pie chart
        colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
        pie_colors = [colors.get(s, '#95a5a6') for s in sentiment_counts.index]
        
        ax1.pie(
            sentiment_counts.values,
            labels=sentiment_counts.index,
            autopct='%1.1f%%',
            colors=pie_colors,
            startangle=90,
            textprops={'fontsize': 12, 'fontweight': 'bold'}
        )
        ax1.set_title('Sentiment Distribution', fontsize=16, fontweight='bold', pad=20)
        
        # Bar chart
        bars = ax2.bar(
            sentiment_counts.index,
            sentiment_counts.values,
            color=pie_colors,
            edgecolor='black',
            linewidth=1.5
        )
        
        ax2.set_xlabel('Sentiment', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Number of Tweets', fontsize=12, fontweight='bold')
        ax2.set_title('Tweet Count by Sentiment', fontsize=16, fontweight='bold', pad=20)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom',
                fontsize=12, fontweight='bold'
            )
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated sentiment distribution charts")
    
    def plot_sentiment_timeline(self, tweets: List[Dict]):
        """
        Plot sentiment variation over time
        
        Args:
            tweets: List of tweet dictionaries with sentiment and dates
        """
        df = pd.DataFrame(tweets)
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['date'] = df['created_at'].dt.date
        
        # Aggregate by date and sentiment
        daily_sentiment = df.groupby(['date', 'sentiment']).size().unstack(fill_value=0)
        
        # Plot
        fig, ax = plt.subplots(figsize=(16, 8))
        
        colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}
        
        for sentiment in daily_sentiment.columns:
            ax.plot(
                daily_sentiment.index,
                daily_sentiment[sentiment],
                label=sentiment.title(),
                color=colors.get(sentiment, '#95a5a6'),
                linewidth=2,
                marker='o',
                markersize=4
            )
        
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Tweets', fontsize=12, fontweight='bold')
        ax.set_title('Sentiment Variation Over Time', fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sentiment_timeline.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated sentiment timeline chart")
    
    def plot_sentiment_score_distribution(self, tweets: List[Dict]):
        """
        Plot distribution of sentiment scores
        
        Args:
            tweets: List of tweet dictionaries with sentiment scores
        """
        df = pd.DataFrame(tweets)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot histogram
        ax.hist(
            df['score'],
            bins=50,
            color='#3498db',
            edgecolor='black',
            alpha=0.7
        )
        
        ax.axvline(
            x=0,
            color='red',
            linestyle='--',
            linewidth=2,
            label='Neutral (0)'
        )
        
        ax.set_xlabel('Sentiment Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Distribution of Sentiment Scores', fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/sentiment_score_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated sentiment score distribution chart")
    
    def generate_all_visualizations(self, tweets: List[Dict]):
        """
        Generate all visualizations
        
        Args:
            tweets: List of analyzed tweets
        """
        print(f"\nGenerating visualizations...")
        
        # Word clouds
        self.generate_wordcloud(tweets)  # All tweets
        self.generate_wordcloud(tweets, sentiment='positive')
        self.generate_wordcloud(tweets, sentiment='negative')
        self.generate_wordcloud(tweets, sentiment='neutral')
        
        # Charts
        self.plot_sentiment_distribution(tweets)
        self.plot_sentiment_timeline(tweets)
        self.plot_sentiment_score_distribution(tweets)
        
        print(f"\nAll visualizations saved to {self.output_dir}/")


def main():
    """
    Main execution function
    """
    print("=" * 60)
    print("TWITTER SENTIMENT ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = TwitterSentimentAnalyzer()
    
    # Load most recent tweets
    data_dir = 'data'
    tweet_files = [f for f in os.listdir(data_dir) if f.startswith('tweets_') and f.endswith('.json')]
    
    if not tweet_files:
        print("Error: No tweet files found. Run twitter_scraper.py first.")
        return
    
    # Use most recent file
    latest_file = sorted(tweet_files)[-1]
    filepath = os.path.join(data_dir, latest_file)
    
    print(f"\nLoading tweets from: {filepath}")
    tweets = analyzer.load_tweets(filepath)
    print(f"Loaded {len(tweets)} tweets")
    
    # Analyze sentiment
    print("\n" + "=" * 60)
    print("ANALYZING SENTIMENT")
    print("=" * 60)
    analyzed_tweets = analyzer.analyze_tweets(tweets)
    
    # Save analyzed tweets
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'{data_dir}/tweets_analyzed_{timestamp}.json'
    analyzer.save_analyzed_tweets(analyzed_tweets, output_file)
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    visualizer = TwitterVisualizer(output_dir='visualizations')
    visualizer.generate_all_visualizations(analyzed_tweets)
    
    # Print summary
    df = pd.DataFrame(analyzed_tweets)
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\nTotal tweets analyzed: {len(analyzed_tweets)}")
    print(f"\nSentiment distribution:")
    print(df['sentiment'].value_counts())
    print(f"\nAverage sentiment score: {df['score'].mean():.3f}")
    print(f"\nAnalysis complete!")


if __name__ == '__main__':
    main()
