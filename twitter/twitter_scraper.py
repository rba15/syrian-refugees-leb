#!/usr/bin/env python3
"""
Twitter Scraper for Syrian Refugee Analysis

This script uses the Twitter API to scrape tweets
related to Syrian refugees in Lebanon. For reference purposes only.

Keywords focus:
- Syrian refugees
- Incidents, security, violence
- Employment, economic conditions
- Shelter, displacement
"""

import tweepy
import json
import csv
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time

# Twitter API Credentials
CONSUMER_KEY = os.getenv('TWITTER_CONSUMER_KEY', 'your_consumer_key')
CONSUMER_SECRET = os.getenv('TWITTER_CONSUMER_SECRET', 'your_consumer_secret')
ACCESS_TOKEN = os.getenv('TWITTER_ACCESS_TOKEN', 'your_access_token')
ACCESS_TOKEN_SECRET = os.getenv('TWITTER_ACCESS_TOKEN_SECRET', 'your_access_token_secret')

class TwitterScraper:
    """
    Scraper for Twitter data related to Syrian refugees in Lebanon
    """
    
    def __init__(self):
        """Initialize Twitter API authentication"""
        auth = tweepy.OAuthHandler(CONSUMER_KEY, CONSUMER_SECRET)
        auth.set_access_token(ACCESS_TOKEN, ACCESS_TOKEN_SECRET)
        self.api = tweepy.API(auth, wait_on_rate_limit=True)
        
    def build_search_queries(self) -> List[str]:
        """
        Build search queries for different refugee-related topics
        
        Returns:
            List of search query strings
        """
        # Keywords from the project document
        keywords = [
            # Security-related
            '(syrian OR refugee) (incident OR discontent OR violence OR assault OR explosion) profile_country:LB -is:retweet lang:en',
            '(syrian OR refugee) (security OR crime OR conflict) profile_country:LB -is:retweet lang:en',
            
            # Economic-related
            '(syrian OR refugee) (employment OR job OR work OR unemployment) profile_country:LB -is:retweet lang:en',
            '(syrian OR refugee) (poverty OR humanitarian OR aid OR assistance) profile_country:LB -is:retweet lang:en',
            
            # Shelter-related
            '(syrian OR refugee) (shelter OR camp OR displacement OR housing) profile_country:LB -is:retweet lang:en',
            '(syrian OR refugee) (expulsion OR eviction OR return) profile_country:LB -is:retweet lang:en',
            
            # General
            '(syrian refugee) (lebanon OR lebanese) -is:retweet lang:en',
            
            # Arabic queries
            '(لاجئ OR سوري OR سورية) (لبنان) -is:retweet lang:ar',
        ]
        
        return keywords
    
    def scrape_tweets(
        self,
        query: str,
        max_tweets: int = 500,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Dict]:
        """
        Scrape tweets for a given query
        
        Args:
            query: Twitter search query string
            max_tweets: Maximum number of tweets to retrieve
            start_date: Start date for tweet search
            end_date: End date for tweet search
            
        Returns:
            List of tweet dictionaries
        """
        tweets_data = []
        
        try:
            for tweet in tweepy.Cursor(
                self.api.search_tweets,
                q=query,
                lang='en',
                tweet_mode='extended',
                count=100
            ).items(max_tweets):
                
                # Filter by date if specified
                if start_date and tweet.created_at < start_date:
                    continue
                if end_date and tweet.created_at > end_date:
                    continue
                
                tweet_dict = {
                    'tweet_id': tweet.id_str,
                    'created_at': tweet.created_at.isoformat(),
                    'text': tweet.full_text if hasattr(tweet, 'full_text') else tweet.text,
                    'user_id': tweet.user.id_str,
                    'user_name': tweet.user.screen_name,
                    'user_followers': tweet.user.followers_count,
                    'user_location': tweet.user.location,
                    'retweet_count': tweet.retweet_count,
                    'favorite_count': tweet.favorite_count,
                    'lang': tweet.lang,
                    'query': query,
                    'hashtags': [tag['text'] for tag in tweet.entities.get('hashtags', [])],
                    'mentions': [mention['screen_name'] for mention in tweet.entities.get('user_mentions', [])],
                }
                
                tweets_data.append(tweet_dict)
                
                # Rate limiting pause
                time.sleep(0.1)
                
        except tweepy.TweepyException as e:
            print(f"Error scraping tweets for query '{query}': {e}")
        
        return tweets_data
    
    def scrape_all_topics(
        self,
        max_tweets_per_query: int = 500,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Dict]:
        """
        Scrape tweets for all predefined topics
        
        Args:
            max_tweets_per_query: Maximum tweets per query
            start_date: Start date for search
            end_date: End date for search
            
        Returns:
            List of all scraped tweets
        """
        all_tweets = []
        queries = self.build_search_queries()
        
        print(f"Scraping {len(queries)} topic queries...")
        
        for idx, query in enumerate(queries, 1):
            print(f"\nQuery {idx}/{len(queries)}: {query[:50]}...")
            tweets = self.scrape_tweets(query, max_tweets_per_query, start_date, end_date)
            print(f"Retrieved {len(tweets)} tweets")
            all_tweets.extend(tweets)
            
            # Rate limiting between queries
            time.sleep(1)
        
        return all_tweets
    
    def save_to_json(self, tweets: List[Dict], filename: str):
        """Save tweets to JSON file"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(tweets, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(tweets)} tweets to {filename}")
    
    def save_to_csv(self, tweets: List[Dict], filename: str):
        """Save tweets to CSV file"""
        if not tweets:
            print("No tweets to save")
            return
        
        # Get all unique keys from tweets
        fieldnames = list(tweets[0].keys())
        
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for tweet in tweets:
                # Convert lists to strings for CSV
                tweet_copy = tweet.copy()
                tweet_copy['hashtags'] = ','.join(tweet_copy.get('hashtags', []))
                tweet_copy['mentions'] = ','.join(tweet_copy.get('mentions', []))
                writer.writerow(tweet_copy)
        
        print(f"Saved {len(tweets)} tweets to {filename}")


def main():
    """
    Main execution function
    """
    # Initialize scraper
    scraper = TwitterScraper()
    
    # Define date range (example: 2016-2019 as per project)
    start_date = datetime(2016, 1, 1)
    end_date = datetime(2019, 12, 31)
    
    # Scrape tweets
    print("Starting Twitter scraping for Syrian refugee analysis...")
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    
    tweets = scraper.scrape_all_topics(
        max_tweets_per_query=500,
        start_date=start_date,
        end_date=end_date
    )
    
    print(f"\nTotal tweets collected: {len(tweets)}")
    
    # Save results
    output_dir = 'data'
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scraper.save_to_json(tweets, f'{output_dir}/tweets_{timestamp}.json')
    scraper.save_to_csv(tweets, f'{output_dir}/tweets_{timestamp}.csv')
    
    print("\nScraping completed successfully!")
    print(f"\nNext step: Run sentiment_analysis.py to analyze sentiment of {len(tweets)} tweets")


if __name__ == '__main__':
    main()
