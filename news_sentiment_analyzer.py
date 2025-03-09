import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import time
import os
import re
import json
import math
import sys

# Set environment variable to work around protobuf issue
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Configuration
OUTPUT_DIR = "data"
SENTIMENT_FILENAME = "news_sentiment.csv"
CHECK_INTERVAL = 3600  # Check for new news every hour (in seconds)
HALF_LIFE = 48  # Half-life in hours for exponential decay

# Event type weights
EVENT_WEIGHTS = {
    "war": 0.9,
    "crisis": 0.9,
    "conflict": 0.9,
    "inflation": 0.7,
    "cpi": 0.7,
    "interest_rate": 0.6,
    "fed": 0.6,
    "fomc": 0.6,
    "central_bank": 0.6,
    "gold": 0.5,  # Base weight for general gold news
    "default": 0.3  # Default weight for other news
}

# Keywords for event type classification
EVENT_KEYWORDS = {
    "war": ["war", "military", "attack", "invasion", "conflict", "troops", "missile", "bomb"],
    "crisis": ["crisis", "emergency", "disaster", "collapse", "crash", "panic", "turmoil"],
    "inflation": ["inflation", "cpi", "consumer price", "price index", "rising prices"],
    "interest_rate": ["interest rate", "fed", "federal reserve", "central bank", "monetary policy", "fomc", "rate hike", "rate cut"],
    "gold": ["gold", "bullion", "precious metal", "xau", "gold price", "gold market"]
}

def ensure_output_dir():
    """Create output directory if it doesn't exist"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

# Try to import transformers with error handling
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    from torch.nn.functional import softmax
    TRANSFORMERS_AVAILABLE = True
    print("Successfully imported transformers library")
except Exception as e:
    print(f"Warning: Could not import transformers library: {e}")
    print("Will use rule-based sentiment analysis instead.")
    TRANSFORMERS_AVAILABLE = False

try:
    from newsapi import NewsApiClient
    NEWSAPI_AVAILABLE = True
except Exception as e:
    print(f"Warning: Could not import NewsAPI: {e}")
    NEWSAPI_AVAILABLE = False

class SentimentAnalyzer:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.newsapi = None
        
        # Initialize NewsAPI client - you'll need to get an API key from newsapi.org
        try:
            # Try to load API key from config file
            with open('config.json', 'r') as f:
                config = json.load(f)
                self.newsapi = NewsApiClient(api_key=config.get('newsapi_key', ''))
        except Exception as e:
            print(f"Warning: NewsAPI key not found: {e}")
            self.newsapi = None
        
        # Initialize BERT model if transformers is available
        if TRANSFORMERS_AVAILABLE:
            try:
                print("Loading FinBERT model for sentiment analysis...")
                self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
                self.model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
                print("FinBERT model loaded successfully.")
            except Exception as e:
                print(f"Error loading FinBERT model: {e}")
                print("Will use rule-based sentiment analysis instead.")
                self.model = None
                self.tokenizer = None
            
    def analyze_sentiment(self, headline):
        """Analyze sentiment of a headline"""
        if self.model is not None and self.tokenizer is not None:
            # Use FinBERT for sentiment analysis
            try:
                inputs = self.tokenizer(headline, return_tensors="pt", padding=True, truncation=True, max_length=512)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                
                # Get probabilities using softmax
                probabilities = softmax(outputs.logits, dim=1)
                
                # FinBERT returns [negative, neutral, positive]
                sentiment_score = probabilities[0][2].item() - probabilities[0][0].item()  # positive - negative
                
                return sentiment_score
            except Exception as e:
                print(f"Error in BERT sentiment analysis: {e}")
                # Fall back to rule-based analysis
                return self._rule_based_sentiment(headline)
        else:
            # Use rule-based sentiment analysis
            return self._rule_based_sentiment(headline)
    
    def _rule_based_sentiment(self, headline):
        """Simple rule-based sentiment analysis"""
        headline_lower = headline.lower()
        
        # Positive words related to gold
        positive_words = [
            "rise", "rising", "gain", "gains", "rally", "rallies", "surge", "surges", 
            "jump", "jumps", "increase", "increases", "bullish", "bull", "uptrend",
            "high", "higher", "highest", "record", "outperform", "outperforms", "strong",
            "strength", "strengthen", "strengthens", "positive", "opportunity", "safe haven"
        ]
        
        # Negative words related to gold
        negative_words = [
            "fall", "falls", "drop", "drops", "decline", "declines", "plunge", "plunges",
            "slide", "slides", "decrease", "decreases", "bearish", "bear", "downtrend",
            "low", "lower", "lowest", "weak", "weakness", "weaken", "weakens", "negative",
            "risk", "risky", "volatile", "volatility", "pressure", "pressured"
        ]
        
        # Count positive and negative words
        positive_count = sum(1 for word in positive_words if word in headline_lower)
        negative_count = sum(1 for word in negative_words if word in headline_lower)
        
        # Calculate sentiment score between -1 and 1
        total_count = positive_count + negative_count
        if total_count == 0:
            return 0  # Neutral
        
        return (positive_count - negative_count) / total_count
    
    def classify_event_type(self, headline):
        """Classify the headline into an event type based on keywords"""
        headline_lower = headline.lower()
        
        # Check each event type's keywords
        for event_type, keywords in EVENT_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in headline_lower:
                    return event_type
        
        # Default to "other" if no keywords match
        return "other"
    
    def get_event_weight(self, event_type):
        """Get the weight for a given event type"""
        return EVENT_WEIGHTS.get(event_type, EVENT_WEIGHTS["default"])
    
    def calculate_decay(self, hours_ago):
        """Calculate exponential decay based on hours since publication"""
        decay_factor = 0.5 ** (hours_ago / HALF_LIFE)
        return decay_factor

def fetch_gold_news_newsapi(analyzer, days_back=3):
    """Fetch gold-related news from NewsAPI"""
    if analyzer.newsapi is None:
        print("NewsAPI key not configured. Skipping NewsAPI fetch.")
        return []
    
    try:
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        # Format dates for NewsAPI
        from_date = start_date.strftime('%Y-%m-%d')
        to_date = end_date.strftime('%Y-%m-%d')
        
        # Search for gold-related news
        gold_news = analyzer.newsapi.get_everything(
            q='gold OR "precious metals" OR bullion OR XAU',
            language='en',
            sort_by='publishedAt',
            from_param=from_date,
            to=to_date,
            page_size=100
        )
        
        news_items = []
        if gold_news['status'] == 'ok':
            for article in gold_news['articles']:
                # Extract relevant information
                headline = article['title']
                published_at = datetime.strptime(article['publishedAt'], '%Y-%m-%dT%H:%M:%SZ')
                hours_ago = (datetime.now() - published_at).total_seconds() / 3600
                
                # Analyze sentiment and classify event
                sentiment_score = analyzer.analyze_sentiment(headline)
                event_type = analyzer.classify_event_type(headline)
                event_weight = analyzer.get_event_weight(event_type)
                decay_factor = analyzer.calculate_decay(hours_ago)
                decayed_weight = event_weight * decay_factor
                
                news_items.append({
                    'timestamp': published_at,
                    'headline': headline,
                    'event_type': event_type,
                    'sentiment_score': sentiment_score,
                    'event_weight': event_weight,
                    'decayed_weight': decayed_weight
                })
                
        return news_items
    except Exception as e:
        print(f"Error fetching news from NewsAPI: {e}")
        return []

def fetch_gold_news_alternative():
    """Fetch gold-related news from alternative sources when NewsAPI is not available"""
    news_items = []
    
    # List of financial news sources to scrape
    sources = [
        {
            'name': 'Kitco',
            'url': 'https://www.kitco.com/news/gold/',
            'headline_selector': 'h3.article-title a',
            'date_selector': 'span.article-date',
            'date_format': '%b %d, %Y'
        },
        {
            'name': 'Gold-Eagle',
            'url': 'https://www.gold-eagle.com/news',
            'headline_selector': 'h2.node__title a',
            'date_selector': 'span.node__submitted',
            'date_format': '%m/%d/%Y'
        }
    ]
    
    analyzer = SentimentAnalyzer()
    
    for source in sources:
        try:
            print(f"Fetching news from {source['name']}...")
            response = requests.get(source['url'], headers={'User-Agent': 'Mozilla/5.0'})
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract headlines
            headlines = soup.select(source['headline_selector'])
            dates = soup.select(source['date_selector'])
            
            print(f"Found {len(headlines)} headlines from {source['name']}")
            
            for i, headline_elem in enumerate(headlines):
                if i < len(dates):
                    headline = headline_elem.text.strip()
                    
                    # Parse date (this will vary by source)
                    date_text = dates[i].text.strip()
                    try:
                        # Try to extract date using regex if needed
                        date_match = re.search(r'\d{1,2}/\d{1,2}/\d{4}|\w+ \d{1,2}, \d{4}', date_text)
                        if date_match:
                            date_text = date_match.group(0)
                        
                        published_at = datetime.strptime(date_text, source['date_format'])
                    except Exception as e:
                        print(f"Date parsing error: {e}, using current time")
                        # If date parsing fails, use current time
                        published_at = datetime.now()
                    
                    hours_ago = (datetime.now() - published_at).total_seconds() / 3600
                    
                    # Analyze sentiment and classify event
                    sentiment_score = analyzer.analyze_sentiment(headline)
                    event_type = analyzer.classify_event_type(headline)
                    event_weight = analyzer.get_event_weight(event_type)
                    decay_factor = analyzer.calculate_decay(hours_ago)
                    decayed_weight = event_weight * decay_factor
                    
                    news_items.append({
                        'timestamp': published_at,
                        'headline': headline,
                        'event_type': event_type,
                        'sentiment_score': sentiment_score,
                        'event_weight': event_weight,
                        'decayed_weight': decayed_weight
                    })
        except Exception as e:
            print(f"Error scraping {source['name']}: {e}")
    
    return news_items

def update_sentiment_data():
    """Update sentiment data file with latest news"""
    try:
        output_path = os.path.join(OUTPUT_DIR, SENTIMENT_FILENAME)
        analyzer = SentimentAnalyzer()
        
        # Try to get news from NewsAPI first
        news_items = fetch_gold_news_newsapi(analyzer)
        
        # If NewsAPI fails or returns no results, try alternative sources
        if not news_items:
            print("Using alternative news sources...")
            news_items = fetch_gold_news_alternative()
        
        if not news_items:
            print("No news items found from any source")
            return
        
        print(f"Collected {len(news_items)} news items")
        
        # Convert to DataFrame
        news_df = pd.DataFrame(news_items)
        
        # If file exists, read it and append new data
        if os.path.exists(output_path):
            existing_df = pd.read_csv(output_path, parse_dates=['timestamp'])
            
            # Filter out news we already have (based on headline)
            new_news = news_df[~news_df['headline'].isin(existing_df['headline'])]
            
            if not new_news.empty:
                # Append new news to existing file
                new_news.to_csv(output_path, mode='a', header=False, index=False)
                print(f"Added {len(new_news)} new news items to {output_path}")
            else:
                print("No new news items to add")
        else:
            # Create new file
            news_df.to_csv(output_path, index=False)
            print(f"Created new sentiment data file with {len(news_df)} news items at {output_path}")
        
        # Update decay weights for all entries
        if os.path.exists(output_path):
            all_data = pd.read_csv(output_path, parse_dates=['timestamp'])
            
            # Recalculate decay for all entries
            now = datetime.now()
            all_data['hours_ago'] = all_data['timestamp'].apply(lambda x: (now - x).total_seconds() / 3600)
            all_data['decay_factor'] = all_data['hours_ago'].apply(lambda x: math.exp(-math.log(2) * x / HALF_LIFE))
            all_data['decayed_weight'] = all_data['event_weight'] * all_data['decay_factor']
            
            # Save updated data
            all_data.drop('hours_ago', axis=1).drop('decay_factor', axis=1).to_csv(output_path, index=False)
            
    except Exception as e:
        print(f"Error updating sentiment data: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function to collect and save news sentiment data"""
    ensure_output_dir()
    
    try:
        # Initial data collection
        update_sentiment_data()
        
        # Continuous data collection
        print(f"Initial sentiment data collection complete. Checking for new data every {CHECK_INTERVAL} seconds.")
        while True:
            time.sleep(CHECK_INTERVAL)
            update_sentiment_data()
            
    except KeyboardInterrupt:
        print("News sentiment collection stopped by user")
    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    main()