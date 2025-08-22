import yfinance as yf
import requests
import pandas as pd
import numpy as np
from textblob import TextBlob
from datetime import datetime, timedelta
import json
import os
import time

class DataCollector:
    """Handles data collection from various sources"""
    
    def __init__(self):
        self.gnews_api_key = os.getenv("GNEWS_API_KEY", "demo_key")
        
    def get_financial_data(self, ticker, period="1y"):
        """Fetch financial data from Yahoo Finance"""
        try:
            stock = yf.Ticker(ticker)
            
            # Get historical data
            hist_data = stock.history(period=period)
            
            if hist_data.empty:
                return None
            
            # Get additional info
            info = stock.info
            
            # Add some calculated fields
            hist_data['Returns'] = hist_data['Close'].pct_change()
            hist_data['Volatility'] = hist_data['Returns'].rolling(window=20).std()
            
            return hist_data
            
        except Exception as e:
            print(f"Error fetching financial data: {str(e)}")
            return None
    
    def get_news_data(self, ticker):
        """Fetch and analyze news data"""
        try:
            # Try GNews API first
            news_data = self._get_gnews_data(ticker)
            
            if not news_data:
                # Fallback to simulated news data for demo
                news_data = self._get_simulated_news_data(ticker)
            
            # Analyze sentiment
            analyzed_news = self._analyze_news_sentiment(news_data)
            
            return analyzed_news
            
        except Exception as e:
            print(f"Error fetching news data: {str(e)}")
            return self._get_simulated_news_data(ticker)
    
    def _get_gnews_data(self, ticker):
        """Fetch news from GNews API"""
        try:
            if self.gnews_api_key == "demo_key":
                return None
            
            company_name = self._get_company_name(ticker)
            
            url = f"https://gnews.io/api/v4/search"
            params = {
                'q': f"{company_name} OR {ticker}",
                'lang': 'en',
                'country': 'us',
                'max': 20,
                'apikey': self.gnews_api_key
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return data.get('articles', [])
            else:
                return None
                
        except Exception as e:
            print(f"Error fetching GNews data: {str(e)}")
            return None
    
    def _get_simulated_news_data(self, ticker):
        """Generate simulated news data for demonstration"""
        company_name = self._get_company_name(ticker)
        
        # Simulate news articles with varying sentiments
        articles = [
            {
                'title': f'{company_name} Reports Strong Quarterly Earnings, Beats Expectations',
                'description': f'{company_name} has exceeded analyst expectations with robust financial performance...',
                'publishedAt': (datetime.now() - timedelta(days=1)).isoformat(),
                'source': {'name': 'Financial Times'}
            },
            {
                'title': f'{company_name} Announces Strategic Partnership for Market Expansion',
                'description': f'The company has formed a strategic alliance to strengthen its market position...',
                'publishedAt': (datetime.now() - timedelta(days=2)).isoformat(),
                'source': {'name': 'Reuters'}
            },
            {
                'title': f'Market Analysts Upgrade {company_name} Stock Rating',
                'description': f'Several analysts have upgraded their rating following positive developments...',
                'publishedAt': (datetime.now() - timedelta(days=3)).isoformat(),
                'source': {'name': 'Bloomberg'}
            },
            {
                'title': f'{company_name} Faces Regulatory Challenges in New Markets',
                'description': f'The company is navigating regulatory hurdles in expanding to new territories...',
                'publishedAt': (datetime.now() - timedelta(days=4)).isoformat(),
                'source': {'name': 'Wall Street Journal'}
            },
            {
                'title': f'{company_name} Invests Heavily in Research and Development',
                'description': f'The company has announced significant R&D investments for future growth...',
                'publishedAt': (datetime.now() - timedelta(days=5)).isoformat(),
                'source': {'name': 'TechCrunch'}
            }
        ]
        
        return articles
    
    def _analyze_news_sentiment(self, articles):
        """Analyze sentiment of news articles"""
        if not articles:
            return None
        
        analyzed_articles = []
        total_sentiment = 0
        
        for article in articles:
            # Combine title and description for sentiment analysis
            text = f"{article.get('title', '')} {article.get('description', '')}"
            
            # Use TextBlob for sentiment analysis
            blob = TextBlob(text)
            sentiment_score = blob.sentiment.polarity
            
            analyzed_article = {
                'title': article.get('title', ''),
                'description': article.get('description', ''),
                'date': article.get('publishedAt', ''),
                'source': article.get('source', {}).get('name', 'Unknown'),
                'sentiment': sentiment_score,
                'sentiment_label': self._get_sentiment_label(sentiment_score)
            }
            
            analyzed_articles.append(analyzed_article)
            total_sentiment += sentiment_score
        
        avg_sentiment = total_sentiment / len(analyzed_articles) if analyzed_articles else 0
        
        return {
            'articles': analyzed_articles,
            'article_count': len(analyzed_articles),
            'avg_sentiment': avg_sentiment,
            'sentiment_distribution': self._get_sentiment_distribution(analyzed_articles)
        }
    
    def _get_sentiment_label(self, score):
        """Convert sentiment score to label"""
        if score > 0.1:
            return 'Positive'
        elif score < -0.1:
            return 'Negative'
        else:
            return 'Neutral'
    
    def _get_sentiment_distribution(self, articles):
        """Get distribution of sentiment labels"""
        distribution = {'Positive': 0, 'Neutral': 0, 'Negative': 0}
        
        for article in articles:
            label = article['sentiment_label']
            distribution[label] += 1
        
        return distribution
    
    def get_icra_ratings(self, ticker):
        """Get ICRA credit ratings (simulated as ICRA doesn't have public API)"""
        try:
            # Since ICRA doesn't provide a public API, we'll simulate the data
            # In a real implementation, this would integrate with ICRA's system
            
            company_name = self._get_company_name(ticker)
            
            # Simulate ICRA rating data based on company characteristics
            ratings_map = {
                'AAPL': {'rating': 'AAA', 'outlook': 'Stable', 'numerical_rating': 1},
                'MSFT': {'rating': 'AAA', 'outlook': 'Positive', 'numerical_rating': 1},
                'GOOGL': {'rating': 'AA+', 'outlook': 'Stable', 'numerical_rating': 2},
                'AMZN': {'rating': 'AA', 'outlook': 'Positive', 'numerical_rating': 3},
                'TSLA': {'rating': 'A+', 'outlook': 'Stable', 'numerical_rating': 5},
                'JPM': {'rating': 'AA-', 'outlook': 'Stable', 'numerical_rating': 4}
            }
            
            # Default rating for unknown tickers
            default_rating = {'rating': 'A', 'outlook': 'Stable', 'numerical_rating': 7}
            
            base_rating = ratings_map.get(ticker, default_rating)
            
            # Generate rating history (simulated)
            history = self._generate_rating_history(base_rating['numerical_rating'])
            
            icra_data = {
                'ticker': ticker,
                'company_name': company_name,
                'rating': base_rating['rating'],
                'outlook': base_rating['outlook'],
                'numerical_rating': base_rating['numerical_rating'],
                'last_update': (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'),
                'history': history,
                'rating_info': {
                    'credit_quality': self._get_credit_quality_desc(base_rating['numerical_rating']),
                    'default_risk': self._get_default_risk_desc(base_rating['numerical_rating']),
                    'investment_grade': base_rating['numerical_rating'] <= 6
                },
                'outlook_score': 1 if base_rating['outlook'] == 'Positive' else -1 if base_rating['outlook'] == 'Negative' else 0
            }
            
            return icra_data
            
        except Exception as e:
            print(f"Error getting ICRA ratings: {str(e)}")
            return None
    
    def _generate_rating_history(self, current_rating):
        """Generate simulated rating history"""
        history = []
        
        # Generate 12 months of history
        for i in range(12, 0, -1):
            date = datetime.now() - timedelta(days=i*30)
            
            # Add some variation to the rating
            rating_change = np.random.randint(-1, 2) if np.random.random() < 0.3 else 0
            historical_rating = max(1, min(10, current_rating + rating_change))
            
            history.append({
                'date': date.strftime('%Y-%m-%d'),
                'numerical_rating': historical_rating,
                'rating': self._numerical_to_letter_rating(historical_rating)
            })
        
        return history
    
    def _numerical_to_letter_rating(self, numerical):
        """Convert numerical rating to letter rating"""
        rating_map = {
            1: 'AAA', 2: 'AA+', 3: 'AA', 4: 'AA-',
            5: 'A+', 6: 'A', 7: 'A-', 8: 'BBB+',
            9: 'BBB', 10: 'BBB-'
        }
        return rating_map.get(numerical, 'NR')
    
    def _get_credit_quality_desc(self, rating):
        """Get credit quality description"""
        if rating <= 2:
            return "Excellent credit quality with minimal default risk"
        elif rating <= 4:
            return "Very good credit quality with low default risk"
        elif rating <= 6:
            return "Good credit quality with acceptable default risk"
        else:
            return "Adequate credit quality with moderate default risk"
    
    def _get_default_risk_desc(self, rating):
        """Get default risk description"""
        if rating <= 2:
            return "Very Low"
        elif rating <= 4:
            return "Low"
        elif rating <= 6:
            return "Moderate"
        else:
            return "Moderate to High"
    
    def _get_company_name(self, ticker):
        """Get company name from ticker"""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            return info.get('longName', ticker)
        except:
            return ticker

# Example usage
if __name__ == "__main__":
    collector = DataCollector()
    
    # Test data collection
    ticker = "AAPL"
    
    print("Collecting financial data...")
    financial_data = collector.get_financial_data(ticker)
    print(f"Financial data shape: {financial_data.shape if financial_data is not None else 'None'}")
    
    print("\nCollecting news data...")
    news_data = collector.get_news_data(ticker)
    print(f"News articles: {news_data['article_count'] if news_data else 0}")
    
    print("\nCollecting ICRA ratings...")
    icra_data = collector.get_icra_ratings(ticker)
    print(f"ICRA rating: {icra_data['rating'] if icra_data else 'None'}")
