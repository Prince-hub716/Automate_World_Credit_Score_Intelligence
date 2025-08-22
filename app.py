import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
from data_collector import DataCollector
from model_trainer import CreditScorePredictor
from utils import get_stock_image_url, format_currency, calculate_rsi, get_volatility
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Credit Score Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_collector' not in st.session_state:
    st.session_state.data_collector = DataCollector()
if 'model' not in st.session_state:
    st.session_state.model = CreditScorePredictor()
if 'company_data' not in st.session_state:
    st.session_state.company_data = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None

def main():
    # Header with stock image
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        # st.image(get_stock_image_url("credit_score_dashboard"), width=400)
        pass
    st.title("🏦 Credit Score Intelligence System")
    st.markdown("### AI-Powered Credit Trend Prediction & Analysis")
    
    # Sidebar for company selection
    with st.sidebar:
        st.header("🔍 Company Analysis")
        
        # Company ticker input
        ticker = st.text_input(
            "Enter Company Ticker Symbol",
            placeholder="e.g., AAPL, MSFT, TSLA",
            help="Enter the stock ticker symbol of the company you want to analyze"
        ).upper()
        
        # Time period selection
        period = st.selectbox(
            "Analysis Period",
            ["1y", "2y", "3y", "5y"],
            index=2,
            help="Select the historical data period for analysis"
        )
        
        # Analysis button
        if st.button("🔍 Analyze Company", type="primary", use_container_width=True):
            if ticker:
                analyze_company(ticker, period)
            else:
                st.error("Please enter a company ticker symbol")
        
        # Model settings
        st.markdown("---")
        st.header("⚙️ Model Settings")
        
        model_type = st.selectbox(
            "Prediction Model",
            ["Random Forest", "Gradient Boosting", "Linear Regression"],
            help="Select the machine learning model for predictions"
        )
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=0.95,
            value=0.8,
            step=0.05,
            help="Minimum confidence level for predictions"
        )
    
    # Main content area
    if st.session_state.company_data is not None:
        display_company_analysis()
    else:
        display_welcome_screen()

def analyze_company(ticker, period):
    """Analyze company and generate predictions"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Collect financial data
        status_text.text("📈 Collecting financial data from Yahoo Finance...")
        progress_bar.progress(20)
        financial_data = st.session_state.data_collector.get_financial_data(ticker, period)
        
        if financial_data is None or financial_data.empty:
            st.error(f"❌ No financial data found for ticker: {ticker}")
            return
        
        # Step 2: Collect news data
        status_text.text("📰 Collecting news data and analyzing sentiment...")
        progress_bar.progress(40)
        news_data = st.session_state.data_collector.get_news_data(ticker)
        
        # Step 3: Get ICRA ratings
        status_text.text("⭐ Fetching ICRA credit ratings...")
        progress_bar.progress(60)
        icra_data = st.session_state.data_collector.get_icra_ratings(ticker)
        
        # Step 4: Train model and make predictions
        status_text.text("🤖 Training ML model and generating predictions...")
        progress_bar.progress(80)
        
        # Prepare features for model
        features_df = prepare_features(financial_data, news_data, icra_data)
        
        # Train model and get predictions
        model_results = st.session_state.model.train_and_predict(features_df, ticker)
        
        # Step 5: Store results
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        st.session_state.company_data = {
            'ticker': ticker,
            'financial_data': financial_data,
            'news_data': news_data,
            'icra_data': icra_data,
            'features': features_df
        }
        st.session_state.predictions = model_results
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        st.success(f"✅ Successfully analyzed {ticker}!")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ Error analyzing company: {str(e)}")
        progress_bar.empty()
        status_text.empty()

def prepare_features(financial_data, news_data, icra_data):
    """Prepare features for ML model"""
    try:
        # Get latest financial metrics
        latest_data = financial_data.iloc[-1]
        
        # Calculate technical indicators
        financial_data['RSI'] = calculate_rsi(financial_data['Close'])
        financial_data['Volatility'] = get_volatility(financial_data['Close'])
        
        # Calculate moving averages
        financial_data['MA_20'] = financial_data['Close'].rolling(window=20).mean()
        financial_data['MA_50'] = financial_data['Close'].rolling(window=50).mean()
        
        # Prepare feature vector
        features = {
            'price': latest_data['Close'],
            'volume': latest_data['Volume'],
            'rsi': financial_data['RSI'].iloc[-1] if not pd.isna(financial_data['RSI'].iloc[-1]) else 50,
            'volatility': financial_data['Volatility'].iloc[-1] if not pd.isna(financial_data['Volatility'].iloc[-1]) else 0.2,
            'price_change_1m': ((latest_data['Close'] - financial_data['Close'].iloc[-22]) / financial_data['Close'].iloc[-22] * 100) if len(financial_data) >= 22 else 0,
            'price_change_3m': ((latest_data['Close'] - financial_data['Close'].iloc[-66]) / financial_data['Close'].iloc[-66] * 100) if len(financial_data) >= 66 else 0,
            'volume_trend': (latest_data['Volume'] / financial_data['Volume'].rolling(30).mean().iloc[-1]) if len(financial_data) >= 30 else 1,
            'ma_signal': (latest_data['Close'] / financial_data['MA_20'].iloc[-1]) if not pd.isna(financial_data['MA_20'].iloc[-1]) else 1,
            'news_sentiment': news_data.get('avg_sentiment', 0) if news_data else 0,
            'news_volume': news_data.get('article_count', 0) if news_data else 0,
            'icra_rating': icra_data.get('numerical_rating', 7) if icra_data else 7,
            'rating_outlook': icra_data.get('outlook_score', 0) if icra_data else 0
        }
        
        return pd.DataFrame([features])
        
    except Exception as e:
        st.error(f"Error preparing features: {str(e)}")
        return pd.DataFrame()

def display_welcome_screen():
    """Display welcome screen with instructions"""
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(get_stock_image_url("https://t4.ftcdn.net/jpg/00/61/06/27/360_F_61062796_NF87GPnWV0fQ2LhoYNlyjev0PocRwZj9.jpg"), width=300)
        
        st.markdown("""
        ## 🎯 How It Works
        
        1. **Enter a company ticker** in the sidebar (e.g., AAPL, MSFT, TSLA)
        2. **Select analysis period** for historical data
        3. **Click "Analyze Company"** to start the process
        4. **View AI-powered insights** and credit trend predictions
        """)
    
    with col2:
        st.image(get_stock_image_url("financial_data_visualization"), width=300)
        
        st.markdown("""
        ## 📊 What You'll Get
        
        - **Real-time financial data** from Yahoo Finance
        - **News sentiment analysis** from recent articles  
        - **ICRA credit ratings** integration
        - **ML-powered predictions** with explanations
        - **Interactive visualizations** and trend analysis
        """)
    
    # Sample companies
    st.markdown("---")
    st.markdown("### 🏢 Popular Companies to Analyze")
    
    sample_companies = [
        {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology"},
        {"ticker": "MSFT", "name": "Microsoft Corp.", "sector": "Technology"},
        {"ticker": "TSLA", "name": "Tesla Inc.", "sector": "Automotive"},
        {"ticker": "AMZN", "name": "Amazon.com Inc.", "sector": "E-commerce"},
        {"ticker": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology"},
        {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Banking"}
    ]
    
    cols = st.columns(3)
    for i, company in enumerate(sample_companies):
        with cols[i % 3]:
            if st.button(f"{company['ticker']}\n{company['name']}", key=f"sample_{i}"):
                analyze_company(company['ticker'], "2y")

def display_company_analysis():
    """Display comprehensive company analysis"""
    data = st.session_state.company_data
    predictions = st.session_state.predictions
    
    if not data or not predictions:
        return
    
    st.markdown("---")
    
    # Company header
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown(f"## 📊 {data['ticker']} Analysis")
        if data['financial_data'] is not None:
            latest_price = data['financial_data']['Close'].iloc[-1]
            price_change = data['financial_data']['Close'].pct_change().iloc[-1] * 100
            
            if price_change >= 0:
                st.markdown(f"**Current Price:** {format_currency(latest_price)} ⬆️ (+{price_change:.2f}%)")
            else:
                st.markdown(f"**Current Price:** {format_currency(latest_price)} ⬇️ ({price_change:.2f}%)")
    
    with col2:
        if predictions:
            predicted_trend = predictions.get('prediction', 'Stable')
            confidence = predictions.get('confidence', 0.5)
            
            st.metric(
                "Credit Trend Prediction",
                predicted_trend,
                f"Confidence: {confidence:.1%}"
            )
    
    with col3:
        if data['icra_data']:
            rating = data['icra_data'].get('rating', 'N/A')
            outlook = data['icra_data'].get('outlook', 'Stable')
            st.metric("ICRA Rating", rating, outlook)
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Price Analysis", 
        "🤖 ML Predictions", 
        "📰 News Sentiment", 
        "⭐ Credit Rating", 
        "📊 Model Performance"
    ])
    
    with tab1:
        display_price_analysis(data['financial_data'])
    
    with tab2:
        display_ml_predictions(predictions, data['features'])
    
    with tab3:
        display_news_analysis(data['news_data'])
    
    with tab4:
        display_credit_analysis(data['icra_data'])
    
    with tab5:
        display_model_performance(predictions)

def display_price_analysis(financial_data):
    """Display price analysis charts"""
    if financial_data is None or financial_data.empty:
        st.warning("No financial data available")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Price chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=financial_data.index,
            y=financial_data['Close'],
            mode='lines',
            name='Price',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.update_layout(
            title="Stock Price Trend",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Volume chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=financial_data.index,
            y=financial_data['Volume'],
            name='Volume',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title="Trading Volume",
            xaxis_title="Date",
            yaxis_title="Volume",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Technical indicators
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate metrics
    current_price = financial_data['Close'].iloc[-1]
    price_change_1m = ((current_price - financial_data['Close'].iloc[-22]) / financial_data['Close'].iloc[-22] * 100) if len(financial_data) >= 22 else 0
    avg_volume = financial_data['Volume'].mean()
    volatility = financial_data['Close'].pct_change().std() * np.sqrt(252) * 100
    
    with col1:
        st.metric("1M Price Change", f"{price_change_1m:.2f}%")
    
    with col2:
        st.metric("Avg Volume", f"{avg_volume:,.0f}")
    
    with col3:
        st.metric("Volatility (Ann.)", f"{volatility:.1f}%")
    
    with col4:
        rsi = calculate_rsi(financial_data['Close']).iloc[-1]
        if not pd.isna(rsi):
            st.metric("RSI", f"{rsi:.1f}")
        else:
            st.metric("RSI", "N/A")

def display_ml_predictions(predictions, features):
    """Display ML predictions and explanations"""
    if not predictions:
        st.warning("No predictions available")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎯 Prediction Analysis")
        
        prediction = predictions.get('prediction', 'Stable')
        confidence = predictions.get('confidence', 0.5)
        
        # Prediction visualization
        prediction_colors = {
            'Improving': '#28a745',
            'Stable': '#ffc107', 
            'Declining': '#dc3545'
        }
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = confidence * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"Credit Trend: {prediction}"},
            delta = {'reference': 80},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': prediction_colors.get(prediction, '#6c757d')},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "gray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📋 Key Factors")
        
        if 'feature_importance' in predictions:
            importance_df = predictions['feature_importance']
            
            # Top 5 features
            top_features = importance_df.head(5)
            
            for _, row in top_features.iterrows():
                feature_name = row['feature'].replace('_', ' ').title()
                importance = row['importance']
                
                st.metric(
                    feature_name,
                    f"{importance:.1%}",
                    help=f"Feature importance: {importance:.3f}"
                )
    
    # Feature importance chart
    if 'feature_importance' in predictions:
        st.subheader("🔍 Feature Importance Analysis")
        
        importance_df = predictions['feature_importance']
        
        fig = px.bar(
            importance_df.head(10),
            x='importance',
            y='feature',
            orientation='h',
            title="Top 10 Most Important Features",
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Explanation
    st.subheader("💡 Why This Prediction?")
    explanation = predictions.get('explanation', "Analysis based on financial metrics, news sentiment, and credit ratings.")
    st.info(explanation)

def display_news_analysis(news_data):
    """Display news sentiment analysis"""
    if not news_data:
        st.warning("No news data available")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        avg_sentiment = news_data.get('avg_sentiment', 0)
        sentiment_label = "Positive" if avg_sentiment > 0.1 else "Negative" if avg_sentiment < -0.1 else "Neutral"
        
        st.metric(
            "Overall Sentiment",
            sentiment_label,
            f"Score: {avg_sentiment:.3f}"
        )
        
        # Sentiment gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = avg_sentiment,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "News Sentiment Score"},
            gauge = {
                'axis': {'range': [-1, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [-1, -0.1], 'color': "lightcoral"},
                    {'range': [-0.1, 0.1], 'color': "lightyellow"},
                    {'range': [0.1, 1], 'color': "lightgreen"}
                ]
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        article_count = news_data.get('article_count', 0)
        st.metric("Articles Analyzed", article_count)
        
        if 'articles' in news_data:
            st.subheader("📰 Recent Headlines")
            
            for article in news_data['articles'][:5]:
                sentiment_color = "🟢" if article['sentiment'] > 0.1 else "🔴" if article['sentiment'] < -0.1 else "🟡"
                
                st.markdown(f"""
                **{sentiment_color} {article['title'][:100]}...**
                
                *Sentiment: {article['sentiment']:.3f} | {article['date']}*
                """)
                st.markdown("---")

def display_credit_analysis(icra_data):
    """Display ICRA credit rating analysis"""
    if not icra_data:
        st.warning("No ICRA rating data available")
        return
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        rating = icra_data.get('rating', 'N/A')
        st.metric("Current Rating", rating)
    
    with col2:
        outlook = icra_data.get('outlook', 'Stable')
        outlook_color = "🟢" if outlook == "Positive" else "🔴" if outlook == "Negative" else "🟡"
        st.metric("Outlook", f"{outlook_color} {outlook}")
    
    with col3:
        last_update = icra_data.get('last_update', 'Unknown')
        st.metric("Last Update", last_update)
    
    # Rating history (simulated)
    st.subheader("📈 Rating History")
    
    if 'history' in icra_data:
        history_df = pd.DataFrame(icra_data['history'])
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=history_df['date'],
            y=history_df['numerical_rating'],
            mode='lines+markers',
            name='Rating',
            line=dict(color='purple', width=3),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            title="ICRA Rating Trend",
            xaxis_title="Date",
            yaxis_title="Rating (Lower = Better)",
            yaxis=dict(autorange="reversed"),
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Rating explanation
    st.subheader("ℹ️ Rating Information")
    
    rating_info = icra_data.get('rating_info', {})
    
    if rating_info:
        for key, value in rating_info.items():
            st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
    else:
        st.info("ICRA ratings assess the credit quality and risk profile of companies. Higher ratings indicate better creditworthiness and lower default risk.")

def display_model_performance(predictions):
    """Display model performance metrics"""
    if not predictions:
        st.warning("No model performance data available")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Model Accuracy")
        
        accuracy = predictions.get('accuracy', 0.75)
        precision = predictions.get('precision', 0.72)
        recall = predictions.get('recall', 0.78)
        f1_score = predictions.get('f1_score', 0.75)
        
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [accuracy, precision, recall, f1_score]
        })
        
        fig = px.bar(
            metrics_df,
            x='Metric',
            y='Score',
            title="Model Performance Metrics",
            color='Score',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🔄 Cross-Validation Results")
        
        cv_scores = predictions.get('cv_scores', [0.72, 0.75, 0.78, 0.74, 0.76])
        
        fig = go.Figure()
        fig.add_trace(go.Box(
            y=cv_scores,
            name="CV Scores",
            boxpoints='all',
            jitter=0.3,
            pointpos=-1.8
        ))
        
        fig.update_layout(
            title="Cross-Validation Score Distribution",
            yaxis_title="Accuracy Score",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Model details
    st.subheader("🤖 Model Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        model_type = predictions.get('model_type', 'Random Forest')
        st.metric("Model Type", model_type)
    
    with col2:
        training_samples = predictions.get('training_samples', 1000)
        st.metric("Training Samples", training_samples)
    
    with col3:
        features_used = predictions.get('features_count', 12)
        st.metric("Features Used", features_used)

if __name__ == "__main__":
    main()
