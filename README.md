# Gold Price Predictor v2

A machine learning system for predicting gold prices using technical indicators, market sentiment, and macroeconomic data.

## Overview

This project uses a combination of technical analysis, news sentiment, and market data to predict gold price movements. It implements both gradient boosting (LightGBM) and deep learning (LSTM) models to forecast gold prices 24 hours ahead.

## Features

- **Technical Indicators**: Calculates lagged returns, volatility metrics (ATR), and trading session flags
- **Sentiment Analysis**: Processes financial news to extract gold-related sentiment
- **Market Correlation**: Analyzes gold's relationship with other markets (e.g., S&P 500)
- **Feature Importance**: Uses SHAP values to identify the most influential factors
- **Model Comparison**: Evaluates performance of different prediction models

## Project Structure