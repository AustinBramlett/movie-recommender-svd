# Movie Recommendation System

![Model Results](figures/hero.png)

**Our best model had an RMSE of 0.925, compared to 0.9545 for the baseline.**

## Project Overview

This project uses movie ratings to predict which movies people might enjoy. We used the MovieLens 100K dataset.

## How It Works

We put movie ratings into a matrix and used SVD to find patterns and predict missing ratings.

## Results

- Best model RMSE: 0.925
- Baseline RMSE: 0.9545
- The model found patterns in movie preferences.
- Personal ratings changed the recommendations.

![RMSE Results](figures/rmse_vs_k.png)

## Limitations

- Some users have very few ratings.
- Predictions are not always accurate.
- Popular movies can appear more often.

## How to Run

1. Open a notebook in the `notebooks` folder.
2. Open it in Google Colab.
3. Click Runtime → Run all.

## Data

We used the [MovieLens 100K dataset](https://grouplens.org/datasets/movielens/100k/).

## AI Tools

ChatGPT helped with understanding concepts, fixing code, and writing documentation.

## About

Austin Bramlett  
MATH 344L – University of South Carolina  
Fall 2026
