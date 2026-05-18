# EVinder
### The Fair Price Predictor for Used Electric Vehicles in Germany

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-R²%3D0.88-green)
![Flask](https://img.shields.io/badge/Flask-deployed-orange)

**Live app:** http://54.75.6.212:5000

---

## Problem
Many people are switching to electric cars (or want to switch), but EV resale pricing in Germany is chaotic. 
There are some type of problems (battery, maintenance, safety) and they make it genuinely hard to know, what would a fair price looks like. 
 
EVinder predicts fair market value using real listing data and EV-specific features 
like local charging infrastructure density.

---

## Pipeline
Scrape → Clean → Enrich → Model → Deploy

|    Step    |          Tool           |         Output       |
|------------|-------------------------|----------------------|
| Scraping   | Selenium, BeautifulSoup | 4,000+ listings      |
| Cleaning   | Pandas                  | 3,500 clean rows     |
| Enrichment | OpenChargeMap API       | chargers_10km feature|
| Modelling  | XGBoost + SHAP          | R² = 0.88            |
| Deployment | Docker + Flask + aws    | Live URL             |

---

## Model Performance
| Metric | Value |
|--------|-------|
| R²     | 0.881 |
| MAE    | €4,176 |
| Median Error | €2,736 |

---

## Key Finding — Charging Infrastructure Matters
![SHAP Summary](images/shap_summary.png)

Charging station density (chargers_10km) has a measurable 
positive effect on EV resale price — areas with better 
charging infrastructure command a premium.

---

## How to Run
1. Clone the repo
2. pip install -r requirements.txt
3. Run EVinder_1_scrape.ipynb to collect data (there are some try-and-errors- cell, they can be ignored)
4. Run EVinder_2_cleaning to get the cleaned dataset
5. Run EVinder_3_OCM (the enrichment) and get the dataset final version
6. Run EVinder_4_Feature&Model (EVinder_5 is optional)
5. python app.py

---

## Tech Stack
Python · Selenium · BeautifulSoup · Pandas · XGBoost · 
SHAP · Flask · AWS ECR & EC2

---

## Author
Ricki Ahadian · Ironhack Data Science Bootcamp · 2026