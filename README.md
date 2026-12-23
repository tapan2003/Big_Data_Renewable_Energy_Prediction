# Advanced Big Data Analytics Framework for Predicting Renewable Energy Production  

This project demonstrates an analytics framework for predicting renewable energy production from solar and wind sources.  

## Overview  
- **Dataset**: Collected from [this repository](https://github.com/Bob05757/Renewable-energy-generation-input-feature-variables-analysis).  
- **Data Processing**: Combined CSV files for solar and wind data into single datasets, adding a "Nominal capacity (MW)" column based on site differences.  
- **Tools Used**: Python (Pandas, Matplotlib, Seaborn, Scikit-learn), Power BI.  
- **Objective**: Predict power generation based on environmental factors using Linear Regression models.  

## Repository Contents  
- `data/`: Contains combined solar and wind CSV files.  
- `graphs/`: Additional plots and graphs visualizing feature analysis.
- `model.ipynb`: Jupyter notebook containing the machine learning models and analysis used to predict renewable energy production. This notebook explores data preprocessing, feature engineering, and the prediction models.
- `Project_Report.pdf`: Comprehensive report detailing the methodology, data analysis, findings, and results of the project.
- `powerbi_windfarm_report.jpg`: Screenshot of the Power BI report visualizing key insights from the wind farm dataset.


## Key Features  
- Analysis of power generation with environmental parameters.  
- Correlation heatmaps for feature analysis.  
- Linear Regression model evaluation.  
- Seasonal and hourly insights into power generation.  

## Power BI Report  
The Power BI report includes interactive dashboards highlighting:  
- Monthly trends in wind power generation.  
- Seasonal trends in wind power generation.  
- Monthly wind speed variation.

## How to Run  
1. Clone this repository:  
   ```bash  
   git clone https://github.com/tapan2003/Big_Data_Renewable_Energy_Prediction.git
   cd Big_Data_Renewable_Energy_Prediction
   pip install pandas numpy scikit-learn
   python evaluate.py
   ```

## Chronological evaluation

The evaluation uses the earliest 80% of unique timestamps for training and the remaining 20% for testing. All sites at the same timestamp belong to the same split. Missing numeric values are imputed using training medians. Power generation is predicted from contemporaneous weather and nominal capacity. The experiment measures prediction conditional on available weather observations, without assuming future weather forecasts are available.

| Dataset | Model | MAE (MW) | RMSE (MW) | R² |
|---|---|---:|---:|---:|
| Solar | Mean baseline | 11.89 | 17.59 | -0.003 |
| Solar | Linear regression | 7.44 | 10.01 | 0.675 |
| Solar | Histogram gradient boosting | 1.48 | 3.89 | 0.951 |
| Wind | Mean baseline | 22.42 | 27.11 | -0.008 |
| Wind | Linear regression | 10.10 | 13.84 | 0.737 |
| Wind | Histogram gradient boosting | 6.90 | 11.74 | 0.811 |

The holdout contains 69,793 solar observations and 56,044 wind observations from August to December 2020. Gradient boosting captures nonlinear weather-power relationships and reduces error on both datasets. See `evaluation.json` for exact results and split dates.

## Interactive dashboard

```bash
pip install -r requirements.txt
python evaluate.py
streamlit run app.py
```

Select solar or wind and enter weather conditions within the observed training ranges. The app loads the saved gradient boosting model and estimates generation in MW. The evaluation tab compares held-out metrics and monthly actual versus predicted generation. Model artifacts are generated locally.
