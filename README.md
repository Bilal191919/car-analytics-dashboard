# 🚘 Car Analytics & MPG Predictor Dashboard

An interactive **Streamlit** web application for automotive data analysis and fuel efficiency prediction. Upload car datasets to explore trends, visualize correlations, and predict MPG using machine learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)

## 🌟 Features

- **📊 Analytics Dashboard**: Overview metrics, trends, and correlation analysis
- **🧠 ML Predictor**: RandomForest model for MPG prediction with auto-save/load
- **🎨 Interactive Charts**: Plotly visualizations and performance leaderboards
- **📈 Data Insights**: Year-over-year trends and feature relationships

## 🚀 Quick Start

1. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run the app**
   ```powershell
   streamlit run project.py
   ```

3. **Open browser** and go to `http://localhost:8501`

4. **Upload CSV** with car data to start analyzing

## 📊 Data Format

Your CSV should include:
- **Target**: `combination_mpg` OR (`city_mpg` + `highway_mpg`)
- **Features**: `cylinders`, `displacement`, `year`, `make`, `fuel_type`, `transmission`

Example:
```csv
city_mpg,highway_mpg,cylinders,displacement,make,fuel_type,year
25,36,4,2.5,mazda,gas,2014
```

## 🔧 How It Works

The app provides 5 main tabs:

1. **📊 Overview** - Key metrics and statistics
2. **📈 Trends** - MPG trends over time  
3. **🔗 Correlation** - Feature relationship heatmap
4. **🏆 Leaderboard** - Top/bottom performing cars
5. **🧠 Predictor** - ML-based MPG prediction

### Machine Learning
- Uses **RandomForest Regressor** for predictions
- Auto-saves trained models as `mpg_model.pkl`
- Handles both numerical and categorical features

## 🛠️ Tech Stack

- **Streamlit** - Web framework
- **Pandas** - Data processing  
- **Plotly** - Interactive charts
- **Scikit-learn** - Machine learning

## 🔍 Troubleshooting

- **Missing columns**: Ensure CSV has MPG data and feature columns
- **Model errors**: Delete `mpg_model.pkl` to retrain with new data
- **Install issues**: Use virtual environment and `requirements.txt`

## ‍💻 Author

**Bilal** - Programming Fundamentals Theory Project, 2nd Semester

---

⭐ **Star this repo if you find it helpful!**