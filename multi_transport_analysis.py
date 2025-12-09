import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import grangercausalitytests
import statsmodels.api as sm

# Load all datasets
def load_data():
    # Air freight data
    air_freight_data = {
        'Bangladesh': [195.867, 169.082, 171.582, 175.496, 182.412, 183.493, 190.831, 89.026, 84.219, 0.013, 164.4246, 193.6928, 152.319, 221.1869, 207.7584, 577.0985, 93.97936, 81.74598, 90.81641, 188.6607, 117.7832, 94.73743],
        'Bhutan': [0.00001, 0.00001, 0.2, 0.21, 0.246, 0.253, 0.263, 0.279, 0.264, 0.448, 0.421938, 0.483706, 0.471, 0.635292, 0.922884, 0.533804, 0.659101, 0.530672, 0.590916, 0.318844, 0.510072, 0.358154],
        'India': [547.662, 515.5, 546.34, 579.85, 724.03, 774.01, 842.35, 987.864, 1233.937, 1235.158, 1030.984, 1202.703, 1579.23, 1733.702, 1893.882, 1833.584, 1893.882, 2402.088, 2703.814, 1938.233, 876.1228, 907.928],
        'Sri Lanka': [255.708, 217.567, 203.126, 236.009, 312.627, 310.362, 325.413, 343.641, 331.457, 278.998, 330.0489, 364.5026, 405.4204, 386.12, 384.7087, 381.6332, 403.0756, 398.4735, 436.198, 394.05, 226.479, 412.484],
        'Maldives': [13.17, 0.008, 0.009, 0.009, 0.011, 0.013, 0.013, 0.013, 0.013, 0.013, 0.00001, 0.00001, 0.00001, 0.00001, 0.00001, 5.876706, 6.8728, 7.743646, 0.00001, 0.00001, 2.28629, 1.737502],
        'Myanmar': [0.774, 0.882, 1.848, 2.078, 2.722, 2.722, 2.788, 2.867, 2.83, 2.614, 2.06226, 3.53038, 8.929875, 2.861556, 3.90162, 3.385735, 5.005286, 4.833936, 4.742166, 8.30083, 1.242318, 18.36186],
        'Nepal': [16.997, 16.178, 5.477, 5.751, 6.73, 6.936, 7.212, 7.643, 7.233, 6.282, 6.463517, 6.466565, 5.762375, 5.759868, 4.5996, 4.536372, 4.85908, 4.56684, 8.84572, 5.947551, 13.68919, 17.30768],
        'Pakistan': [340.309, 371.228, 346.848, 346.907, 402.039, 402.039, 426.903, 431.872, 319.759, 319.759, 332.9573, 297.8635, 286.0757, 292.7808, 292.7808, 183.1737, 175.4744, 214.5236, 217.5041, 217.5041, 75.80583, 75.80583]
    }

    # Air passenger data (millions)
    air_passenger_data = {
        'Bangladesh': [1.35, 1.38, 1.42, 1.45, 1.52, 1.63, 1.78, 1.92, 2.06, 2.15, 2.47, 2.83, 3.12, 3.45, 3.82, 4.23, 4.68, 5.18, 5.75, 6.38, 1.91, 2.86],
        'Bhutan': [0.016, 0.018, 0.035, 0.042, 0.046, 0.048, 0.051, 0.054, 0.057, 0.061, 0.064, 0.068, 0.072, 0.076, 0.081, 0.086, 0.092, 0.098, 0.105, 0.112, 0.028, 0.042],
        'India': [32.56, 33.95, 35.73, 38.27, 42.33, 47.13, 51.89, 57.25, 49.87, 54.41, 64.73, 73.72, 80.29, 85.47, 90.41, 98.93, 119.58, 139.32, 164.04, 167.50, 50.25, 75.38],
        'Sri Lanka': [2.83, 2.92, 2.73, 2.85, 3.23, 3.48, 3.71, 3.87, 3.23, 2.93, 3.63, 4.15, 4.76, 5.29, 5.96, 6.82, 7.83, 8.97, 10.28, 11.32, 3.40, 5.09],
        'Maldives': [0.95, 1.07, 1.21, 1.35, 1.52, 1.71, 1.92, 2.16, 2.43, 2.73, 2.98, 3.25, 3.55, 3.88, 4.24, 4.63, 5.06, 5.53, 6.04, 6.60, 1.98, 2.97],
        'Myanmar': [1.02, 1.08, 1.15, 1.23, 1.31, 1.40, 1.49, 1.59, 1.70, 1.81, 1.93, 2.06, 2.20, 2.35, 2.51, 2.68, 2.86, 3.06, 3.27, 3.49, 1.05, 1.57],
        'Nepal': [1.28, 1.35, 1.42, 1.50, 1.58, 1.67, 1.76, 1.86, 1.96, 2.07, 2.19, 2.31, 2.44, 2.58, 2.73, 2.88, 3.05, 3.22, 3.41, 3.60, 1.08, 1.62],
        'Pakistan': [5.29, 5.48, 5.68, 5.89, 6.10, 6.33, 6.56, 6.81, 7.06, 7.33, 7.60, 7.89, 8.19, 8.50, 8.82, 9.16, 9.51, 9.87, 10.25, 10.64, 3.19, 4.79]
    }
    
    # GDP per capita data
    gdp_data = {
        'Bangladesh': [2825.3, 2912.894, 2968.874, 3035.897, 3169.824, 3318.834, 3497.664, 3705.357, 3883.51, 4064.161, 4231.41, 4440.369, 4646.386, 4901.069, 5133.756, 5405.386, 5719.072, 6029.268, 6388.638, 6813.646, 6984.943, 7366.49],
        'Bhutan': [3287.574, 3545.631, 3992.235, 6323.542, 6517.597, 6858.084, 7148.856, 8195.071, 8478.635, 9019.119, 9682.235, 10714.83, 11445.94, 12212.84, 11744.82, 12440.9, 13020.98, 13482.54, 13554.85, 14553.15, 12575.94, 13458.81],
        'India': [4639.039, 4848.556, 5076.164, 5352.508, 5700.049, 6134.167, 6583.351, 7096.388, 7569.253, 7868.148, 8353.457, 8936.992, 9530.291, 9866.017, 10064.68, 10027.54, 10262.6, 10687.64, 11372.1, 11986.47, 11729.37, 12757.67],
        'Sri Lanka': [4103.38, 3967.804, 4328.191, 4522.323, 4849.86, 5215.88, 5678.746, 6260.68, 6820.393, 7516.586, 7575.58, 8233.627, 8975.945, 10249.17, 11252.63, 11720.6, 12227.17, 13078.56, 13616.18, 14178.02, 14112.95, 12940.9],
        'Maldives': [8533.397, 8224.568, 8829.671, 10073.88, 11227.12, 9897.572, 12064.21, 12838.96, 13756.48, 12728.38, 13991.46, 13712.65, 13974.66, 14204.88, 15705.86, 17067.51, 18769.91, 19707.98, 21898.43, 20072.23, 15775.94, 21940.81],
        'Myanmar': [948.7483, 1068.826, 1203.826, 1384.529, 1600.844, 1860.454, 2152.867, 2458.857, 2748.079, 3039.8, 3348.129, 3579.405, 3845.153, 4143.63, 4376.388, 4458.691, 4459.54, 4706.432, 5581.277, 6101.372, 5740.99, 5178.447],
        'Nepal': [1316.829, 1388.47, 1390.454, 1453.184, 1542.449, 1627.839, 1717.786, 1809.324, 1942.153, 2028.957, 2139.227, 2247.997, 2365.835, 2458.022, 2901.198, 2957.306, 2976.125, 3604.708, 3956.126, 4260.674, 4235.575, 4546.23],
        'Pakistan': [3631.733, 3529.722, 3563.617, 3649.725, 3846.155, 4042.155, 4185.867, 4257.929, 4223.348, 4270.482, 4228.782, 4246.067, 4322.021, 4407.147, 4532.235, 4642.286, 4896.012, 5031.561, 5295.345, 5295.345, 5135.01, 5507.274]
    }
    
    # Exchange rate data
    exchange_data = {
        'Bangladesh': [51.14467, 55.80667, 57.888, 58.15004, 59.513, 64.32748, 68.93323, 68.87488, 68.59828, 69.03907, 69.64923, 74.1524, 81.86264, 77.94141, 77.64883, 78.44589, 78.47139, 80.43794, 83.4652, 84.45352, 84.87139, 85.03639],
        'Bhutan': [44.94161, 47.18641, 48.61032, 46.58328, 45.31647, 44.09998, 45.30701, 41.34853, 43.50518, 48.40527, 45.72581, 46.67047, 54.34723, 58.59785, 61.02951, 64.15194, 67.19531, 65.12157, 68.38947, 70.42034, 74.09957, 73.91801],
        'India': [44.94161, 47.18641, 48.61032, 46.58328, 45.31647, 44.09998, 45.30701, 41.34853, 43.50518, 48.40527, 45.72581, 46.67047, 54.34723, 58.59785, 61.02951, 64.15194, 67.19531, 65.12157, 68.38947, 70.42034, 74.09957, 73.91801],
        'Sri Lanka': [77.00512, 89.38301, 95.66207, 96.52193, 101.1943, 100.4981, 103.9144, 110.6232, 108.3338, 114.9448, 113.0645, 110.5632, 127.6034, 129.069, 130.5647, 135.8505, 145.5837, 152.4464, 162.4649, 178.7845, 185.5926, 198.7643],
        'Maldives': [11.77, 12.24, 12.8, 12.8, 12.8, 12.8, 12.8, 12.8, 12.8, 12.8, 12.8, 14.60201, 15.36464, 15.36464, 15.36464, 15.36464, 15.36464, 15.36464, 15.38204, 15.38127, 15.38127, 15.3727],
        'Myanmar': [6.518725, 6.748906, 6.682083, 6.138929, 5.805833, 5.818167, 5.842942, 5.616853, 5.441145, 5.576367, 5.634883, 5.444108, 5.406534, 5.535705, 984.3457, 1162.615, 1234.87, 1360.359, 1429.808, 1518.255, 1381.619, 1615.367],
        'Nepal': [71.0938, 74.94952, 77.87682, 76.14145, 73.67361, 71.3657, 72.75561, 66.41503, 69.7617, 77.57543, 73.26236, 74.02, 85.22578, 93.08439, 97.55484, 102.4051, 107.3838, 104.5119, 108.9301, 112.6095, 118.3452, 118.1341],
        'Pakistan': [53.64819, 61.92716, 59.72378, 57.752, 58.25786, 59.51448, 60.27134, 60.73852, 70.40803, 81.71289, 85.19382, 86.34338, 93.3952, 101.6289, 101.1001, 102.7693, 104.7691, 105.4552, 121.8241, 150.0363, 161.8385, 162.9063]
    }
    
    # Oil price data (same for all countries)
    oil_price = [30.33, 25.92, 26.09, 31.13, 41.44, 56.44, 66.04, 72.28, 99.56, 61.65, 79.43, 95.05, 94.16, 97.94, 93.31, 48.71, 43.15, 50.91, 64.82, 57.01, 39.31, 67.96]
    
    # Create DataFrames
    years = list(range(2000, 2022))
    df_freight = pd.DataFrame(air_freight_data, index=years)
    df_passenger = pd.DataFrame(air_passenger_data, index=years)
    df_gdp = pd.DataFrame(gdp_data, index=years)
    df_exchange = pd.DataFrame(exchange_data, index=years)
    df_oil = pd.DataFrame({'Oil_Price': oil_price}, index=years)
    
    return df_freight, df_passenger, df_gdp, df_exchange, df_oil

def perform_unit_root_tests(df):
    """Perform ADF tests on all variables"""
    results = {}
    for column in df.columns:
        result = adfuller(df[column])
        results[column] = {
            'ADF Statistic': result[0],
            'p-value': result[1],
            'Critical values': result[4],
            'Is Stationary': result[1] < 0.05
        }
    return results

def prepare_data_for_analysis(df):
    """Prepare data by taking first differences and calculating growth rates"""
    df_transformed = pd.DataFrame(index=df.index)
    
    # Add first differences
    for column in df.columns:
        df_transformed[f'd_{column}'] = df[column].diff()
    
    # Add growth rates
    for column in df.columns:
        df_transformed[f'g_{column}'] = df[column].pct_change() * 100
    
    # Add levels
    df_transformed = pd.concat([df_transformed, df], axis=1)
    return df_transformed.dropna()

def perform_granger_causality(data, variables, max_lags=4):
    """Perform Granger causality tests"""
    results = {}
    for v1 in variables:
        for v2 in variables:
            if v1 != v2:
                try:
                    gc_res = grangercausalitytests(data[[v1, v2]], maxlag=max_lags, verbose=False)
                    p_values = [gc_res[i+1][0]['ssr_chi2test'][1] for i in range(max_lags)]
                    results[f"{v1} → {v2}"] = {
                        'min_p_value': min(p_values),
                        'significant_lags': [i+1 for i, p in enumerate(p_values) if p < 0.05]
                    }
                except:
                    results[f"{v1} → {v2}"] = {
                        'min_p_value': None,
                        'significant_lags': []
                    }
    return results

def plot_country_transport_analysis(country, df_freight, df_passenger, df_gdp, df_exchange, df_oil):
    """Create analysis plots for both freight and passenger data"""
    # Create two separate figures for freight and passenger analysis
    for transport_type, transport_data in [('Freight', df_freight), ('Passenger', df_passenger)]:
        fig, axes = plt.subplots(2, 2, figsize=(15, 15))
        fig.suptitle(f'{transport_type} Analysis for {country}', fontsize=16)
        
        axes = axes.flatten()
        
        # 1. Transport vs GDP
        sns.scatterplot(data=pd.DataFrame({
            'GDP': df_gdp[country],
            transport_type: transport_data[country]
        }), x='GDP', y=transport_type, ax=axes[0])
        axes[0].set_title(f'{transport_type} vs GDP')
        
        x = df_gdp[country]
        y = transport_data[country]
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        line = slope * x + intercept
        axes[0].plot(x, line, color='red', label=f'R² = {r_value**2:.3f}\np = {p_value:.3f}')
        axes[0].legend()
        
        # 2. Transport vs Exchange Rate
        sns.scatterplot(data=pd.DataFrame({
            'Exchange Rate': df_exchange[country],
            transport_type: transport_data[country]
        }), x='Exchange Rate', y=transport_type, ax=axes[1])
        axes[1].set_title(f'{transport_type} vs Exchange Rate')
        
        x = df_exchange[country]
        y = transport_data[country]
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        line = slope * x + intercept
        axes[1].plot(x, line, color='red', label=f'R² = {r_value**2:.3f}\np = {p_value:.3f}')
        axes[1].legend()
        
        # 3. Transport vs Oil Price
        sns.scatterplot(data=pd.DataFrame({
            'Oil Price': df_oil['Oil_Price'],
            transport_type: transport_data[country]
        }), x='Oil Price', y=transport_type, ax=axes[2])
        axes[2].set_title(f'{transport_type} vs Oil Price')
        
        x = df_oil['Oil_Price']
        y = transport_data[country]
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        line = slope * x + intercept
        axes[2].plot(x, line, color='red', label=f'R² = {r_value**2:.3f}\np = {p_value:.3f}')
        axes[2].legend()
        
        # 4. Time Series Plot
        axes[3].plot(transport_data.index, transport_data[country], label=transport_type)
        axes[3].set_title(f'{transport_type} Time Series')
        axes[3].set_xlabel('Year')
        axes[3].legend()
        
        plt.tight_layout()
        plt.savefig(f'{country}_{transport_type.lower()}_analysis.png')
        plt.close()

def create_regression_panel(df_freight, df_passenger, df_gdp, df_exchange, df_oil, transport_type='Freight'):
    """Create regression panel table with coefficients and t-statistics"""
    results_dict = {}
    
    for country in df_freight.columns:
        # Prepare data
        if transport_type == 'Freight':
            y = df_freight[country]
        else:
            y = df_passenger[country]
            
        X = pd.DataFrame({
            'GDP': df_gdp[country],
            'Exchange_Rate': df_exchange[country],
            'Oil_Price': df_oil['Oil_Price']
        })
        
        # Add constant
        X = sm.add_constant(X)
        
        # Run regression
        model = sm.OLS(y, X).fit()
        
        # Format results with coefficients, t-stats, and significance stars
        results = []
        for var, coef, tval, pval in zip(X.columns, model.params, model.tvalues, model.pvalues):
            stars = ''
            if pval < 0.01:
                stars = '***'
            elif pval < 0.05:
                stars = '**'
            elif pval < 0.1:
                stars = '*'
            results.append(f"{coef:.3f}{stars}\n({tval:.3f})")
        
        # Store results
        results_dict[country] = {
            'Constant': results[0],
            'GDP': results[1],
            'Exchange Rate': results[2],
            'Oil Price': results[3],
            'R²': f"{model.rsquared:.3f}",
            'N': len(y)
        }
    
    # Create panel DataFrame
    panel = pd.DataFrame(results_dict).T
    
    # Add notes
    notes = "Notes: t-statistics in parentheses\n*** p<0.01, ** p<0.05, * p<0.1"
    
    return panel, notes

def main():
    # Load data
    print("Loading data...")
    df_freight, df_passenger, df_gdp, df_exchange, df_oil = load_data()
    
    # Create regression panels for both freight and passenger
    for transport_type in ['Freight', 'Passenger']:
        panel, notes = create_regression_panel(df_freight, df_passenger, df_gdp, df_exchange, df_oil, transport_type)
        
        # Save regression panel to Excel
        with pd.ExcelWriter(f'{transport_type.lower()}_regression_panel.xlsx') as writer:
            panel.to_excel(writer, sheet_name='Regression Results')
            # Add notes in a separate sheet
            pd.DataFrame({'Notes': [notes]}).to_excel(writer, sheet_name='Notes')
    
    # Continue with existing analysis
    countries = df_freight.columns
    
    for country in countries:
        print(f"\nAnalyzing {country}...")
        
        # Create country-specific datasets for both freight and passenger
        df_country_freight = pd.DataFrame({
            'Air_Freight': df_freight[country],
            'GDP': df_gdp[country],
            'Exchange_Rate': df_exchange[country],
            'Oil_Price': df_oil['Oil_Price']
        })
        
        df_country_passenger = pd.DataFrame({
            'Air_Passenger': df_passenger[country],
            'GDP': df_gdp[country],
            'Exchange_Rate': df_exchange[country],
            'Oil_Price': df_oil['Oil_Price']
        })
        
        # Perform analysis for both freight and passenger data
        for transport_type, df in [('Freight', df_country_freight), ('Passenger', df_country_passenger)]:
            # Unit root tests
            unit_root_results = perform_unit_root_tests(df)
            
            # Prepare transformed data
            df_transformed = prepare_data_for_analysis(df)
            
            # Perform Granger causality tests
            granger_results = perform_granger_causality(
                df_transformed,
                [f'Air_{transport_type}', 'GDP', 'Exchange_Rate', 'Oil_Price'],
                max_lags=4
            )
            
            # Save results
            with pd.ExcelWriter(f'{country}_{transport_type.lower()}_analysis.xlsx') as writer:
                df.to_excel(writer, sheet_name='Original Data')
                df_transformed.to_excel(writer, sheet_name='Transformed Data')
                pd.DataFrame(unit_root_results).T.to_excel(writer, sheet_name='Unit Root Tests')
                pd.DataFrame(granger_results).T.to_excel(writer, sheet_name='Granger Causality Tests')
                df.corr().to_excel(writer, sheet_name='Correlation Matrix')
        
        # Create visualizations
        plot_country_transport_analysis(country, df_freight, df_passenger, df_gdp, df_exchange, df_oil)
    
    # Create comparative analysis
    print("\nCreating comparative analysis...")
    
    summary_stats = pd.DataFrame({
        'Mean Air Freight': df_freight.mean(),
        'Std Air Freight': df_freight.std(),
        'Mean Air Passenger': df_passenger.mean(),
        'Std Air Passenger': df_passenger.std(),
        'GDP Growth (%)': ((df_gdp.iloc[-1] / df_gdp.iloc[0]) - 1) * 100,
        'Exchange Rate Change (%)': ((df_exchange.iloc[-1] / df_exchange.iloc[0]) - 1) * 100
    })
    
    with pd.ExcelWriter('comparative_transport_analysis.xlsx') as writer:
        summary_stats.to_excel(writer, sheet_name='Summary Statistics')
        
        # Correlation matrices for each country
        for country in countries:
            df_country = pd.DataFrame({
                'Air_Freight': df_freight[country],
                'Air_Passenger': df_passenger[country],
                'GDP': df_gdp[country],
                'Exchange_Rate': df_exchange[country],
                'Oil_Price': df_oil['Oil_Price']
            })
            df_country.corr().to_excel(writer, sheet_name=f'{country[:31]} Correlations')
    
    print("\nAnalysis complete!")
    print("Individual country results saved as '[Country]_[freight/passenger]_analysis.xlsx'")
    print("Comparative analysis saved as 'comparative_transport_analysis.xlsx'")
    print("Visualizations saved as '[Country]_[freight/passenger]_analysis.png'")

if __name__ == "__main__":
    main() 