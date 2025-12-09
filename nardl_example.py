import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    linear_reset,
    breaks_cusumolsresid,
    recursive_olsresiduals,
)
from multi_transport_analysis import load_data
import os

def create_partial_sums(series):
    """
    Create positive and negative partial sums of changes in a series
    Returns: positive changes, negative changes
    """
    # Calculate first differences
    diff = series.diff()
    
    # Create positive and negative changes
    pos_changes = diff.copy()
    neg_changes = diff.copy()
    
    pos_changes[pos_changes < 0] = 0
    neg_changes[neg_changes > 0] = 0
    
    # Calculate cumulative sums
    pos_sum = pos_changes.cumsum()
    neg_sum = neg_changes.cumsum()
    
    return pos_sum, neg_sum

def prepare_nardl_data(country, transport_type='freight'):
    """
    Load and prepare data for NARDL analysis
    Returns log-transformed data with decomposed variables
    """
    # Load all datasets
    df_freight, df_passenger, df_gdp, df_exchange, df_oil = load_data()
    
    # Create dataframe with all variables
    data = pd.DataFrame({
        'AF': df_freight[country] if transport_type == 'freight' else df_passenger[country],
        'y': df_gdp[country],
        'p': df_exchange[country],
        'oil': df_oil['Oil_Price']
    })
    
    # Handle zero values before log transformation
    min_nonzero = data[data['AF'] > 0]['AF'].min()
    if pd.notnull(min_nonzero):
        replacement_value = min_nonzero * 0.1
    else:
        replacement_value = 0.01
    
    data = data.replace(0, replacement_value)
    
    # Take natural log of all variables
    log_data = np.log(data)
    
    # Create partial sums for GDP, exchange rate, and oil price
    y_pos, y_neg = create_partial_sums(log_data['y'])
    p_pos, p_neg = create_partial_sums(log_data['p'])
    oil_pos, oil_neg = create_partial_sums(log_data['oil'])
    
    # Add decomposed variables to the dataset
    log_data['y_pos'] = y_pos
    log_data['y_neg'] = y_neg
    log_data['p_pos'] = p_pos
    log_data['p_neg'] = p_neg
    log_data['oil_pos'] = oil_pos
    log_data['oil_neg'] = oil_neg
    
    # Drop any rows with missing values
    log_data = log_data.dropna()
    
    return log_data

def create_nardl_data(data, p=4):
    """
    Create data for NARDL estimation with p lags
    """
    y = data['AF']
    X = data[['y_pos', 'y_neg', 'p_pos', 'p_neg', 'oil_pos', 'oil_neg']]
    
    # Create lags of dependent variable
    for i in range(1, p + 1):
        y_lagged = y.shift(i)
        X[f'AF_lag{i}'] = y_lagged
    
    # Drop rows with NaN due to lagging
    y = y[p:]
    X = X[p:]
    
    return y, X

def estimate_nardl_model(data, country, transport_type='freight'):
    """
    Estimate NARDL model using OLS
    """
    try:
        # Create NARDL data with 4 lags
        y, X = create_nardl_data(data, p=4)
        
        # Add constant
        X = sm.add_constant(X)
        
        # Estimate model
        model = OLS(y, X)
        results = model.fit()
        
        # Print summary for diagnostics
        print(f"\nNARDL Model Summary for {country} ({transport_type.title()}):")
        print("="*50)
        print(results.summary())
        
        # Get parameters and standard errors
        params = results.params.to_dict()
        std_errors = results.bse.to_dict()
        
        # Diagnostics
        f_stat = results.fvalue if hasattr(results, "fvalue") else np.nan
        f_pvalue = results.f_pvalue if hasattr(results, "f_pvalue") else np.nan

        # Error-correction term proxy (ECT-1): sum of AR terms minus 1
        ar_terms = [params.get(f"AF_lag{i}", 0) for i in range(1, 5)]
        ect_coeff = sum(ar_terms) - 1

        # LM (Breusch-Godfrey) for autocorrelation (lag 1)
        try:
            lm_stat, lm_pvalue, _, _ = acorr_breusch_godfrey(results, nlags=1)
        except Exception:
            lm_stat, lm_pvalue = np.nan, np.nan

        # Ramsey RESET (specification)
        try:
            reset_res = linear_reset(results, power=2, use_f=True)
            reset_stat, reset_pvalue = reset_res.fvalue, reset_res.pvalue
        except Exception:
            reset_stat, reset_pvalue = np.nan, np.nan

        # CUSUM and CUSUMSQ (stability)
        try:
            cusum_stat, cusum_pvalue, _ = breaks_cusumolsresid(results.resid, ddof=results.df_model)
        except Exception:
            cusum_stat, cusum_pvalue = np.nan, np.nan
        try:
            # CUSUMSQ is not directly provided; use squared residuals test proxy
            cusumsq_stat, cusumsq_pvalue, _ = breaks_cusumolsresid(results.resid**2, ddof=results.df_model)
        except Exception:
            cusumsq_stat, cusumsq_pvalue = np.nan, np.nan

        # Wald-S (joint significance of AR lags)
        try:
            ar_params = [name for name in results.params.index if name.startswith("AF_lag")]
            if ar_params:
                R = np.zeros((len(ar_params), len(results.params)))
                for i, p in enumerate(ar_params):
                    idx = results.params.index.get_loc(p)
                    R[i, idx] = 1
                wald_res = results.wald_test(R)
                wald_stat, wald_pvalue = float(wald_res.statistic), float(wald_res.pvalue)
            else:
                wald_stat, wald_pvalue = np.nan, np.nan
        except Exception:
            wald_stat, wald_pvalue = np.nan, np.nan

        # Calculate long-run effects
        long_run = calculate_nardl_long_run_effects(params, std_errors)
        
        # Store coefficients
        coefficients = {
            'Country': country,
            'Transport_Type': transport_type,
            'Short_run': {
                'Constant': (params.get('const', np.nan), std_errors.get('const', np.nan)),
                'AF_lag1': (params.get('AF_lag1', np.nan), std_errors.get('AF_lag1', np.nan)),
                'AF_lag2': (params.get('AF_lag2', np.nan), std_errors.get('AF_lag2', np.nan)),
                'AF_lag3': (params.get('AF_lag3', np.nan), std_errors.get('AF_lag3', np.nan)),
                'AF_lag4': (params.get('AF_lag4', np.nan), std_errors.get('AF_lag4', np.nan)),
                'GDP_pos': (params.get('y_pos', np.nan), std_errors.get('y_pos', np.nan)),
                'GDP_neg': (params.get('y_neg', np.nan), std_errors.get('y_neg', np.nan)),
                'Exchange_Rate_pos': (params.get('p_pos', np.nan), std_errors.get('p_pos', np.nan)),
                'Exchange_Rate_neg': (params.get('p_neg', np.nan), std_errors.get('p_neg', np.nan)),
                'Oil_Price_pos': (params.get('oil_pos', np.nan), std_errors.get('oil_pos', np.nan)),
                'Oil_Price_neg': (params.get('oil_neg', np.nan), std_errors.get('oil_neg', np.nan))
            },
            'Long_run': long_run,
            'Model_fit': {
                'Log_Likelihood': results.llf,
                'AIC': results.aic,
                'BIC': results.bic,
                'R_squared': results.rsquared,
                'Adj_R_squared': results.rsquared_adj,
                'F_stat': f_stat,
                'F_pvalue': f_pvalue,
                'ECT_minus1': ect_coeff,
                'LM_stat': lm_stat,
                'LM_pvalue': lm_pvalue,
                'RESET_stat': reset_stat,
                'RESET_pvalue': reset_pvalue,
                'CUSUM_stat': cusum_stat,
                'CUSUM_pvalue': cusum_pvalue,
                'CUSUMSQ_stat': cusumsq_stat,
                'CUSUMSQ_pvalue': cusumsq_pvalue,
                'Wald_AR_stat': wald_stat,
                'Wald_AR_pvalue': wald_pvalue
            }
        }
        
        return results, coefficients
    
    except Exception as e:
        print(f"Error estimating NARDL model for {country} ({transport_type}): {str(e)}")
        return None, None

def calculate_nardl_long_run_effects(params, std_errors):
    """
    Calculate long-run effects for NARDL model with asymmetric effects
    """
    try:
        # Get AR coefficients
        ar_coeff1 = params.get('AF_lag1', 0)
        ar_coeff2 = params.get('AF_lag2', 0)
        ar_coeff3 = params.get('AF_lag3', 0)
        ar_coeff4 = params.get('AF_lag4', 0)
        denominator = 1 - (ar_coeff1 + ar_coeff2 + ar_coeff3 + ar_coeff4)
        
        # Calculate long-run coefficients for positive and negative changes
        lr_gdp_pos = params.get('y_pos', 0) / denominator if denominator != 0 else np.nan
        lr_gdp_neg = params.get('y_neg', 0) / denominator if denominator != 0 else np.nan
        lr_exchange_pos = params.get('p_pos', 0) / denominator if denominator != 0 else np.nan
        lr_exchange_neg = params.get('p_neg', 0) / denominator if denominator != 0 else np.nan
        lr_oil_pos = params.get('oil_pos', 0) / denominator if denominator != 0 else np.nan
        lr_oil_neg = params.get('oil_neg', 0) / denominator if denominator != 0 else np.nan
        
        # Calculate standard errors
        lr_gdp_pos_se = abs(std_errors.get('y_pos', 0) / denominator) if denominator != 0 else np.nan
        lr_gdp_neg_se = abs(std_errors.get('y_neg', 0) / denominator) if denominator != 0 else np.nan
        lr_exchange_pos_se = abs(std_errors.get('p_pos', 0) / denominator) if denominator != 0 else np.nan
        lr_exchange_neg_se = abs(std_errors.get('p_neg', 0) / denominator) if denominator != 0 else np.nan
        lr_oil_pos_se = abs(std_errors.get('oil_pos', 0) / denominator) if denominator != 0 else np.nan
        lr_oil_neg_se = abs(std_errors.get('oil_neg', 0) / denominator) if denominator != 0 else np.nan
        
        return {
            'GDP_pos': (lr_gdp_pos, lr_gdp_pos_se),
            'GDP_neg': (lr_gdp_neg, lr_gdp_neg_se),
            'Exchange_Rate_pos': (lr_exchange_pos, lr_exchange_pos_se),
            'Exchange_Rate_neg': (lr_exchange_neg, lr_exchange_neg_se),
            'Oil_Price_pos': (lr_oil_pos, lr_oil_pos_se),
            'Oil_Price_neg': (lr_oil_neg, lr_oil_neg_se)
        }
    except Exception as e:
        print(f"Error calculating long-run effects: {str(e)}")
        return {
            'GDP_pos': (np.nan, np.nan),
            'GDP_neg': (np.nan, np.nan),
            'Exchange_Rate_pos': (np.nan, np.nan),
            'Exchange_Rate_neg': (np.nan, np.nan),
            'Oil_Price_pos': (np.nan, np.nan),
            'Oil_Price_neg': (np.nan, np.nan)
        }

def plot_nardl_results(results, data, country, transport_type='freight', output_dir='thesis_figures'):
    """
    Plot actual vs fitted values and asymmetric responses
    """
    if results is not None:
        try:
            # Create figure with two subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot 1: Actual vs Fitted
            y, X = create_nardl_data(data, p=4)
            X = sm.add_constant(X)
            fitted = results.fittedvalues
            years = data.index[4:]
            
            ax1.plot(years, y, label='Actual', marker='o', linestyle='-', linewidth=2)
            ax1.plot(years, fitted, label='Fitted', marker='s', linestyle='--', linewidth=2)
            ax1.set_title(f'NARDL Model Fit - {country} ({transport_type.title()})', fontsize=12)
            ax1.set_xlabel('Year', fontsize=10)
            ax1.set_ylabel(f'ln({transport_type.title()} Transport)', fontsize=10)
            ax1.legend(fontsize=10)
            ax1.grid(True, linestyle=':', alpha=0.6)
            
            if len(years) > 10:
                ax1.set_xticks(years[::2])
            ax1.tick_params(axis='x', rotation=45)
            
            # Plot 2: Asymmetric Responses (improved aesthetics)
            params = results.params
            gdp_pos = params.get('y_pos', 0)
            gdp_neg = params.get('y_neg', 0)
            er_pos = params.get('p_pos', 0)
            er_neg = params.get('p_neg', 0)

            variables = ['GDP', 'Exchange Rate']
            pos_effects = np.array([gdp_pos, er_pos])
            neg_effects = np.array([gdp_neg, er_neg])

            x = np.arange(len(variables))
            width = 0.32

            pos_bars = ax2.bar(x - width/2, pos_effects, width,
                               label='Positive', color='#4CAF50', alpha=0.75)
            neg_bars = ax2.bar(x + width/2, neg_effects, width,
                               label='Negative', color='#E64A19', alpha=0.75)

            # Zero line for reference
            ax2.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.7)

            # Value labels
            for bar in list(pos_bars) + list(neg_bars):
                height = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width()/2,
                    height,
                    f"{height:.2f}",
                    ha='center',
                    va='bottom' if height >= 0 else 'top',
                    fontsize=9
                )

            ax2.set_title('Asymmetric Effects (Positive vs Negative)', fontsize=12)
            ax2.set_xticks(x)
            ax2.set_xticklabels(variables, fontsize=10)
            ax2.legend()
            ax2.grid(True, linestyle=':', alpha=0.6)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/{country}_{transport_type}_nardl_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

            # CUSUM / CUSUMSQ diagnostics plot
            try:
                rresid, rresid_std, cusum, cusum_sq = recursive_olsresiduals(results, alpha=0.05)
            except Exception:
                out = recursive_olsresiduals(results)
                rresid, rresid_std, cusum, cusum_sq = out[0], out[1], out[2], out[3]

            # 5% critical bounds (reference from breaks_cusumolsresid)
            try:
                _, _, crit_cusum = breaks_cusumolsresid(results.resid, ddof=results.df_model, alpha=0.05)
                cusum_bound = float(crit_cusum)
            except Exception:
                cusum_bound = None
            try:
                _, _, crit_cusumsq = breaks_cusumolsresid(results.resid ** 2, ddof=results.df_model, alpha=0.05)
                cusumsq_bound = float(crit_cusumsq)
            except Exception:
                cusumsq_bound = None

            yrs_cusum = years[-len(cusum):]
            fig_c, axes_c = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
            axes_c[0].plot(yrs_cusum, cusum, color='#1565C0', linewidth=2, label='CUSUM')
            axes_c[0].axhline(0, color='black', linestyle='--', linewidth=1)
            if cusum_bound is not None:
                axes_c[0].axhline(cusum_bound, color='gray', linestyle='--', linewidth=1, alpha=0.8, label='5% bound')
                axes_c[0].axhline(-cusum_bound, color='gray', linestyle='--', linewidth=1, alpha=0.8)
            axes_c[0].set_title(f'CUSUM — {country} ({transport_type})', fontsize=11)
            axes_c[0].grid(True, linestyle=':', alpha=0.6)

            axes_c[1].plot(yrs_cusum, cusum_sq, color='#D84315', linewidth=2, label='CUSUMSQ')
            axes_c[1].axhline(0, color='black', linestyle='--', linewidth=1)
            if cusumsq_bound is not None:
                axes_c[1].axhline(cusumsq_bound, color='gray', linestyle='--', linewidth=1, alpha=0.8, label='5% bound')
                axes_c[1].axhline(-cusumsq_bound, color='gray', linestyle='--', linewidth=1, alpha=0.8)
            axes_c[1].set_title('CUSUM of Squares', fontsize=11)
            axes_c[1].grid(True, linestyle=':', alpha=0.6)

            plt.tight_layout()
            os.makedirs(output_dir, exist_ok=True)
            cusum_path = f"{output_dir}/{country}_{transport_type}_nardl_cusum.png"
            plt.savefig(cusum_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"Successfully created NARDL plots for {country} ({transport_type})")
            print(f"Saved CUSUM diagnostics: {cusum_path}")
        except Exception as e:
            print(f"Error plotting NARDL results for {country} ({transport_type}): {str(e)}")

def create_nardl_excel_summary(all_coefficients, output_file='thesis_results/NARDL_Results.xlsx'):
    """
    Create a comprehensive Excel file with all NARDL results
    """
    try:
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # 1. Short-run coefficients
            short_run_data = []
            for country_results in all_coefficients:
                if country_results is not None:
                    row = {
                        'Country': country_results['Country'],
                        'Transport_Type': country_results['Transport_Type']
                    }
                    for param, (coef, se) in country_results['Short_run'].items():
                        row[f'{param}_coef'] = coef
                        row[f'{param}_se'] = se
                        if se != 0 and not np.isnan(se):
                            tstat = coef / se
                            pval = 2 * (1 - stats.norm.cdf(abs(tstat)))
                            row[f'{param}_tstat'] = tstat
                            row[f'{param}_pval'] = pval
                            stars = ''
                            if pval < 0.01:
                                stars = '***'
                            elif pval < 0.05:
                                stars = '**'
                            elif pval < 0.1:
                                stars = '*'
                            row[f'{param}_sig'] = stars
                        else:
                            row[f'{param}_tstat'] = np.nan
                            row[f'{param}_pval'] = np.nan
                            row[f'{param}_sig'] = ''
                    short_run_data.append(row)
            
            if short_run_data:
                short_run_df = pd.DataFrame(short_run_data)
                short_run_df.to_excel(writer, sheet_name='Short-run Coefficients', index=False)
            
            # 2. Long-run coefficients
            long_run_data = []
            for country_results in all_coefficients:
                if country_results is not None:
                    row = {
                        'Country': country_results['Country'],
                        'Transport_Type': country_results['Transport_Type']
                    }
                    for param, (coef, se) in country_results['Long_run'].items():
                        row[f'{param}_coef'] = coef
                        row[f'{param}_se'] = se
                        if se != 0 and not np.isnan(se):
                            tstat = coef / se
                            pval = 2 * (1 - stats.norm.cdf(abs(tstat)))
                            row[f'{param}_tstat'] = tstat
                            row[f'{param}_pval'] = pval
                            stars = ''
                            if pval < 0.01:
                                stars = '***'
                            elif pval < 0.05:
                                stars = '**'
                            elif pval < 0.1:
                                stars = '*'
                            row[f'{param}_sig'] = stars
                        else:
                            row[f'{param}_tstat'] = np.nan
                            row[f'{param}_pval'] = np.nan
                            row[f'{param}_sig'] = ''
                    long_run_data.append(row)
            
            if long_run_data:
                long_run_df = pd.DataFrame(long_run_data)
                long_run_df.to_excel(writer, sheet_name='Long-run Coefficients', index=False)
            
            # 3. Model fit statistics
            fit_data = []
            for country_results in all_coefficients:
                if country_results is not None:
                    row = {
                        'Country': country_results['Country'],
                        'Transport_Type': country_results['Transport_Type']
                    }
                    row.update(country_results['Model_fit'])
                    fit_data.append(row)
            
            if fit_data:
                fit_df = pd.DataFrame(fit_data)
                fit_df.to_excel(writer, sheet_name='Model Fit Statistics', index=False)
                
                # Diagnostics table for quick access
                diag_cols = [
                    'Country','Transport_Type',
                    'F_stat','F_pvalue','ECT_minus1',
                    'LM_stat','LM_pvalue',
                    'RESET_stat','RESET_pvalue',
                    'CUSUM_stat','CUSUM_pvalue',
                    'CUSUMSQ_stat','CUSUMSQ_pvalue',
                    'Wald_AR_stat','Wald_AR_pvalue'
                ]
                diag_df = fit_df[[c for c in diag_cols if c in fit_df.columns]]
                diag_df.to_excel(writer, sheet_name='Diagnostics', index=False)
            
            print(f"Successfully created NARDL Excel summary at {output_file}")
    except Exception as e:
        print(f"Error creating NARDL Excel summary: {str(e)}")

def main():
    # Create output directories
    os.makedirs('thesis_figures', exist_ok=True)
    os.makedirs('thesis_results', exist_ok=True)
    
    # List of countries
    countries = ['Bangladesh', 'Bhutan', 'India', 'Sri Lanka', 
                'Maldives', 'Myanmar', 'Nepal', 'Pakistan']
    
    # Store all results
    all_coefficients = []
    
    print("\nStarting NARDL Analysis (4 Lags):")
    print("="*50)
    
    # Analyze each country for both transport types
    for transport_type in ['freight', 'passenger']:
        for country in countries:
            print(f"\nAnalyzing {country} ({transport_type})...")
            
            try:
                # Prepare data
                data = prepare_nardl_data(country, transport_type)
                
                # Skip countries with insufficient data
                if len(data) < 6:  # Need at least 6 observations for NARDL(4)
                    print(f"Skipping {country} due to insufficient data")
                    continue
                
                if data['AF'].std() == 0:  # Skip if no variation
                    print(f"Skipping {country} due to zero variance in data")
                    continue
                
                # Estimate model
                results, coefficients = estimate_nardl_model(data, country, transport_type)
                
                if results is not None:
                    # Plot results
                    plot_nardl_results(results, data, country, transport_type)
                    all_coefficients.append(coefficients)
                    print(f"Successfully estimated NARDL model for {country} ({transport_type})")
            except Exception as e:
                print(f"Error processing {country} ({transport_type}): {str(e)}")
    
    # Create Excel summary
    if all_coefficients:
        create_nardl_excel_summary(all_coefficients)
        print("\nNARDL Analysis complete!")
        print("Results saved in:")
        print("1. thesis_figures/ - Individual country plots")
        print("2. thesis_results/NARDL_Results.xlsx - Comprehensive results summary")
    else:
        print("\nNo successful model estimations to report.")

if __name__ == "__main__":
    main() 