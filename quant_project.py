import os
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller
from arch.unitroot import PhillipsPerron
import tabulate
import sys
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Ellipse
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 10


TRADING_DAYS_YEAR = 252
TARGET_TRADING_DAYS = 1512
HAR_HORIZON = 21
VIX_SCALE = 100.0
FORECAST_DAYS = 21

class VolatilityProject:
    def __init__(self):
        self.data = None
        self.models = {}
        self.signals = None
        self.forecast_df = None
        self.is_loaded = False
        self.vrp_df = None


    def fetch_data(self):
        print("\n" + "="*70)
        print("  PHASE 1: DATA COLLECTION")
        print("="*70)
        print(f"[*] Fetching last {TARGET_TRADING_DAYS} trading days...")
        
        try:
            sp500_raw = yf.download("^GSPC", period="7y", progress=False)
            vix_raw = yf.download("^VIX", period="7y", progress=False)
            
            if sp500_raw.empty or vix_raw.empty:
                print("[!] Error: Downloaded data is empty.")
                return False

            if isinstance(sp500_raw.columns, pd.MultiIndex):
                sp500_close = sp500_raw[('Close', '^GSPC')].dropna()
                vix_close = vix_raw[('Close', '^VIX')].dropna()
            else:
                sp500_close = sp500_raw['Close'].dropna()
                vix_close = vix_raw['Close'].dropna()

            sp500_close = pd.Series(sp500_close.values, index=sp500_close.index, name='SP500')
            vix_close = pd.Series(vix_close.values, index=vix_close.index, name='VIX')
            
            df = pd.DataFrame({'SP500': sp500_close, 'VIX': vix_close}).dropna()
            
            if len(df) < TARGET_TRADING_DAYS:
                print(f"[!] Warning: Only {len(df)} trading days available")
            
            df = df.tail(TARGET_TRADING_DAYS)
            
            df["Log_Return"] = np.log(df["SP500"] / df["SP500"].shift(1))
            df = df.dropna()
            
            df["RV_Daily"] = df["Log_Return"] ** 2
            df["IV_Annual"] = (df["VIX"] / VIX_SCALE) ** 2
            
            self.data = df
            self.is_loaded = True
            
            print(f"[Ok] Data loaded successfully")
            print(f"    Date Range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"    Total Trading Days: {len(self.data)}")
            print(f"    Latest VIX: {self.data['VIX'].iloc[-1]:.2f}")
            print(f"    Latest S&P 500: {self.data['SP500'].iloc[-1]:,.2f}")
            return True
            
        except Exception as e:
            print(f"[!] Error fetching  {e}")
            return False


    def fit_har_model(self):
        if not self.is_loaded:
            print("[!] Error: Data not loaded.")
            return False

        print("\n" + "="*70)
        print("  PHASE 2: HAR-log-X MODEL FITTING")
        print("="*70)
        print("[*] Training HAR-log-X (log-space + VIX + leverage)...")

        df = self.data.copy()
        rv    = df["RV_Daily"].values
        iv    = df["IV_Annual"].values   
        ret   = df["Log_Return"].values    

        # Log-transformed regressors 
        eps = 1e-10
        log_rv  = np.log(rv + eps)
        log_iv  = np.log(iv + eps)

        har_d   = pd.Series(log_rv)
        har_w   = pd.Series(log_rv).rolling(window=5).mean()
        har_m   = pd.Series(log_rv).rolling(window=22).mean()
        iv_feat = pd.Series(log_iv)
        # Leverage: indicator × log_RV (asymmetric effect of negative returns)
        lev     = pd.Series(np.where(ret < 0, log_rv, 0.0))

        # log 21-day and sum of future RV 
        raw_target = pd.Series(rv).rolling(window=HAR_HORIZON).sum().shift(-HAR_HORIZON)
        log_target = np.log(raw_target + eps)

        train_df = pd.DataFrame({
            "d": har_d, "w": har_w, "m": har_m,
            "iv": iv_feat, "lev": lev, "y": log_target
        }).dropna()

        if train_df.empty:
            print("[!] Error: Not enough data.")
            return False

        X = np.column_stack([
            np.ones(len(train_df)),
            train_df[["d", "w", "m", "iv", "lev"]].values
        ])
        y = train_df["y"].values

        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_pred = X @ beta
        r2 = 1 - np.sum((y - y_pred)**2) / np.sum((y - y.mean())**2)

        self.models["HAR"] = {
            "beta": beta,
            "R2": r2,
            "log_scale": True,          
            "features": ["Intercept", "log_RV_d", "log_RV_w", "log_RV_m",
                         "log_IV", "Leverage"]
        }

        print(f"[Ok] HAR-log-X Model Fitted")
        print(f"    R²: {r2:.4f}")
        print(f"    Observations: {len(train_df)}")
        print(f"\n    Coefficients:")
        feat_names = self.models["HAR"]["features"]
        for name, b in zip(feat_names, beta):
            print(f"      {name:<14}: {b:.6f}")
        return True


    def forecast_next_21_days(self):
        if "HAR" not in self.models:
            print("[!] Error: HAR model not fitted.")
            return False

        print("\n" + "="*70)
        print("  PHASE 3: 21-DAY FORWARD FORECAST (DIRECT)")
        print("="*70)
        print("[*] Computing direct 21-day variance forecast...")
        
        df   = self.data.copy()
        rv   = df["RV_Daily"].values
        iv   = df["IV_Annual"].values
        ret  = df["Log_Return"].values
        beta = self.models["HAR"]["beta"]
        eps  = 1e-10

        
        log_rv = np.log(rv + eps)
        d   = log_rv[-1]
        w   = np.mean(log_rv[-5:])
        m   = np.mean(log_rv[-22:])
        iv_f = np.log(iv[-1] + eps)
        lev  = log_rv[-1] if ret[-1] < 0 else 0.0

        #
        log_forecast = beta[0] + beta[1]*d + beta[2]*w + beta[3]*m + beta[4]*iv_f + beta[5]*lev
        forecast_sum_21d = max(np.exp(log_forecast), 0.0)

        # Annualize with (Sum/21) * 252
        rv_fwd_ann = forecast_sum_21d * (TRADING_DAYS_YEAR / HAR_HORIZON)

        iv_t = iv[-1]
        vrp  = iv_t - rv_fwd_ann
        
        print(f"[Ok] Forecast Complete")
        print(f"\n    Implied Variance (IV):     {iv_t:.6f}")
        print(f"    Forecast Realized (RV):    {rv_fwd_ann:.6f}")
        print(f"    VRP:                       {vrp:.6f}")
        print(f"\n    Interpretation:")
        if vrp > 0:
            print(f"      -> Options EXPENSIVE (VIX > Expected)")
        else:
            print(f"      -> Options CHEAP (VIX < Expected)")
        
        
        last_date = df.index[-1]
        future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_DAYS)
        
        
        daily_forecast = forecast_sum_21d / HAR_HORIZON
        
        self.forecast_df = pd.DataFrame({
            "Day": range(1, FORECAST_DAYS + 1),
            "Date": future_dates.strftime("%Y-%m-%d"),
            "RV_Daily_Forecast": [daily_forecast] * FORECAST_DAYS,
            "RV_Cumulative": [daily_forecast * i for i in range(1, FORECAST_DAYS + 1)],
            "RV_Annualized": [rv_fwd_ann] * FORECAST_DAYS
        })
        
        return True


    def calculate_vrp_and_ou(self):
        if not self.is_loaded or "HAR" not in self.models:
            print("[!] Error: Data or HAR model not ready.")
            return False

        print("\n" + "="*70)
        print("  PHASE 4: VRP HISTORY & OU PROCESS")
        print("="*70)
        print("[*] Computing historical VRP and fitting OU process...")
        
        df = self.data.copy()
        rv = df["RV_Daily"].values
        dates = df.index
        
        vrp_series = []
        valid_indices = []
        
        beta    = self.models["HAR"]["beta"]
        eps     = 1e-10
        log_rv  = np.log(rv + eps)
        log_iv  = np.log(df["IV_Annual"].values + eps)
        ret_arr = df["Log_Return"].values
        min_idx = 22
        max_idx = len(rv) - HAR_HORIZON

        for t in range(min_idx, max_idx):
            d    = log_rv[t]
            w    = np.mean(log_rv[t-5:t+1])
            m    = np.mean(log_rv[t-22:t+1])
            iv_f = log_iv[t]
            lev  = log_rv[t] if ret_arr[t] < 0 else 0.0


            log_pred = beta[0] + beta[1]*d + beta[2]*w + beta[3]*m + beta[4]*iv_f + beta[5]*lev
            pred_sum = max(np.exp(log_pred), 0)


            pred_ann = pred_sum * (TRADING_DAYS_YEAR / HAR_HORIZON)
            iv_val   = df["IV_Annual"].iloc[t]

            vrp = iv_val - pred_ann
            vrp_series.append(vrp)
            valid_indices.append(dates[t])

        self.vrp_df = pd.DataFrame({"VRP": vrp_series}, index=valid_indices)
        
        # Stationarity Tests (ADF and PP) on Demeaned VRP 
        vrp_vals = self.vrp_df["VRP"].values
        mean_vrp = np.mean(vrp_vals)
        demeaned_vrp = vrp_vals - mean_vrp
        
        print("\n[*] Running Stationarity Tests on Demeaned VRP...")
        
        # Augmented Dickey-Fuller (ADF)
        adf_result = adfuller(demeaned_vrp, autolag='AIC')
        adf_stat = adf_result[0]
        adf_pvalue = adf_result[1]
        
        # Phillips-Perron (PP)
        pp_test = PhillipsPerron(demeaned_vrp)
        pp_stat = pp_test.stat
        pp_pvalue = pp_test.pvalue
        
        print(f"    ADF Test: Statistic = {adf_stat:.4f}, p-value = {adf_pvalue:.4e}")
        print(f"    PP Test:  Statistic = {pp_stat:.4f}, p-value = {pp_pvalue:.4e}")
        
        if adf_pvalue < 0.05 and pp_pvalue < 0.05:
            print("    -> Conclusion: Demeaned VRP is stationary. Safe for OU/AR(1) modeling.")
        else:
            print("    -> [!] WARNING: Unit root detected. OU/AR(1) assumption violated.")

        # OU Process
        X_ou = vrp_vals[:-1]
        Y_ou = vrp_vals[1:]
        
        A_ou = np.column_stack([np.ones(len(X_ou)), X_ou])
        theta, _, _, _ = np.linalg.lstsq(A_ou, Y_ou, rcond=None)
        
        alpha_ou, beta_ou = theta
        
        if abs(beta_ou) < 1 and beta_ou > 0:
            kappa = -np.log(beta_ou)
            half_life = np.log(2) / kappa
        else:
            kappa = 0
            half_life = np.inf
            
        viscosity = kappa
        mean_vrp = np.mean(vrp_vals)
        
        self.models["OU"] = {
            "alpha": alpha_ou,
            "beta": beta_ou,
            "kappa": kappa,
            "half_life": half_life,
            "viscosity": viscosity,
            "mean_vrp": mean_vrp
        }
        
        print(f"[Ok] OU Process Fitted")
        print(f"\n    Parameters:")
        print(f"      α (Alpha):     {alpha_ou:.6f}")
        print(f"      β (Beta):      {beta_ou:.6f}")
        print(f"      κ (Kappa):     {kappa:.6f}")
        print(f"      Half-Life:     {half_life:.2f} days")
        print(f"      Viscosity:     {viscosity:.6f}")
        print(f"      Mean VRP:      {mean_vrp:.6f}")
        return True

    def run_navier_stokes_engine(self):
        """
        Discrete Navier-Stokes Volatility Engine (Intermittency Model)
        Based on the blueprint: ∂u/∂t + u ∂u/x = -(1/ρ) ∂P/∂x + ν ∂²u/∂x² + f
        """
        if 'OU' not in self.models:
            print("[!] Error: OU process not calculated.")
            return False

        print("\n" + "="*70)
        print("  PHASE 5b: NAVIER-STOKES INTERMITTENCY ENGINE")
        print("="*70)
        print("[*] Running discrete NS volatility engine...")
        print("    Physics: ∂u/∂t + u ∂u/x = -(1/ρ) ∂P/∂x + ν ∂²u/∂x²")
        
        df = self.data.copy()
        rv = df['RV_Daily'].values
        viscosity = self.models['OU']['viscosity']
        if viscosity == 0: viscosity = 1e-6
        
        # Grid parameters
        M = 50  # Grid length (recent days)
        dx = 1.0  # Spatial step (1 day)
        dt = 0.01  # Time step (must satisfy CFL condition)
        rho = 1.0  # Density (simplified)
        
        # Initialize velocity field u ≈ √RV
        u_init = np.sqrt(rv[-M:])
        
        # Pressure term from VRP shocks (if available)
        if self.vrp_df is not None:
            vrp_recent = self.vrp_df['VRP'].values[-M:].copy()
            vrp_recent = np.nan_to_num(vrp_recent, nan=0.0)
            P = vrp_recent  # Pressure from VRP
        else:
            returns = df['Log_Return'].values[-M:]
            P = returns ** 2  # Fallback: use squared returns
        
        # Create grid for NS evolution
        ns_volatility_path = []
        ns_intermittency_index = []
        
        # Run NS iteration
        u = u_init.copy()
        n_steps = 21  # Forecast 21 days
        
        for step in range(n_steps):
            u_new = u.copy()
            
            # Calculate derivatives (central difference)
            for i in range(1, len(u)-1):
                # Advection term: -u ∂u/∂x
                du_dx = (u[i+1] - u[i-1]) / (2*dx)
                advection = -u[i] * du_dx
                
                # Pressure gradient: -(1/ρ) ∂P/∂x
                if i < len(P) - 1:
                    dP_dx = (P[i+1] - P[i-1]) / (2*dx) if i > 0 else (P[1] - P[0]) / dx
                    pressure = -(1.0/rho) * dP_dx
                else:
                    pressure = 0
                
                # Viscosity term: ν ∂²u/∂x²
                d2u_dx2 = (u[i+1] - 2*u[i] + u[i-1]) / (dx**2)
                viscous = viscosity * d2u_dx2
                
                # forward Euler
                u_new[i] = u[i] + dt * (advection + pressure + viscous)
            
            # Ensure positivity
            u_new = np.maximum(u_new, 1e-8)
            
            # Calculate intermittency index (spatial variance of u)
            intermittency = np.std(u_new) / (np.mean(u_new) + 1e-8)
            
            u = u_new
            ns_volatility_path.append(np.mean(u**2))  # Mean variance
            ns_intermittency_index.append(intermittency)
        
        
        self.ns_results = {
            'volatility_path': ns_volatility_path,
            'intermittency_index': ns_intermittency_index,
            'avg_intermittency': np.mean(ns_intermittency_index),
            'final_volatility': ns_volatility_path[-1] if ns_volatility_path else 0
        }
        
        # intermittency regime
        if len(ns_intermittency_index) > 0:
            latest_intermittency = ns_intermittency_index[-1]
            threshold_high = np.percentile(ns_intermittency_index, 75)
            threshold_low = np.percentile(ns_intermittency_index, 25)
            
            if latest_intermittency > threshold_high:
                ns_regime = "High Intermittency (Turbulent)"
            elif latest_intermittency < threshold_low:
                ns_regime = "Low Intermittency (Laminar)"
            else:
                ns_regime = "Moderate Intermittency"
            
            self.ns_results['latest_intermittency'] = latest_intermittency
            self.ns_results['regime'] = ns_regime
        
        print(f"[Ok] NS Engine Complete")
        print(f"\n    NS Results:")
        print(f"      * Avg Intermittency: {self.ns_results['avg_intermittency']:.4f}")
        print(f"      * Final Vol Forecast: {self.ns_results['final_volatility']:.6f}")
        if 'latest_intermittency' in self.ns_results:
            print(f"      * Latest Intermittency: {self.ns_results['latest_intermittency']:.4f}")
            print(f"      * NS Regime: {self.ns_results['regime']}")
        
        return True


    def generate_signals(self):
        if "OU" not in self.models:
            print("[!] Error: OU process not calculated.")
            return False
            
        print("\n" + "="*70)
        print("  PHASE 5: TURBULENCE & TRADING SIGNALS")
        print("="*70)
        print("[*] Computing Reynolds number and Navier-Stokes intermittency regimes...")
        
        df = self.data.copy()
        df = df.join(self.vrp_df, how="inner")
        
        if df.empty:
            print("[!] Error: Could not align data.")
            return False

        df["Vol_Speed"] = np.sqrt(df["RV_Daily"])
        
        viscosity = self.models["OU"]["viscosity"]
        if viscosity == 0: viscosity = 1e-6 
        
        df["Reynolds"] = (df["Vol_Speed"] * HAR_HORIZON) / viscosity
        
        threshold = df["Reynolds"].quantile(0.75)
        df["Regime"] = df["Reynolds"].apply(lambda x: "Turbulent" if x > threshold else "Laminar")
        
        # rolling 21 days
        roll_std = df["Vol_Speed"].rolling(HAR_HORIZON).std()
        roll_mean = df["Vol_Speed"].rolling(HAR_HORIZON).mean()
        df["Intermittency"] = (roll_std / (roll_mean + 1e-8))
        
        
        intermittency_threshold = df["Intermittency"].quantile(0.75)
        df["NS_Regime"] = df["Intermittency"].apply(
            lambda x: "High Intermittency" if pd.notna(x) and x > intermittency_threshold else "Low Intermittency"
        )
        
        mean_vrp = self.models["OU"]["mean_vrp"]
        
        def decide_row(row):
            action = "HOLD"
            reason = []
            
            cheap = row["VRP"] < 0
            expensive = row["VRP"] > 0
            expect_rise = row["VRP"] < mean_vrp
            expect_fall = row["VRP"] > mean_vrp
            turbulent = row["Regime"] == "Turbulent"
            laminar = row["Regime"] == "Laminar"
            high_intermittency = row["NS_Regime"] == "High Intermittency"
            low_intermittency = row["NS_Regime"] == "Low Intermittency"
            
            if cheap and expect_rise and turbulent and high_intermittency:
                action = "LONG VOL"
                reason = ["VRP<0", "Expect↑", "Turbulent", "High Int."]
            elif expensive and expect_fall and laminar and low_intermittency:
                action = "SHORT VOL"
                reason = ["VRP>0", "Expect↓", "Laminar", "Low Int."]
                
            return pd.Series({"Action": action, "Reason": ", ".join(reason)})
            
        signals = df.apply(decide_row, axis=1)
        df["Action"] = signals["Action"]
        df["Reason"] = signals["Reason"]
        
        self.signals = df
        
        long_count = len(df[df["Action"] == "LONG VOL"])
        short_count = len(df[df["Action"] == "SHORT VOL"])
        hold_count = len(df[df["Action"] == "HOLD"])
        
        print(f"[Ok] Signals Generated")
        print(f"\n    Distribution:")
        print(f"      Long:  {long_count} ({long_count/len(df)*100:.1f}%)")
        print(f"      Short: {short_count} ({short_count/len(df)*100:.1f}%)")
        print(f"      Hold:  {hold_count} ({hold_count/len(df)*100:.1f}%)")
        
        last = self.signals.iloc[-1]
        print(f"\n    Latest Signal:")
        print(f"      Date:   {last.name.date()}")
        print(f"      Action: {last['Action']}")
        print(f"      Regime: {last['Regime']}")
        print(f"      VRP:    {last['VRP']:.6f}")
        return True


    def run_backtest(self):
        if self.signals is None:
            print("[!] Error: Signals not generated.")
            return False
            
        print("\n" + "="*70)
        print("  PHASE 6: BACKTEST")
        print("="*70)
        print("[*] Running 21-day hold backtest...")
        
        df = self.signals.copy()
        trades = df[df["Action"] != "HOLD"].copy()
        
        if len(trades) == 0:
            print("[!] No trades generated.")
            return False
            
        pnl_list = []
        
        for i, row in trades.iterrows():
            try:
                idx = df.index.get_loc(i)
                hold_end_idx = idx + HAR_HORIZON
                
                if hold_end_idx >= len(df):
                    continue
                
                entry_vrp = row["VRP"]
                exit_vrp = df.iloc[hold_end_idx]["VRP"]
                
                if row["Action"].startswith("LONG"):
                    pnl = exit_vrp - entry_vrp
                else:
                    pnl = entry_vrp - exit_vrp
                    
                pnl_list.append({"Date": i, "Action": row["Action"], "PnL": pnl})
            except Exception:
                continue
                
        self.backtest_results = pd.DataFrame(pnl_list)
        
        if len(self.backtest_results) > 0:
            total_pnl = self.backtest_results["PnL"].sum()
            win_count = len(self.backtest_results[self.backtest_results["PnL"] > 0])
            win_rate = win_count / len(self.backtest_results)
            avg_pnl = self.backtest_results["PnL"].mean()
            
            print(f"[Ok] Backtest Complete")
            print(f"\n    Metrics:")
            print(f"      Trades:     {len(self.backtest_results)}")
            print(f"      Win Rate:   {win_rate:.2%}")
            print(f"      Total P&L:  {total_pnl:.6f}")
            print(f"      Avg P&L:    {avg_pnl:.6f}")
        else:
            print("[!] No completed trades.")
            
        return True


    def create_all_visualizations(self):
        """Create all analysis plots including wind tunnel"""
        print("\n" + "="*70)
        print("  PHASE 7: CREATING VISUALIZATIONS")
        print("="*70)
        
        if self.signals is None:
            print("[!] No signals to visualize.")
            return False
        
        print("[*] Generating plots...")
        
        fig1 = self.plot_vrp_timeseries()
        fig2 = self.plot_har_diagnostics()
        fig3 = self.plot_ou_process()
        fig4 = self.plot_reynolds_distribution()
        fig5 = self.plot_wind_tunnel()
        fig6 = self.plot_backtest_performance()
        fig7 = self.plot_intermittency_timeline()  # NEW
        fig8 = self.plot_3d_volatility_surface()   # NEW
        
        print("[Ok] All visualizations created")
        return True

    def plot_vrp_timeseries(self):
        """Plot VRP with regime coloring"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        df = self.signals
        
        
        ax1 = axes[0]
        colors = ['red' if r == 'Turbulent' else 'blue' for r in df['Regime']]
        ax1.scatter(df.index, df['VRP'], c=colors, alpha=0.5, s=10, label='VRP')
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.7)
        ax1.axhline(y=self.models['OU']['mean_vrp'], color='green', linestyle='-', linewidth=2, label='Mean VRP')
        ax1.set_ylabel('VRP')
        ax1.set_title('Variance Risk Premium with Turbulence Regimes', fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        
        ax2 = axes[1]
        ax2.plot(df.index, df['VIX'], label='VIX', color='orange', linewidth=1.5)
        forecast_rv = np.sqrt(df['RV_Daily'].rolling(21).sum() * (252/21))
        ax2.plot(df.index, forecast_rv, label='HAR Forecast (√RV)', color='purple', linewidth=1.5, alpha=0.7)
        ax2.set_ylabel('Volatility Level')
        ax2.set_title('VIX vs HAR-RV Forecast', fontweight='bold')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        
        ax3 = axes[2]
        long_signals = df[df['Action'] == 'LONG VOL']
        short_signals = df[df['Action'] == 'SHORT VOL']
        ax3.scatter(long_signals.index, long_signals['VRP'], marker='^', color='green', s=50, label='Long Vol', zorder=5)
        ax3.scatter(short_signals.index, short_signals['VRP'], marker='v', color='red', s=50, label='Short Vol', zorder=5)
        ax3.plot(df.index, df['VRP'], alpha=0.3, color='gray')
        ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax3.set_ylabel('VRP')
        ax3.set_xlabel('Date')
        ax3.set_title('Trading Signals', fontweight='bold')
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('vrp_timeseries.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: vrp_timeseries.png")
        return fig

    def plot_har_diagnostics(self):
        """HAR-log-X model diagnostics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        df  = self.data.copy()
        rv  = df["RV_Daily"].values
        iv  = df["IV_Annual"].values
        ret = df["Log_Return"].values
        eps = 1e-10

        
        log_rv  = np.log(rv + eps)
        log_iv  = np.log(iv + eps)
        har_d   = pd.Series(log_rv)
        har_w   = pd.Series(log_rv).rolling(window=5).mean()
        har_m   = pd.Series(log_rv).rolling(window=22).mean()
        iv_feat = pd.Series(log_iv)
        lev     = pd.Series(np.where(ret < 0, log_rv, 0.0))
        raw_target  = pd.Series(rv).rolling(window=HAR_HORIZON).sum().shift(-HAR_HORIZON)
        log_target  = np.log(raw_target + eps)

        train_df = pd.DataFrame({
            "d": har_d, "w": har_w, "m": har_m,
            "iv": iv_feat, "lev": lev, "y": log_target
        }).dropna()

        X      = np.column_stack([np.ones(len(train_df)),
                                   train_df[["d", "w", "m", "iv", "lev"]].values])
        y      = train_df["y"].values          
        beta   = self.models["HAR"]["beta"]
        y_pred = X @ beta                      

        
        ax1 = axes[0, 0]
        y_exp      = np.exp(y)
        y_pred_exp = np.exp(y_pred)
        ax1.scatter(y_exp, y_pred_exp, alpha=0.25, s=5, color='steelblue')
        lims = [min(y_exp.min(), y_pred_exp.min()),
                max(y_exp.max(), y_pred_exp.max())]
        ax1.plot(lims, lims, 'r--', linewidth=2)
        ax1.set_xlabel('Actual 21-day RV Sum')
        ax1.set_ylabel('Predicted 21-day RV Sum')
        ax1.set_title(f'HAR-log-X Fit  (R² = {self.models["HAR"]["R2"]:.3f})', fontweight='bold')
        ax1.grid(True, alpha=0.3)

        
        ax2 = axes[0, 1]
        residuals = y - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.25, s=5, color='darkorange')
        ax2.axhline(y=0, color='red', linestyle='--')
        ax2.set_xlabel('Predicted log(RV sum)')
        ax2.set_ylabel('Residuals (log scale)')
        ax2.set_title('Residual Analysis (log-space)', fontweight='bold')
        ax2.grid(True, alpha=0.3)

        
        ax3 = axes[1, 0]
        feat_names = self.models["HAR"]["features"]
        colors = ['gray', 'steelblue', 'green', 'purple', 'orange', 'crimson']
        bars = ax3.barh(feat_names, beta, color=colors[:len(feat_names)])
        ax3.set_xlabel('Coefficient Value')
        ax3.set_title('HAR-log-X Coefficients', fontweight='bold')
        ax3.axvline(x=0, color='black', linewidth=0.8)
        ax3.grid(True, alpha=0.3, axis='x')

        
        ax4 = axes[1, 1]
        window = 252
        rolling_r2 = []
        for i in range(window, len(y)):
            y_win    = y[i-window:i]
            pred_win = y_pred[i-window:i]
            ss_res   = np.sum((y_win - pred_win)**2)
            ss_tot   = np.sum((y_win - np.mean(y_win))**2)
            rolling_r2.append(1 - ss_res / ss_tot if ss_tot > 0 else np.nan)

        ax4.plot(train_df.index[window:], rolling_r2, linewidth=1.5, color='steelblue')
        ax4.axhline(y=self.models["HAR"]["R2"], color='red', linestyle='--',
                    linewidth=1, label=f'Overall R² = {self.models["HAR"]["R2"]:.3f}')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Rolling R² (252 days)')
        ax4.set_title('Model Stability Over Time', fontweight='bold')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('har_diagnostics.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: har_diagnostics.png")
        return fig

    def plot_ou_process(self):
        """OU process visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        vrp_vals = self.vrp_df["VRP"].values
        dates = self.vrp_df.index
        
        
        ax1 = axes[0, 0]
        ax1.plot(dates, vrp_vals, linewidth=1, alpha=0.7)
        ax1.axhline(y=self.models['OU']['mean_vrp'], color='red', linestyle='--', label='Mean')
        ax1.set_ylabel('VRP')
        ax1.set_title('VRP Time Series', fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        
        ax2 = axes[0, 1]
        ax2.hist(vrp_vals, bins=50, alpha=0.7, density=True, edgecolor='black')
        ax2.axvline(x=self.models['OU']['mean_vrp'], color='red', linestyle='--', linewidth=2, label='Mean')
        ax2.set_xlabel('VRP')
        ax2.set_ylabel('Density')
        ax2.set_title('VRP Distribution', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        
        ax3 = axes[1, 0]
        from statsmodels.tsa.stattools import acf
        lag_max = 60
        acf_vals = acf(vrp_vals, nlags=lag_max)
        ax3.stem(range(lag_max+1), acf_vals, linefmt='b-', markerfmt='bo', basefmt='k-')
        ax3.axhline(y=0, color='black', linestyle='-')
        ax3.set_xlabel('Lag (days)')
        ax3.set_ylabel('Autocorrelation')
        ax3.set_title(f'ACF of VRP (Half-life ≈ {self.models["OU"]["half_life"]:.1f} days)', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        
        ax4 = axes[1, 1]
        X_ou = vrp_vals[:-1]
        Y_ou = vrp_vals[1:]
        alpha, beta_ou = self.models['OU']['alpha'], self.models['OU']['beta']
        Y_pred = alpha + beta_ou * X_ou
        
        ax4.scatter(X_ou, Y_ou, alpha=0.3, s=5)
        x_line = np.linspace(X_ou.min(), X_ou.max(), 100)
        y_line = alpha + beta_ou * x_line
        ax4.plot(x_line, y_line, 'r-', linewidth=2)
        ax4.plot([X_ou.min(), X_ou.max()], [X_ou.min(), X_ou.max()], 'k--', alpha=0.5)
        ax4.set_xlabel('VRP(t-1)')
        ax4.set_ylabel('VRP(t)')
        ax4.set_title(f'OU Process Fit (β = {beta_ou:.3f})', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ou_process.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: ou_process.png")
        return fig

    def plot_reynolds_distribution(self):
        """Reynolds number distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        df = self.signals
        
        
        ax1 = axes[0, 0]
        colors = ['red' if r == 'Turbulent' else 'blue' for r in df['Regime']]
        ax1.scatter(df.index, df['Reynolds'], c=colors, alpha=0.5, s=10)
        threshold = df['Reynolds'].quantile(0.75)
        ax1.axhline(y=threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold (75%): {threshold:.1f}')
        ax1.set_ylabel('Reynolds Number')
        ax1.set_title('Reynolds Number Over Time', fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        
        ax2 = axes[0, 1]
        turbulent = df[df['Regime'] == 'Turbulent']['Reynolds']
        laminar = df[df['Regime'] == 'Laminar']['Reynolds']
        ax2.hist(turbulent, bins=30, alpha=0.7, color='red', label='Turbulent', density=True)
        ax2.hist(laminar, bins=30, alpha=0.7, color='blue', label='Laminar', density=True)
        ax2.axvline(x=threshold, color='black', linestyle='--', linewidth=2)
        ax2.set_xlabel('Reynolds Number')
        ax2.set_ylabel('Density')
        ax2.set_title('Regime Distribution', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        
        ax3 = axes[1, 0]
        scatter = ax3.scatter(df['Vol_Speed'], df['Reynolds'], c=df['Reynolds'], cmap='RdYlBu_r', alpha=0.6, s=10)
        ax3.set_xlabel('Volatility Speed (√RV)')
        ax3.set_ylabel('Reynolds Number')
        ax3.set_title('Volatility Speed vs Reynolds', fontweight='bold')
        plt.colorbar(scatter, ax=ax3, label='Reynolds')
        ax3.grid(True, alpha=0.3)
        
        
        ax4 = axes[1, 1]
        counts = df['Regime'].value_counts()
        colors_pie = ['red', 'blue']
        wedges, texts, autotexts = ax4.pie(counts.values, labels=counts.index, autopct='%1.1f%%', 
                                           colors=colors_pie, startangle=90)
        ax4.set_title('Regime Proportion', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('reynolds_analysis.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: reynolds_analysis.png")
        return fig

    def plot_wind_tunnel(self):
        """
        WIND TUNNEL VISUALIZATION
        Models volatility flow around an aerofoil
        """
        print("[*] Creating wind tunnel aerofoil visualization...")
        
        fig = plt.figure(figsize=(16, 12))
        
        
        df = self.signals
        latest = df.iloc[-1]
        
        
        nx, ny = 100, 60
        x = np.linspace(-3, 3, nx)
        y = np.linspace(-2, 2, ny)
        X, Y = np.meshgrid(x, y)
        
        
        U_inf = latest['Vol_Speed'] * 10  
        
        
        Re = latest['Reynolds']
        is_turbulent = latest['Regime'] == 'Turbulent'
        
        # NACA-like
        theta = np.linspace(0, 2*np.pi, 200)
        foil_x = 0.5 * np.cos(theta)
        foil_y = 0.15 * np.sin(theta) * (1 - 0.1 * np.cos(theta))  # Cambered
        
        
        U = np.zeros_like(X)
        V = np.zeros_like(X)
        
        
        U += U_inf
        
        
        kappa = U_inf * 0.5**2  
        R2 = X**2 + Y**2
        R2[R2 < 0.01] = 0.01  
        
        U += kappa * (X**2 - Y**2) / R2**2
        V += kappa * 2 * X * Y / R2**2
        
        
        circulation = latest['VRP'] * 5
        V += -circulation * X / R2
        U += circulation * Y / R2
        
       
        if is_turbulent:
            
            noise_scale = 0.3 * (Re / df['Reynolds'].quantile(0.75))
            U += np.random.normal(0, noise_scale, U.shape)
            V += np.random.normal(0, noise_scale, V.shape)
            
            
            wake_mask = (X > 0.5) & (np.abs(Y) < 0.5)
            U[wake_mask] *= 0.5  
            V[wake_mask] += np.random.normal(0, 0.2, np.sum(wake_mask))
        
        
        speed = np.sqrt(U**2 + V**2)
        
        
        ax1 = plt.subplot2grid((3, 3), (0, 0), rowspan=2, colspan=2)
        
        
        cmap = LinearSegmentedColormap.from_list('flow', ['darkblue', 'cyan', 'yellow', 'red'])
        cf = ax1.contourf(X, Y, speed, levels=50, cmap=cmap, alpha=0.8)
        
        
        ax1.streamplot(X, Y, U, V, color='#ffffffaa', density=2, linewidth=0.5)
        
        
        ax1.fill(foil_x, foil_y, color='black', alpha=0.9, zorder=10)
        ax1.plot(foil_x, foil_y, 'w-', linewidth=2, zorder=11)
        
        
        info_text = (f"Market State: {latest.name.date()}\n"
                    f"Regime: {latest['Regime']}\n"
                    f"Reynolds: {Re:.1f}\n"
                    f"VRP: {latest['VRP']:.4f}\n"
                    f"VIX: {latest['VIX']:.2f}\n"
                    f"Action: {latest['Action']}")
        ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax1.set_xlim(-3, 3)
        ax1.set_ylim(-2, 2)
        ax1.set_aspect('equal')
        ax1.set_title(f'Volatility Wind Tunnel - {latest["Regime"]} Flow', fontweight='bold', fontsize=12)
        ax1.set_xlabel('Time ->')
        ax1.set_ylabel('Volatility Magnitude')
        plt.colorbar(cf, ax=ax1, label='Flow Speed')
        
        
        ax2 = plt.subplot2grid((3, 3), (0, 2))
        y_slice = np.abs(y - 0) < 0.1
        ax2.plot(x, np.mean(U[y_slice, :], axis=0), 'b-', linewidth=2, label='U (streamwise)')
        ax2.plot(x, np.mean(V[y_slice, :], axis=0), 'r-', linewidth=2, label='V (cross-flow)')
        ax2.axvline(x=0.5, color='black', linestyle='--', alpha=0.5, label='Aerofoil trailing edge')
        ax2.set_xlabel('X position')
        ax2.set_ylabel('Velocity')
        ax2.set_title('Velocity Profile', fontweight='bold')
        ax2.legend(fontsize=7)
        ax2.grid(True, alpha=0.3)
        
        
        ax3 = plt.subplot2grid((3, 3), (1, 2))
        foil_speed = []
        for fx, fy in zip(foil_x, foil_y):
            idx_x = np.argmin(np.abs(x - fx))
            idx_y = np.argmin(np.abs(y - fy))
            foil_speed.append(speed[idx_y, idx_x])
        ax3.plot(foil_x, foil_speed, 'g-', linewidth=2)
        ax3.set_xlabel('X position on aerofoil')
        ax3.set_ylabel('Local Speed')
        ax3.set_title('Surface Velocity', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        
        ax4 = plt.subplot2grid((3, 3), (2, 0), colspan=3)
        regime_colors = ['blue' if r == 'Laminar' else 'red' for r in df['Regime']]
        ax4.scatter(df.index, [1]*len(df), c=regime_colors, alpha=0.6, s=10)
        ax4.set_yticks([])
        ax4.set_ylabel('Regime')
        ax4.set_title('Historical Flow Regimes', fontweight='bold')
        ax4.set_ylim(0, 2)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('wind_tunnel_aerofoil.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: wind_tunnel_aerofoil.png")
        return fig
    def plot_intermittency_timeline(self):
        """
        Intermittency timeline with shaded risk regimes across the FULL trading horizon.
        Uses a vectorised rolling 21-day CoV (std/mean of sqrt(RV)) so that every
        historical period - including COVID - is visible.
        """
        print("[*] Creating intermittency timeline visualization...")

        df = self.signals if self.signals is not None else self.data
        dates = df.index

        
        window = 21
        daily_vol = np.sqrt(df['RV_Daily'])
        roll_std  = daily_vol.rolling(window).std()
        roll_mean = daily_vol.rolling(window).mean()
        intermittency_series = (roll_std / (roll_mean + 1e-8)).dropna()

        threshold         = intermittency_series.quantile(0.75)
        high_intermittency = intermittency_series > threshold

       
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                        sharex=True,
                                        gridspec_kw={'height_ratios': [3, 1]})
        fig.subplots_adjust(hspace=0.05)

        
        ax1.plot(dates, df['SP500'], color='#1a1a2e', linewidth=1.5,
                 label='S&P 500', zorder=5)

        
        in_regime = False
        start_d   = None
        all_dates  = intermittency_series.index

        for i, d in enumerate(all_dates):
            is_high = high_intermittency.loc[d]
            if is_high and not in_regime:
                start_d   = d
                in_regime = True
            elif not is_high and in_regime:
                ax1.axvspan(start_d, d, alpha=0.25, color='crimson', zorder=3)
                in_regime = False
        if in_regime:   
            ax1.axvspan(start_d, all_dates[-1], alpha=0.25, color='crimson', zorder=3)

        from matplotlib.patches import Patch
        legend_elements = [
            plt.Line2D([0], [0], color='#1a1a2e', linewidth=2, label='S&P 500'),
            Patch(facecolor='crimson', alpha=0.25,
                  label='High Intermittency - Risk Regime (top 25%)')
        ]
        ax1.legend(handles=legend_elements, loc='upper left', fontsize=9)
        ax1.set_ylabel('S&P 500 Price', fontsize=11)
        ax1.set_title(
            'S&P 500 with Rolling Volatility Intermittency Regime Overlay\n'
            f'(21-day rolling CoV of √RV  |  {len(df)} trading days)',
            fontsize=13, fontweight='bold'
        )
        ax1.grid(True, alpha=0.25)

        
        ax2.fill_between(intermittency_series.index,
                         intermittency_series.values,
                         alpha=0.6, color='steelblue', label='Intermittency (CoV)')
        ax2.axhline(y=threshold, color='crimson', linestyle='--',
                    linewidth=1.2, label=f'75th pct threshold ({threshold:.3f})')
        ax2.set_ylabel('Intermittency\n(CoV)', fontsize=10)
        ax2.set_xlabel('Date', fontsize=11)
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.25)

        plt.savefig('intermittency_timeline.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: intermittency_timeline.png")
        return fig

    def plot_3d_volatility_surface(self):
        """
        3D volatility surface showing evolution over time and maturity
        """
        print("[*] Creating 3D volatility surface visualization...")
        
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        
        df = self.data
        dates = df.index[-100:]  # Last 100 days
        maturities = np.arange(1, 22)  # 1 to 21 days
        
        
        X, Y = np.meshgrid(range(len(maturities)), range(len(dates)))
        
        
        Z = np.zeros((len(dates), len(maturities)))
        
        for i, date_idx in enumerate(range(len(df.index)-100, len(df.index))):
            rv_base = df['RV_Daily'].iloc[date_idx]
            vol_base = np.sqrt(rv_base)
            
            
            for j, mat in enumerate(maturities):
                
                Z[i, j] = vol_base * np.sqrt(mat) * (1 + 0.01 * mat)  
        
        
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, 
                              edgecolor='none', antialiased=True)
        
        ax.set_xlabel('Maturity (days)', fontsize=11)
        ax.set_ylabel('Time (days ago)', fontsize=11)
        ax.set_zlabel('Volatility (√RV)', fontsize=11)
        ax.set_title('3D Volatility Surface', fontsize=14, fontweight='bold')
        
        
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Volatility Level')
        
        
        ax.view_init(elev=30, azim=45)
        
        plt.tight_layout()
        plt.savefig('3d_volatility_surface.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: 3d_volatility_surface.png")
        
        
        try:
            import plotly.graph_objects as go
            import webbrowser
            import os
            
            x_list = maturities.tolist()
            y_list = [d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d) for d in dates]
            z_list = Z.tolist()
            
            fig_html = go.Figure(data=[go.Surface(z=z_list, x=x_list, y=y_list)])
            fig_html.update_layout(
                title='Interactive 3D Volatility Surface',
                scene=dict(
                    xaxis_title='Maturity (days)',
                    yaxis_title='Date',
                    zaxis_title='Volatility (√RV)'
                ),
                autosize=False,
                width=1000, height=800,
                margin=dict(l=65, r=50, b=65, t=90)
            )
            
            html_path = os.path.abspath('3d_volatility_surface.html')
            fig_html.write_html(html_path)
            print("    -> Saved: 3d_volatility_surface.html")
            
            
            webbrowser.open(f"file://{html_path}")
            
        except Exception as e:
            print(f"    -> Warning: Could not save .html model: {e}")
            
        return fig
    
    def plot_backtest_performance(self):
        """Backtest performance visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        if self.backtest_results is None or len(self.backtest_results) == 0:
            axes[0, 0].text(0.5, 0.5, 'No backtest data available', ha='center', va='center')
            plt.tight_layout()
            return fig
        
        df = self.backtest_results
        
        
        ax1 = axes[0, 0]
        df['CumPnL'] = df['PnL'].cumsum()
        ax1.plot(df['Date'], df['CumPnL'], linewidth=2, color='blue')
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax1.set_ylabel('Cumulative P&L')
        ax1.set_title('Strategy Performance', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        
        ax2 = axes[0, 1]
        wins = df[df['PnL'] > 0]['PnL']
        losses = df[df['PnL'] <= 0]['PnL']
        ax2.hist(wins, bins=20, alpha=0.7, edgecolor='black', color='green', label='Win')
        ax2.hist(losses, bins=20, alpha=0.7, edgecolor='black', color='red', label='Loss')
        ax2.axvline(x=0, color='black', linestyle='--', linewidth=2)
        ax2.set_xlabel('P&L (VRP units)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('P&L Distribution', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        
        ax3 = axes[1, 0]
        signals_df = self.signals.copy()
        signals_df.index.name = 'Date'
        signals_df = signals_df.reset_index()[['Date', 'Action', 'Regime']]
        merged = df.merge(signals_df, on='Date', how='left', suffixes=('', '_sig'))
        
        if 'Regime' in merged.columns:
            long_turb = len(merged[(merged['Action'].str.contains('LONG')) & (merged['Regime'] == 'Turbulent') & (merged['PnL'] > 0)])
            long_turb_total = len(merged[(merged['Action'].str.contains('LONG')) & (merged['Regime'] == 'Turbulent')])
            short_lam = len(merged[(merged['Action'].str.contains('SHORT')) & (merged['Regime'] == 'Laminar') & (merged['PnL'] > 0)])
            short_lam_total = len(merged[(merged['Action'].str.contains('SHORT')) & (merged['Regime'] == 'Laminar')])
            
            regimes = ['Long\nTurbulent', 'Short\nLaminar']
            wins_count = [long_turb, short_lam]
            totals = [long_turb_total, short_lam_total]
            win_rates = [w/t if t > 0 else 0 for w, t in zip(wins_count, totals)]
            
            bars = ax3.bar(regimes, win_rates, color=['green', 'red'], alpha=0.7)
            ax3.set_ylabel('Win Rate')
            ax3.set_title('Win Rate by Regime & Strategy', fontweight='bold')
            ax3.set_ylim(0, 1)
            ax3.grid(True, alpha=0.3, axis='y')
            
            for bar, wr in zip(bars, win_rates):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{wr:.1%}', ha='center', va='bottom', fontsize=9)
        else:
            ax3.text(0.5, 0.5, 'Regime data unavailable', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Win Rate by Regime & Strategy', fontweight='bold')
        
        
        ax4 = axes[1, 1]
        window = 20
        if len(df) > window:
            rolling_win = df['PnL'].rolling(window).apply(lambda x: (x > 0).sum() / len(x), raw=False)
            ax4.plot(df['Date'].iloc[window-1:], rolling_win.iloc[window-1:], linewidth=2)
            ax4.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
            ax4.set_ylabel('Win Rate')
            ax4.set_title(f'Rolling Win Rate ({window} trades)', fontweight='bold')
            ax4.set_ylim(0, 1)
            ax4.grid(True, alpha=0.3)
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('backtest_performance.png', dpi=300, bbox_inches='tight')
        print("    -> Saved: backtest_performance.png")
        return fig

    
    def export_to_csv(self):
        print("\n" + "="*70)
        print("  PHASE 8: EXPORT RESULTS")
        print("="*70)
        
        if self.signals is not None:
            filename = "vrp_physics_signals.csv"
            
            export_df = self.signals.copy()
            export_df.index.name = 'Date'
            export_df = export_df.reset_index()
            export_df["Date"] = export_df["Date"].astype(str)
            
            if self.forecast_df is not None:
                export_df["Forecast_RV_Ann"] = self.forecast_df["RV_Annualized"].iloc[0]
            
            export_df.to_csv(filename, index=False)
            print(f"[Ok] Exported: {filename}")
            print(f"    Rows: {len(export_df)}")
        else:
            print("[!] No signals to export.")
        
        return True

    
    def print_summary(self):
        print("\n" + "="*70)
        print("  PROJECT SUMMARY")
        print("="*70)
        
        if self.is_loaded:
            print(f"\n  Data:")
            print(f"    Period: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"    Days: {len(self.data)}")
        
        if "HAR" in self.models:
            print(f"\n  HAR-RV Model:")
            print(f"    R²: {self.models['HAR']['R2']:.4f}")
        
        if "OU" in self.models:
            print(f"\n  OU Process:")
            print(f"    Half-Life: {self.models['OU']['half_life']:.2f} days")
            print(f"    Viscosity: {self.models['OU']['viscosity']:.6f}")
        
        if hasattr(self, 'ns_results'):
            print(f"\n  Navier-Stokes Engine:")
            print(f"    Avg Intermittency: {self.ns_results['avg_intermittency']:.4f}")
            if 'regime' in self.ns_results:
                print(f"    NS Regime: {self.ns_results['regime']}")
        
        if self.forecast_df is not None:
            iv_t = self.data["IV_Annual"].iloc[-1]
            rv_fwd = self.forecast_df["RV_Annualized"].iloc[0]
            vrp = iv_t - rv_fwd
            print(f"\n  Current VRP:")
            print(f"    IV:   {iv_t:.6f}")
            print(f"    RV:   {rv_fwd:.6f}")
            print(f"    VRP:  {vrp:.6f}")
        
        if self.signals is not None:
            last = self.signals.iloc[-1]
            print(f"\n  Latest Signal:")
            print(f"    Action: {last['Action']}")
            print(f"    Regime: {last['Regime']}")
        
        print("\n" + "="*70)
        print("  VISUALIZATIONS SAVED:")
        print("="*70)
        print("    1. vrp_timeseries.png")
        print("    2. har_diagnostics.png")
        print("    3. ou_process.png")
        print("    4. reynolds_analysis.png")
        print("    5. wind_tunnel_aerofoil.png")
        print("    6. backtest_performance.png")
        print("    7. intermittency_timeline.png ← NEW!")
        print("    8. 3d_volatility_surface.png (and direct .html model) ← NEW!")
        print("="*70)




def main():
    print("\n")
    print("+" + "="*68 + "╗")
    print("|" + " "*20 + "VOLATILITY RISK PREMIUM" + " "*25 + "|")
    print("|" + " "*15 + "& NAVIER-STOKES TURBULENCE MODEL" + " "*21 + "|")
    print("+" + "="*68 + "+")
    print(f"\n  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Trading Days: {TARGET_TRADING_DAYS}")
    print(f"  Horizon: {HAR_HORIZON} days")
    
    project = VolatilityProject()
    
    if not project.fetch_data():
        sys.exit(1)
    
    if not project.fit_har_model():
        sys.exit(1)
    
    if not project.forecast_next_21_days():
        sys.exit(1)
    
    if not project.calculate_vrp_and_ou():
        sys.exit(1)
    
    
    if not project.run_navier_stokes_engine():
        print("\n[!] NS Engine warnings.")
    
    if not project.generate_signals():
        sys.exit(1)
    
    if not project.run_backtest():
        print("\n[!] Backtest warnings.")
    
    if not project.create_all_visualizations():
        print("\n[!] Visualization warnings.")
    
    if not project.export_to_csv():
        print("\n[!] Export warnings.")
    
    project.print_summary()
    
    print("\n[Ok] Complete! Check PNG files for visualizations.")
    print("\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[!] Interrupted.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[!] Error  {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)