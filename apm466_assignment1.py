"""
APM466 Assignment 1: The Value of Time
Winter 2026 - Yield Curve Construction and PCA Analysis

Uses dirty price calculation (clean price + accrued interest).
Continuous (instantaneous) compounding: P = sum N_i * exp(-r * T_i).
"""

import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
from datetime import date
from scipy.optimize import brentq
from numpy.linalg import eig

# =============================================================================
# 1. Load Data
# =============================================================================
df_all = pd.read_csv('bonds_master_all.csv')
df_selected = pd.read_csv('final_10_bonds.csv')

print("=" * 60)
print("Selected 10 bonds:")
print(df_selected[['Bond Name', 'ISIN', 'Coupon', 'Maturity Date', 'Years to Maturity']].to_string(index=False))
print()

# =============================================================================
# 2. Bond Information and Trading Dates
# =============================================================================
bonds_info = [
    {'name': 'CAN 4.00 May 26', 'isin': 'CA135087R556', 'coupon': 4.0,
     'maturity': date(2026, 5, 1), 'coupon_months': [5, 11]},
    {'name': 'CAN 2.75 May 27', 'isin': 'CA135087S885', 'coupon': 2.75,
     'maturity': date(2027, 5, 1), 'coupon_months': [5, 11]},
    {'name': 'CAN 2.50 Aug 27', 'isin': 'CA135087T461', 'coupon': 2.5,
     'maturity': date(2027, 8, 1), 'coupon_months': [2, 8]},
    {'name': 'CAN 2.50 Nov 27', 'isin': 'CA135087T610', 'coupon': 2.5,
     'maturity': date(2027, 11, 1), 'coupon_months': [5, 11]},
    {'name': 'CAN 3.25 Sep 28', 'isin': 'CA135087Q491', 'coupon': 3.25,
     'maturity': date(2028, 9, 1), 'coupon_months': [3, 9]},
    {'name': 'CAN 4.00 Mar 29', 'isin': 'CA135087Q988', 'coupon': 4.0,
     'maturity': date(2029, 3, 1), 'coupon_months': [3, 9]},
    {'name': 'CAN 3.50 Sep 29', 'isin': 'CA135087R895', 'coupon': 3.5,
     'maturity': date(2029, 9, 1), 'coupon_months': [3, 9]},
    {'name': 'CAN 2.75 Mar 30', 'isin': 'CA135087S471', 'coupon': 2.75,
     'maturity': date(2030, 3, 1), 'coupon_months': [3, 9]},
    {'name': 'CAN 2.75 Sep 30', 'isin': 'CA135087T388', 'coupon': 2.75,
     'maturity': date(2030, 9, 1), 'coupon_months': [3, 9]},
    {'name': 'CAN 0.50 Dec 30', 'isin': 'CA135087L443', 'coupon': 0.5,
     'maturity': date(2030, 12, 1), 'coupon_months': [6, 12]},
]

trading_dates = [
    date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8),
    date(2026, 1, 9), date(2026, 1, 12), date(2026, 1, 13), date(2026, 1, 14),
    date(2026, 1, 15), date(2026, 1, 16), date(2026, 1, 19),
]
n_days = len(trading_dates)
date_labels = [d.strftime('%b %d') for d in trading_dates]

# =============================================================================
# 3. Extract Close Prices
# =============================================================================
close_prices = np.zeros((10, n_days))
for i, bond in enumerate(bonds_info):
    bond_data = df_all[df_all['ISIN'] == bond['isin']].sort_values('date')
    close_prices[i, :] = bond_data['Close Price (% of par)'].values

print("Close prices loaded for all 10 bonds across", n_days, "trading days.")

# =============================================================================
# 4. Dirty Price Calculation (Clean Price + Accrued Interest)
#
#    Following the approach: P = listed_price + C1 * (182.5 - T1) / 182.5
#    where C1 = semi-annual coupon (coupon/2), T1 = days to next coupon,
#    and 182.5 = 365/2 (standard half-year in days).
# =============================================================================

def get_next_coupon_date(bond_info, settle_date):
    """Find the next coupon date strictly after settle_date."""
    months = bond_info['coupon_months']
    candidates = []
    for year in range(settle_date.year, settle_date.year + 2):
        for m in months:
            candidates.append(date(year, m, 1))
    candidates.sort()
    for d in candidates:
        if d > settle_date:
            return d
    return None


def calc_accrued_interest(bond_info, settle_date):
    """AI = C1 * (182.5 - T1) / 182.5, where T1 = days to next coupon."""
    next_coupon = get_next_coupon_date(bond_info, settle_date)
    T1 = (next_coupon - settle_date).days   # days until next coupon
    C1 = bond_info['coupon'] / 2            # semi-annual coupon
    return C1 * (182.5 - T1) / 182.5


dirty_prices = np.zeros((10, n_days))
accrued = np.zeros((10, n_days))

for i, bond in enumerate(bonds_info):
    for j, td in enumerate(trading_dates):
        ai = calc_accrued_interest(bond, td)
        accrued[i, j] = ai
        dirty_prices[i, j] = close_prices[i, j] + ai

print("\n" + "=" * 60)
print("Dirty prices on Jan 5, 2026:")
for i, bond in enumerate(bonds_info):
    print(f"  {bond['name']:20s}  Clean={close_prices[i,0]:.3f}  "
          f"AI={accrued[i,0]:.4f}  Dirty={dirty_prices[i,0]:.4f}")

# =============================================================================
# 5. YTM Calculation  (Continuous Compounding)
#
#    P = sum_i  N_i * exp(-r * T_i)
#
#    where r is the yield, T_i = days to i-th cash flow / 365 (in years),
#    N_i = coupon/2 for intermediate coupons, and for the final payment
#    we combine the last coupon + face value into one cash flow since
#    their payment dates are < 10 days apart.
# =============================================================================

def get_future_cf_dates(bond_info, settle_date):
    """All future coupon dates strictly after settle_date up to maturity."""
    maturity = bond_info['maturity']
    months = bond_info['coupon_months']
    cf_dates = []
    for year in range(settle_date.year, maturity.year + 1):
        for m in months:
            d = date(year, m, 1)
            if settle_date < d <= maturity:
                cf_dates.append(d)
    if maturity not in cf_dates:
        cf_dates.append(maturity)
    return sorted(cf_dates)


def bond_pv_continuous(r, bond_info, settle_date, face=100):
    """PV using continuous compounding: P = sum N_i * exp(-r * T_i).
    Last coupon and principal are combined into one cash flow."""
    c = bond_info['coupon'] / 2
    maturity = bond_info['maturity']
    cf_dates = get_future_cf_dates(bond_info, settle_date)
    pv = 0.0
    for cf_date in cf_dates:
        T_i = (cf_date - settle_date).days / 365.0  # time in years
        if cf_date == cf_dates[-1]:
            # Combine last coupon + principal
            pv += (c + face) * math.exp(-r * T_i)
        else:
            pv += c * math.exp(-r * T_i)
    return pv


def solve_ytm(dirty_price, bond_info, settle_date):
    f = lambda r: bond_pv_continuous(r, bond_info, settle_date) - dirty_price
    return brentq(f, -0.1, 0.5, xtol=1e-12)


ytm_matrix = np.zeros((10, n_days))
for i, bond in enumerate(bonds_info):
    for j, td in enumerate(trading_dates):
        ytm_matrix[i, j] = solve_ytm(dirty_prices[i, j], bond, td)

print("\n" + "=" * 60)
print("YTM (%) on Jan 5, 2026:")
for i, bond in enumerate(bonds_info):
    print(f"  {bond['name']:20s}: {ytm_matrix[i,0]*100:.4f}%")

# =============================================================================
# 6. Plot YTM Curve
# =============================================================================
# Time to maturity in days (for plotting) and years (for calculations)
ttm_days_matrix = np.zeros((10, n_days))
ttm_years_matrix = np.zeros((10, n_days))
for i, bond in enumerate(bonds_info):
    for j, td in enumerate(trading_dates):
        ttm_days_matrix[i, j] = (bond['maturity'] - td).days
        ttm_years_matrix[i, j] = (bond['maturity'] - td).days / 365.0

colors = plt.cm.tab10(np.linspace(0, 1, n_days))

plt.figure(figsize=(12, 6))
for j in range(n_days):
    plt.plot(ttm_days_matrix[:, j], ytm_matrix[:, j] * 100, 'o-',
             color=colors[j], label=date_labels[j], markersize=4)
plt.xlabel('Days to Maturity')
plt.ylabel('Yield to Maturity (%)')
plt.title('5-Year Yield Curve (YTM) - Canadian Government Bonds')
plt.legend(loc='best', fontsize=7)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ytm_curve.png', dpi=150)
plt.show()

# =============================================================================
# 7. Bootstrap Spot Rates  (Continuous Compounding)
#
#    P = sum C_i * exp(-r_i * T_i) + (C_n + F) * exp(-r_n * T_n)
#
#    Iteratively solve for r_n at each maturity, using known spot rates
#    (linearly interpolated) for intermediate coupon cash flows.
# =============================================================================

def interpolate_rate(t, maturities, rates):
    """Linear interpolation of rate at time t from known maturities/rates."""
    if len(maturities) == 0:
        return 0.0
    if t <= maturities[0]:
        return rates[0]
    if t >= maturities[-1]:
        return rates[-1]
    for k in range(len(maturities) - 1):
        if maturities[k] <= t <= maturities[k + 1]:
            w = (t - maturities[k]) / (maturities[k + 1] - maturities[k])
            return rates[k] * (1 - w) + rates[k + 1] * w
    return rates[-1]


def bootstrap_spots(bonds_info, dirty_prices_day, settle_date, face=100):
    """Bootstrap spot rates using continuous compounding: exp(-r * T)."""
    spot_mat = []   # maturities in years
    spot_r = []     # spot rates

    for i, bond in enumerate(bonds_info):
        dp = dirty_prices_day[i]
        c = bond['coupon'] / 2
        cf_dates = get_future_cf_dates(bond, settle_date)
        t_mat = (cf_dates[-1] - settle_date).days / 365.0

        def price_error(r_new):
            pv = 0.0
            for cf_date in cf_dates:
                t = (cf_date - settle_date).days / 365.0
                if cf_date == cf_dates[-1]:
                    # Last cash flow: combine coupon + principal
                    pv += (c + face) * math.exp(-r_new * t)
                else:
                    r_t = interpolate_rate(t, spot_mat, spot_r) if t < t_mat - 1e-6 else r_new
                    pv += c * math.exp(-r_t * t)
            return pv - dp

        r = brentq(price_error, -0.1, 0.5, xtol=1e-12)
        spot_mat.append(t_mat)
        spot_r.append(r)

    return np.array(spot_mat), np.array(spot_r)


all_spot_mat = []
all_spot_r = []
for j, td in enumerate(trading_dates):
    sm, sr = bootstrap_spots(bonds_info, dirty_prices[:, j], td)
    all_spot_mat.append(sm)
    all_spot_r.append(sr)

print("\n" + "=" * 60)
print("Bootstrapped spot rates (%) on Jan 5, 2026:")
for i, bond in enumerate(bonds_info):
    print(f"  {bond['name']:20s} (t={all_spot_mat[0][i]:.3f}y): {all_spot_r[0][i]*100:.4f}%")

# =============================================================================
# 8. Plot Spot Curve
# =============================================================================
plt.figure(figsize=(12, 6))
for j in range(n_days):
    plt.plot(all_spot_mat[j], all_spot_r[j] * 100, 'o-',
             color=colors[j], label=date_labels[j], markersize=4)
plt.xlabel('Time to Maturity (years)')
plt.ylabel('Spot Rate (%)')
plt.title('5-Year Spot Rate Curve - Canadian Government Bonds')
plt.legend(loc='best', fontsize=7)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('spot_curve.png', dpi=150)
plt.show()

# =============================================================================
# 9. Forward Rates  (Continuous Compounding)
#
#    F_{t, t+n} = (S_{t+n} * (t+n) - S_t * t) / n
#
#    where S_t is the continuously compounded spot rate for maturity t.
# =============================================================================
target_years = [1, 2, 3, 4, 5]

# Interpolate spot rates at 1,2,3,4,5 year points
spot_at_targets = np.zeros((5, n_days))
for j in range(n_days):
    for k, t in enumerate(target_years):
        spot_at_targets[k, j] = interpolate_rate(
            t, all_spot_mat[j].tolist(), all_spot_r[j].tolist())

print("\n" + "=" * 60)
print("Spot rates at integer years (%) on Jan 5:")
for k, t in enumerate(target_years):
    print(f"  {t}-year: {spot_at_targets[k, 0]*100:.4f}%")

# 1-year forward rates: f(1, 1+n) for n = 1,2,3,4
# Continuous compounding: F_{1, 1+n} = (S_{1+n}*(1+n) - S_1*1) / n
forward_rates = np.zeros((4, n_days))
forward_labels = ['1yr-1yr', '1yr-2yr', '1yr-3yr', '1yr-4yr']

for j in range(n_days):
    s1 = spot_at_targets[0, j]   # 1-year spot rate
    for k in range(4):
        n = k + 1                             # forward period length
        s_end = spot_at_targets[k + 1, j]     # spot rate at year (1+n)
        forward_rates[k, j] = (s_end * (1 + n) - s1 * 1) / n

print("\nForward rates (%) on Jan 5:")
for k in range(4):
    print(f"  {forward_labels[k]}: {forward_rates[k, 0]*100:.4f}%")

# =============================================================================
# 10. Plot Forward Curve
# =============================================================================
plt.figure(figsize=(12, 6))
x_fwd = [2, 3, 4, 5]
for j in range(n_days):
    plt.plot(x_fwd, forward_rates[:, j] * 100, 'o-',
             color=colors[j], label=date_labels[j], markersize=4)
plt.xlabel('Forward Rate Term (years from now)')
plt.ylabel('Forward Rate (%)')
plt.title('1-Year Forward Rate Curve - Canadian Government Bonds')
plt.xticks(x_fwd, forward_labels)
plt.legend(loc='best', fontsize=7)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('forward_curve.png', dpi=150)
plt.show()

# =============================================================================
# 11. Covariance Matrices of Daily Log-Returns
#     X_{i,j} = log(r_{i,j+1} / r_{i,j})
# =============================================================================

# (a) YTM at 1,2,3,4,5 year points (interpolated)
ytm_at_targets = np.zeros((5, n_days))
for j in range(n_days):
    for k, t in enumerate(target_years):
        ytm_at_targets[k, j] = interpolate_rate(
            t, ttm_years_matrix[:, j].tolist(), ytm_matrix[:, j].tolist())

ytm_log_returns = np.log(ytm_at_targets[:, 1:] / ytm_at_targets[:, :-1])
ytm_cov = np.cov(ytm_log_returns)

print("\n" + "=" * 60)
print("Covariance matrix of YTM log-returns (5x5):")
print(np.array2string(ytm_cov, precision=8, suppress_small=True))

# (b) Forward rates log-returns
fwd_log_returns = np.log(forward_rates[:, 1:] / forward_rates[:, :-1])
fwd_cov = np.cov(fwd_log_returns)

print("\nCovariance matrix of forward rate log-returns (4x4):")
print(np.array2string(fwd_cov, precision=8, suppress_small=True))

# =============================================================================
# 12. PCA - Eigenvalues and Eigenvectors
# =============================================================================

# YTM covariance PCA
ytm_evals, ytm_evecs = eig(ytm_cov)
idx = np.argsort(ytm_evals)[::-1]
ytm_evals = ytm_evals[idx].real
ytm_evecs = ytm_evecs[:, idx].real

print("\n" + "=" * 60)
print("=== YTM Covariance Matrix PCA ===")
print("\nEigenvalues (descending):")
for k, ev in enumerate(ytm_evals):
    pct = ev / np.sum(ytm_evals) * 100
    print(f"  lambda_{k+1} = {ev:.10f}  ({pct:.2f}% of variance)")
print("\nEigenvectors (columns):")
print(np.array2string(ytm_evecs, precision=6, suppress_small=True))

# Forward rate covariance PCA
fwd_evals, fwd_evecs = eig(fwd_cov)
idx = np.argsort(fwd_evals)[::-1]
fwd_evals = fwd_evals[idx].real
fwd_evecs = fwd_evecs[:, idx].real

print("\n=== Forward Rate Covariance Matrix PCA ===")
print("\nEigenvalues (descending):")
for k, ev in enumerate(fwd_evals):
    pct = ev / np.sum(fwd_evals) * 100
    print(f"  lambda_{k+1} = {ev:.10f}  ({pct:.2f}% of variance)")
print("\nEigenvectors (columns):")
print(np.array2string(fwd_evecs, precision=6, suppress_small=True))

print("\n" + "=" * 60)
print("All plots saved: ytm_curve.png, spot_curve.png, forward_curve.png")
print("Done.")
