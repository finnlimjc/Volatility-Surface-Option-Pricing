import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

class InterpolateRiskFree:
    def __init__(self, df:pd.DataFrame):
        self.df = df.copy()

    def _filter_rf_df(self, date:str, date_col:str='date', days_col:str='days', rate_col:str='rate') -> tuple[pd.Series, pd.Series]:
        target = self.df.loc[self.df[date_col] == date].copy()
        return (target[days_col], target[rate_col])
        
    def _interpolate_rf(self, days_to_maturity:np.ndarray, rf_rates:np.ndarray, max_days_to_expiry:int) -> tuple[np.ndarray, np.ndarray]:
        interpolate_days = np.arange(1, max_days_to_expiry+1)
        cs=CubicSpline(days_to_maturity, rf_rates)
        interpolate_rate = cs(interpolate_days)
        return (interpolate_days, interpolate_rate)
    
    def pipeline(self, date:str, max_days_to_expiry:int) -> tuple[np.ndarray, np.ndarray]:
        self.days_to_maturity, self.rf_rates = self._filter_rf_df(date)
        self.idays, self.irf = self._interpolate_rf(self.days_to_maturity, self.rf_rates, max_days_to_expiry)
        return (self.idays, self.irf)

class BlackScholes:
    def __init__(self, px:float, strike:float, annual_rf:float, sigma:float, years:float):
        self.px = float(px)
        self.strike = float(strike)
        self.rf = float(annual_rf)
        self.sigma = float(sigma)
        self.t = float(years)
    
    def calc_d1(self) -> float:
        var = self.sigma**2
        numerator = np.log(self.px/self.strike) + (self.rf + var/2)*self.t
        denominator = self.sigma*np.sqrt(self.t)
        return numerator/denominator
    
    def calc_d2(self, d1:float) -> float:
        return d1 - self.sigma*np.sqrt(self.t)
    
    def calc_option_px(self, d1:float=None, d2:float=None, cp_flag:str='C') -> float:
        if d1 is None:
            d1 = self.calc_d1()
        if d2 is None:
            d2 = self.calc_d2(d1)
        
        if cp_flag == 'C':
            option_px = self.px*norm.cdf(d1) - self.strike*np.exp(-self.rf*self.t)*norm.cdf(d2)
        elif cp_flag == 'P':
            option_px = self.strike*np.exp(-self.rf*self.t)*norm.cdf(-d2) - self.px*norm.cdf(-d1)
        else:
            raise ValueError('cp_flag needs to be either C or P.')
        
        return option_px

class ImpliedVolatility:
    def __init__(self, sigma_init:float=0.2, lb:float=1e-6, ub:float=2.0):
        self.DAYS_IN_YEAR = 365
        self.sigma_init = sigma_init
        self.lb = lb
        self.ub = ub
    
    def _calc_vega(self, underlying_px:float, d1:float, years:float) -> float:
        return underlying_px*norm.pdf(d1)*np.sqrt(years)
    
    def newton_implied_vol(self, market_price:float, underlying_px:float, strike:float, annual_rf:float, days:int, cp_flag:str='C', 
                           sigma_init:float=0.2, tol:float=1e-3, maxiter:int=200) -> float:
        years = days/self.DAYS_IN_YEAR
        sigma = sigma_init
        
        for _ in range(maxiter):
            model = BlackScholes(underlying_px, strike, annual_rf, sigma, years)
            d1 = model.calc_d1()
            d2 = model.calc_d2(d1)
            price = model.calc_option_px(d1, d2, cp_flag)
            
            greek_vega = self._calc_vega(underlying_px, d1, years)
            if greek_vega == 0:
                return np.nan
            
            sigma_new = sigma - (price - market_price)/greek_vega
            if abs(sigma_new - sigma) < tol:
                return sigma_new
            sigma = max(1e-6, min(sigma_new, 5.0)) #Prevent overflow
        
        return np.nan
    
    def brent_implied_vol(self, market_price:float, underlying_px:float, strike:float, annual_rf:float, days:float, cp_flag:str='C', 
                          lb:float=1e-6, ub:float=2.0, tol:float= 1e-3, maxiter:int=200) -> float:
        if market_price <= 0:
            return np.nan
        
        def objective(sigma):
            model = BlackScholes(underlying_px, strike, annual_rf, sigma, days/self.DAYS_IN_YEAR)
            return model.calc_option_px(cp_flag=cp_flag) - market_price
        
        try:
            return brentq(objective, lb, ub, xtol=tol, maxiter=maxiter)
        except ValueError:
            return np.nan
    
    def calc_implied_vol(self, market_price:float, underlying_px:float, strike:float, annual_rf:float, days:float, cp_flag:str='C', tol:float= 1e-3, maxiter:int=200) -> float:
        iv = self.newton_implied_vol(market_price, underlying_px, strike, annual_rf, days, cp_flag, self.sigma_init, tol, maxiter)
        if np.isnan(iv):
            iv = self.brent_implied_vol(market_price, underlying_px, strike, annual_rf, days, cp_flag, self.lb, self.ub, tol, maxiter)
        return iv