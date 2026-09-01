import numpy as np
import pandas as pd
import pytest

from app.metrics import calcs


def make_series(values, start="2024-01-01"):
    idx = pd.bdate_range(start=start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


class TestReturns:
    def test_cumulative_return(self):
        s = make_series([100, 110, 121])
        assert calcs.cumulative_return(s) == pytest.approx(0.21)

    def test_cumulative_return_single_point(self):
        assert calcs.cumulative_return(make_series([100])) == 0.0

    def test_daily_returns(self):
        s = make_series([100, 110, 99])
        r = calcs.daily_returns(s)
        assert r.iloc[0] == pytest.approx(0.10)
        assert r.iloc[1] == pytest.approx(-0.10)

    def test_annualized_return_doubles_in_a_year(self):
        # 253 points = 252 trading-day gaps = exactly one year
        s = make_series(np.linspace(100, 200, 253))
        assert calcs.annualized_return(s) == pytest.approx(1.0, rel=1e-6)


class TestRisk:
    def test_volatility_of_constant_series_is_zero(self):
        s = make_series([100] * 50)
        assert calcs.annualized_volatility(s) == pytest.approx(0.0)

    def test_volatility_scales_with_sqrt_252(self):
        rng = np.random.default_rng(42)
        rets = rng.normal(0, 0.01, 500)
        prices = 100 * np.cumprod(1 + rets)
        s = make_series(prices)
        daily_sd = calcs.daily_returns(s).std(ddof=1)
        assert calcs.annualized_volatility(s) == pytest.approx(daily_sd * np.sqrt(252))

    def test_sharpe_zero_when_flat(self):
        assert calcs.sharpe_ratio(make_series([100] * 50)) == 0.0

    def test_sharpe_positive_for_uptrend(self):
        s = make_series(np.linspace(100, 150, 100))
        assert calcs.sharpe_ratio(s) > 0

    def test_max_drawdown_known_case(self):
        # peak 120 -> trough 90 = -25%
        s = make_series([100, 120, 90, 110, 115])
        assert calcs.max_drawdown(s) == pytest.approx(-0.25)

    def test_max_drawdown_monotonic_up_is_zero(self):
        s = make_series([100, 101, 102, 103])
        assert calcs.max_drawdown(s) == pytest.approx(0.0)

    def test_drawdown_series_matches_max(self):
        s = make_series([100, 120, 90, 110])
        dd = calcs.drawdown_series(s)
        assert dd.min() == pytest.approx(calcs.max_drawdown(s))


class TestPortfolio:
    def test_equal_weight_two_assets(self):
        df = pd.DataFrame(
            {"A": make_series([100, 110]), "B": make_series([50, 55])}
        )
        nav = calcs.portfolio_value_series(df, {"A": 0.5, "B": 0.5})
        # both assets +10% -> portfolio +10%
        assert nav.iloc[-1] == pytest.approx(110.0)

    def test_weights_are_normalized(self):
        df = pd.DataFrame({"A": make_series([100, 120]), "B": make_series([100, 100])})
        nav = calcs.portfolio_value_series(df, {"A": 3.0, "B": 1.0})  # sums to 4
        # 75% in +20% asset, 25% flat -> +15%
        assert nav.iloc[-1] == pytest.approx(115.0)

    def test_unknown_symbols_raise(self):
        df = pd.DataFrame({"A": make_series([100, 110])})
        with pytest.raises(ValueError):
            calcs.portfolio_value_series(df, {"Z": 1.0})

    def test_correlation_matrix_diagonal(self):
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "A": 100 * np.cumprod(1 + rng.normal(0, 0.01, 100)),
                "B": 100 * np.cumprod(1 + rng.normal(0, 0.01, 100)),
            },
            index=pd.bdate_range("2024-01-01", periods=100),
        )
        corr = calcs.correlation_matrix(df)
        assert corr.loc["A", "A"] == pytest.approx(1.0)
        assert corr.loc["A", "B"] == corr.loc["B", "A"]


class TestKpiSummary:
    def test_contains_all_keys(self):
        s = make_series(np.linspace(100, 130, 60))
        kpis = calcs.kpi_summary(s)
        assert set(kpis) == {
            "cumulative_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
        }
