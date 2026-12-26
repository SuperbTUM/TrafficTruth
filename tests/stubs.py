"""Lightweight fallback stubs for optional third-party packages missing in the local test environment."""

from datetime import datetime
import importlib.util
import sys
import types


def install_missing_stubs() -> list:
    """Install minimal module stubs only for packages absent from the Python environment."""
    installed_stubs = []

    if "dotenv" not in sys.modules and importlib.util.find_spec("dotenv") is None:
        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.load_dotenv = lambda *args, **kwargs: False
        sys.modules["dotenv"] = dotenv_mod
        installed_stubs.append("dotenv")

    if "litellm" not in sys.modules and importlib.util.find_spec("litellm") is None:
        litellm_mod = types.ModuleType("litellm")
        litellm_mod.completion = lambda *args, **kwargs: None
        sys.modules["litellm"] = litellm_mod
        installed_stubs.append("litellm")

    if "holidays" not in sys.modules and importlib.util.find_spec("holidays") is None:
        holidays_mod = types.ModuleType("holidays")

        class _FakeHolidays(set):
            def __contains__(self, item):
                if isinstance(item, datetime):
                    return (item.month, item.day) in {(1, 1), (12, 25)}
                return False

        holidays_mod.US = lambda *args, **kwargs: _FakeHolidays()
        sys.modules["holidays"] = holidays_mod
        installed_stubs.append("holidays")

    if "pandas" not in sys.modules and importlib.util.find_spec("pandas") is None:
        pandas_mod = types.ModuleType("pandas")

        class _Series(list):
            @property
            def dt(self):
                series = self

                class _DtAccessor:
                    @property
                    def hour(self):
                        return _Series([v.hour for v in series])

                    @property
                    def dayofweek(self):
                        return _Series([v.weekday() for v in series])

                return _DtAccessor()

            def astype(self, typ):
                return _Series([typ(v) for v in self])

            def fillna(self, value):
                return _Series([value if v is None else v for v in self])

            def tolist(self):
                return list(self)

        class _DataFrame:
            def __init__(self, data=None, columns=None):
                self._rows = []
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    self._rows = [dict(r) for r in data]
                elif isinstance(data, list) and columns is not None:
                    self._rows = [dict(zip(columns, row)) for row in data]
                self.columns = list(columns) if columns is not None else (
                    list(self._rows[0].keys()) if self._rows else []
                )

            def __len__(self):
                return len(self._rows)

            def iterrows(self):
                for idx, row in enumerate(self._rows):
                    yield idx, row

            def __getitem__(self, key):
                if isinstance(key, list):
                    return _DataFrame([{col: r.get(col) for col in key} for r in self._rows], columns=key)
                return _Series([r.get(key) for r in self._rows])

            def __setitem__(self, key, values):
                if key not in self.columns:
                    self.columns.append(key)
                for row, val in zip(self._rows, values):
                    row[key] = val

            def dropna(self, subset=None):
                cols = subset or self.columns
                kept = [r for r in self._rows if all(not _isna(r.get(c)) for c in cols)]
                return _DataFrame(kept, columns=self.columns)

        def _isna(val):
            return val is None or (isinstance(val, float) and val != val)

        def _to_datetime(values, errors="raise"):
            out = []
            for v in values:
                if isinstance(v, datetime):
                    out.append(v)
                    continue
                try:
                    out.append(datetime.fromisoformat(str(v)))
                except Exception:
                    if errors == "coerce":
                        out.append(None)
                    else:
                        raise
            return _Series(out)

        def _to_numeric(values, errors="raise"):
            out = []
            for v in values:
                try:
                    out.append(float(v))
                except Exception:
                    if errors == "coerce":
                        out.append(None)
                    else:
                        raise
            return _Series(out)

        def _read_sql_query(query, conn):
            cur = conn.execute(query)
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, rec)) for rec in cur.fetchall()]
            return _DataFrame(rows, columns=cols)

        pandas_mod.DataFrame = _DataFrame
        pandas_mod.isna = _isna
        pandas_mod.to_datetime = _to_datetime
        pandas_mod.to_numeric = _to_numeric
        pandas_mod.read_sql_query = _read_sql_query
        sys.modules["pandas"] = pandas_mod
        installed_stubs.append("pandas")

    if "sklearn" not in sys.modules and importlib.util.find_spec("sklearn") is None:
        sklearn_mod = types.ModuleType("sklearn")
        ensemble_mod = types.ModuleType("sklearn.ensemble")

        class _FakeRandomForestRegressor:
            def __init__(self, n_estimators=100, random_state=42):
                self.mean_y = 0.0
                self.last_X = None
                self.last_y = None

            def fit(self, X, y):
                vals = [float(v) for v in y]
                self.last_X = X
                self.last_y = vals
                self.mean_y = sum(vals) / len(vals)
                return self

            def predict(self, X):
                return [self.mean_y for _ in range(len(X))]

        ensemble_mod.RandomForestRegressor = _FakeRandomForestRegressor
        sklearn_mod.ensemble = ensemble_mod
        sys.modules["sklearn"] = sklearn_mod
        sys.modules["sklearn.ensemble"] = ensemble_mod
        installed_stubs.append("sklearn")

    return installed_stubs
