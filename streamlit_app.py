"""
AI Weather Forecast Lab - Streamlit Web Version v1.0

수업용 빠른 웹앱 버전
- 설치형 exe 대신 웹브라우저에서 실행
- Open-Meteo 과거 기상자료 사용
- 머신러닝 지도학습으로 예측 대상일의 기온·습도·강수 여부 예측
- 실제 자료, 그래프, AI 판단 근거, 탐구 단서, 일기도, 천리안위성 영상 확인

실행:
streamlit run streamlit_app.py
"""

from datetime import datetime, timedelta
from io import BytesIO

import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error


# ---------------- 기본 설정 ----------------

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

LOCATIONS = {
    "부산": (35.1796, 129.0756),
    "서울": (37.5665, 126.9780),
    "대구": (35.8714, 128.6014),
    "광주": (35.1595, 126.8526),
    "대전": (36.3504, 127.3845),
    "제주": (33.4996, 126.5312),
    "울산": (35.5384, 129.3114),
    "창원": (35.2279, 128.6811),
    "인천": (37.4563, 126.7052),
    "강릉": (37.7519, 128.8761),
    "사용자 지정": (35.1796, 129.0756),
}

TARGETS = {
    "avgTa": "평균기온(℃)",
    "minTa": "최저기온(℃)",
    "maxTa": "최고기온(℃)",
    "avgRhm": "평균습도(%)",
}

BASE_FEATURE_COLS = [
    "avgTa", "minTa", "maxTa", "avgRhm", "avgPs", "avgPa", "sumRn",
    "avgTca", "avgWs", "maxWs", "maxGust", "sumRad",
    "windDirSin", "windDirCos", "weatherCode",
]

WMO_WEATHER_CODES = {
    0: "맑음", 1: "대체로 맑음", 2: "부분적으로 흐림", 3: "흐림",
    45: "안개", 48: "착빙 안개",
    51: "약한 이슬비", 53: "보통 이슬비", 55: "강한 이슬비",
    56: "약한 어는 이슬비", 57: "강한 어는 이슬비",
    61: "약한 비", 63: "보통 비", 65: "강한 비",
    66: "약한 어는 비", 67: "강한 어는 비",
    71: "약한 눈", 73: "보통 눈", 75: "강한 눈", 77: "싸락눈",
    80: "약한 소나기", 81: "보통 소나기", 82: "강한 소나기",
    85: "약한 눈소나기", 86: "강한 눈소나기",
    95: "뇌우", 96: "우박 동반 뇌우", 99: "강한 우박 동반 뇌우",
}


def setup_korean_font():
    try:
        import matplotlib.font_manager as fm
        available = {f.name for f in fm.fontManager.ttflist}
        for font_name in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
            if font_name in available:
                plt.rcParams["font.family"] = font_name
                break
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


def default_target_date():
    target = datetime.now() - timedelta(days=7)
    return target.date()


def get_auto_dates_from_target(target_date):
    target = pd.to_datetime(target_date)
    start = target - pd.Timedelta(days=365)
    end = target
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


# ---------------- 자료 불러오기 ----------------

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_open_meteo_archive(latitude, longitude, start_date, end_date):
    hourly_vars = [
        "temperature_2m", "relative_humidity_2m", "pressure_msl",
        "surface_pressure", "precipitation", "cloud_cover",
        "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m",
        "shortwave_radiation",
    ]

    daily_vars = ["weather_code"]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_vars),
        "daily": ",".join(daily_vars),
        "timezone": "Asia/Seoul",
    }

    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    if "error" in data:
        raise RuntimeError(f"Open-Meteo 오류: {data.get('reason', '알 수 없는 오류')}")
    if "hourly" not in data or "time" not in data["hourly"]:
        raise RuntimeError("Open-Meteo 응답에 hourly 자료가 없습니다.")

    return data


def make_daily_dataframe(data):
    hourly = data["hourly"]
    hdf = pd.DataFrame({"time": hourly["time"]})

    for key, values in hourly.items():
        if key == "time":
            continue
        hdf[key] = safe_numeric(pd.Series(values))

    hdf["datetime"] = pd.to_datetime(hdf["time"])
    hdf["date"] = hdf["datetime"].dt.normalize()

    if "wind_direction_10m" in hdf.columns:
        rad = np.deg2rad(hdf["wind_direction_10m"])
        hdf["wind_sin"] = np.sin(rad)
        hdf["wind_cos"] = np.cos(rad)
    else:
        hdf["wind_sin"] = np.nan
        hdf["wind_cos"] = np.nan

    agg_dict = {}

    def add_agg(col, methods):
        if col in hdf.columns:
            agg_dict[col] = methods

    add_agg("temperature_2m", ["mean", "min", "max"])
    add_agg("relative_humidity_2m", ["mean"])
    add_agg("pressure_msl", ["mean"])
    add_agg("surface_pressure", ["mean"])
    add_agg("precipitation", ["sum"])
    add_agg("cloud_cover", ["mean"])
    add_agg("wind_speed_10m", ["mean", "max"])
    add_agg("wind_gusts_10m", ["max"])
    add_agg("shortwave_radiation", ["sum"])
    add_agg("wind_sin", ["mean"])
    add_agg("wind_cos", ["mean"])

    daily = hdf.groupby("date").agg(agg_dict)
    daily.columns = ["_".join(col).strip() for col in daily.columns.to_flat_index()]
    daily = daily.reset_index()

    rename_map = {
        "temperature_2m_mean": "avgTa",
        "temperature_2m_min": "minTa",
        "temperature_2m_max": "maxTa",
        "relative_humidity_2m_mean": "avgRhm",
        "pressure_msl_mean": "avgPs",
        "surface_pressure_mean": "avgPa",
        "precipitation_sum": "sumRn",
        "cloud_cover_mean": "avgTca",
        "wind_speed_10m_mean": "avgWs",
        "wind_speed_10m_max": "maxWs",
        "wind_gusts_10m_max": "maxGust",
        "shortwave_radiation_sum": "sumRad",
        "wind_sin_mean": "windDirSin",
        "wind_cos_mean": "windDirCos",
    }
    daily = daily.rename(columns=rename_map)

    if "daily" in data and "time" in data["daily"] and "weather_code" in data["daily"]:
        wdf = pd.DataFrame({
            "date": pd.to_datetime(data["daily"]["time"]),
            "weatherCode": safe_numeric(pd.Series(data["daily"]["weather_code"])),
        })
        daily = daily.merge(wdf, on="date", how="left")
    else:
        daily["weatherCode"] = np.nan

    for col in BASE_FEATURE_COLS:
        if col not in daily.columns:
            daily[col] = np.nan

    daily["sumRn"] = daily["sumRn"].fillna(0)
    daily["weatherCode"] = daily["weatherCode"].ffill().bfill().fillna(0)

    numeric_cols = BASE_FEATURE_COLS + list(TARGETS.keys())
    for col in numeric_cols:
        daily[col] = safe_numeric(daily[col])
        daily[col] = daily[col].interpolate(limit_direction="both")

    return daily.sort_values("date").reset_index(drop=True)


# ---------------- 머신러닝 ----------------

def prepare_model_data(df):
    df = df.copy()

    day_of_year = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    feature_cols = ["doy_sin", "doy_cos"]

    for col in BASE_FEATURE_COLS:
        lag1 = f"{col}_lag1"
        roll3 = f"{col}_roll3"
        roll7 = f"{col}_roll7"
        diff1 = f"{col}_diff1"

        df[lag1] = df[col].shift(1)
        df[roll3] = df[col].shift(1).rolling(3).mean()
        df[roll7] = df[col].shift(1).rolling(7).mean()
        df[diff1] = df[col].shift(1) - df[col].shift(2)

        feature_cols += [lag1, roll3, roll7, diff1]

    model_df = df.dropna(subset=feature_cols + list(TARGETS.keys())).copy()
    return model_df, feature_cols


def friendly_feature_name(feature_name):
    base_names = {
        "avgTa": "평균기온", "minTa": "최저기온", "maxTa": "최고기온",
        "avgRhm": "평균습도", "avgPs": "해면기압", "avgPa": "지상기압",
        "sumRn": "강수량", "avgTca": "운량", "avgWs": "평균풍속",
        "maxWs": "최대풍속", "maxGust": "최대돌풍", "sumRad": "일사량",
        "windDirSin": "풍향 성분", "windDirCos": "풍향 성분",
        "weatherCode": "날씨 상태", "doy_sin": "계절 정보", "doy_cos": "계절 정보",
    }

    suffix_names = {
        "lag1": "전날 값",
        "roll3": "최근 3일 평균",
        "roll7": "최근 7일 평균",
        "diff1": "전날 변화량",
    }

    if feature_name in ["doy_sin", "doy_cos"]:
        return base_names[feature_name]

    for suffix, suffix_label in suffix_names.items():
        token = f"_{suffix}"
        if feature_name.endswith(token):
            base = feature_name.replace(token, "")
            return f"{base_names.get(base, base)} - {suffix_label}"

    return base_names.get(feature_name, feature_name)


def make_feature_importance_df(model, feature_cols):
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "name", "importance"])

    df = pd.DataFrame({
        "feature": feature_cols,
        "name": [friendly_feature_name(col) for col in feature_cols],
        "importance": importances,
    })
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def train_model(model_df, feature_cols, target_date):
    target_date = pd.to_datetime(target_date)
    train_df = model_df[model_df["date"] < target_date].copy()

    if len(train_df) < 80:
        raise RuntimeError("학습 자료가 너무 적습니다. 예측 대상일을 더 뒤쪽 날짜로 설정하세요.")

    X = train_df[feature_cols]
    y = train_df[list(TARGETS.keys())]

    split_idx = int(len(train_df) * 0.8)
    X_train, X_valid = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_valid = y.iloc[:split_idx], y.iloc[split_idx:]
    valid_dates = train_df["date"].iloc[split_idx:]

    valid_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=1,
    )
    valid_model.fit(X_train, y_train)
    valid_pred = valid_model.predict(X_valid)

    maes = {}
    for i, target in enumerate(TARGETS.keys()):
        maes[target] = mean_absolute_error(y_valid.iloc[:, i], valid_pred[:, i])

    rain_y = (train_df["sumRn"] >= 1).astype(int)
    rain_y_train, rain_y_valid = rain_y.iloc[:split_idx], rain_y.iloc[split_idx:]

    rain_valid_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=1,
    )
    rain_valid_model.fit(X_train, rain_y_train)
    rain_valid_pred = rain_valid_model.predict(X_valid)
    rain_accuracy = float(np.mean(rain_valid_pred == rain_y_valid))

    rain_metrics = {
        "accuracy": rain_accuracy,
        "valid_count": int(len(rain_y_valid)),
        "rainy_valid_count": int(rain_y_valid.sum()),
    }

    valid_summary = pd.DataFrame({
        "date": valid_dates.values,
        "actual_avgTa": y_valid["avgTa"].values,
        "pred_avgTa": valid_pred[:, 0],
        "actual_maxTa": y_valid["maxTa"].values,
        "pred_maxTa": valid_pred[:, 2],
        "actual_avgRhm": y_valid["avgRhm"].values,
        "pred_avgRhm": valid_pred[:, 3],
        "actual_rain": rain_y_valid.values,
        "pred_rain": rain_valid_pred,
    })
    valid_summary["avgTa_abs_error"] = np.abs(valid_summary["actual_avgTa"] - valid_summary["pred_avgTa"])
    valid_summary["maxTa_abs_error"] = np.abs(valid_summary["actual_maxTa"] - valid_summary["pred_maxTa"])
    valid_summary["avgRhm_abs_error"] = np.abs(valid_summary["actual_avgRhm"] - valid_summary["pred_avgRhm"])

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=1,
    )
    model.fit(X, y)

    rain_model = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=1,
    )
    rain_model.fit(X, rain_y)

    feature_importance = make_feature_importance_df(model, feature_cols)

    return model, maes, valid_summary, rain_model, rain_metrics, feature_importance


def predict_target_day(model, model_df, feature_cols, target_date):
    target_date = pd.to_datetime(target_date)
    row = model_df[model_df["date"] == target_date]

    if row.empty:
        raise RuntimeError("예측 대상일의 자료가 없습니다. 너무 최근 날짜이거나 자료 제공 범위 밖일 수 있습니다.")

    X_target = row[feature_cols]
    prediction = model.predict(X_target)[0]

    tree_preds = np.array([tree.predict(X_target)[0] for tree in model.estimators_])
    lower = np.percentile(tree_preds, 10, axis=0)
    upper = np.percentile(tree_preds, 90, axis=0)

    actual = row[list(TARGETS.keys())].iloc[0].to_numpy(dtype=float)
    return prediction, lower, upper, actual, row.iloc[0]


def predict_precipitation(rain_model, model_df, feature_cols, target_date):
    target_date = pd.to_datetime(target_date)
    row = model_df[model_df["date"] == target_date]

    if row.empty:
        raise RuntimeError("강수 예측 대상 날짜의 자료가 없습니다.")

    X_target = row[feature_cols]
    prediction = int(rain_model.predict(X_target)[0])

    if hasattr(rain_model, "predict_proba"):
        proba = rain_model.predict_proba(X_target)[0]
        class_index = list(rain_model.classes_).index(1) if 1 in rain_model.classes_ else -1
        probability = float(proba[class_index]) if class_index >= 0 else 0.0
    else:
        probability = np.nan

    actual = int(row["sumRn"].iloc[0] >= 1)
    return prediction, probability, actual


# ---------------- 해석 ----------------

def judge_numeric_error(key, error):
    abs_error = abs(error)

    if key == "avgRhm":
        if abs_error < 5:
            return "매우 정확"
        elif abs_error < 10:
            return "비교적 정확"
        elif abs_error < 20:
            return "차이 있음"
        return "크게 빗나감"

    if abs_error < 1:
        return "매우 정확"
    elif abs_error < 2:
        return "비교적 정확"
    elif abs_error < 4:
        return "차이 있음"
    return "크게 빗나감"


def summarize_overall_judgement(prediction, actual):
    errors = actual - prediction
    avg_temp_abs = abs(errors[0])
    humidity_abs = abs(errors[3])

    if avg_temp_abs < 1 and humidity_abs < 8:
        return "AI 예측이 실제 날씨와 꽤 잘 맞았습니다."
    elif avg_temp_abs < 3 and humidity_abs < 15:
        return "AI 예측이 대체로 비슷하지만, 일부 요소에서 차이가 있습니다."
    return "AI 예측과 실제 날씨 사이에 뚜렷한 차이가 있습니다."


def make_simple_predictions(target_row):
    target_keys = list(TARGETS.keys())
    lag1_values = []
    roll3_values = []

    for key in target_keys:
        lag1_values.append(float(target_row.get(f"{key}_lag1", np.nan)))
        roll3_values.append(float(target_row.get(f"{key}_roll3", np.nan)))

    return np.array(lag1_values), np.array(roll3_values)


def compare_ai_with_simple(prediction, actual, simple_lag1, simple_roll3):
    ai_error = abs(actual[0] - prediction[0])
    lag1_error = abs(actual[0] - simple_lag1[0])
    roll3_error = abs(actual[0] - simple_roll3[0])

    scores = {
        "AI 예측": ai_error,
        "어제 날씨 그대로": lag1_error,
        "최근 3일 평균": roll3_error,
    }
    best_name = min(scores, key=scores.get)
    return scores, best_name


def rainfall_text(probability, prediction, actual):
    pred_text = "비 가능성 있음" if prediction == 1 else "비 가능성 낮음"
    actual_text = "비가 옴" if actual == 1 else "비가 오지 않음"
    result_text = "강수 여부 예측 성공" if prediction == actual else "강수 여부 예측 실패"
    return pred_text, actual_text, result_text


def recommend_dates(valid_summary):
    if valid_summary is None or len(valid_summary) == 0:
        return pd.DataFrame()

    df = valid_summary.copy()
    df["total_score"] = (
        df["avgTa_abs_error"] +
        0.7 * df["maxTa_abs_error"] +
        0.05 * df["avgRhm_abs_error"]
    )

    return df.sort_values("total_score", ascending=False).head(8).reset_index(drop=True)


def circular_wind_change(row_yesterday, row_two_days_ago):
    if "windDirSin" not in row_yesterday or "windDirCos" not in row_yesterday:
        return None

    angle1 = np.rad2deg(np.arctan2(row_yesterday["windDirSin"], row_yesterday["windDirCos"])) % 360
    angle0 = np.rad2deg(np.arctan2(row_two_days_ago["windDirSin"], row_two_days_ago["windDirCos"])) % 360

    diff = abs(angle1 - angle0)
    if diff > 180:
        diff = 360 - diff

    return diff, angle0, angle1


def make_interpretation(df, target_date, prediction, actual):
    target_date = pd.to_datetime(target_date)

    today = df[df["date"] == target_date]
    yesterday = df[df["date"] == target_date - pd.Timedelta(days=1)]
    two_days_ago = df[df["date"] == target_date - pd.Timedelta(days=2)]

    hints = []

    if today.empty:
        return ["예측 대상일의 실제 자료가 없어 해석 단서를 만들 수 없습니다."]

    t = today.iloc[0]
    y = yesterday.iloc[0] if not yesterday.empty else None
    yy = two_days_ago.iloc[0] if not two_days_ago.empty else None

    errors = {
        "avgTa": actual[0] - prediction[0],
        "minTa": actual[1] - prediction[1],
        "maxTa": actual[2] - prediction[2],
        "avgRhm": actual[3] - prediction[3],
    }

    if abs(errors["avgTa"]) >= 2:
        if errors["avgTa"] < 0:
            hints.append("실제 평균기온이 예측보다 낮았습니다.\n→ 구름이 많거나 비가 오면 낮 기온은 어떻게 달라질까요?\n→ 찬 공기 유입이나 해풍이 있었다면 어떤 변화가 나타날까요?")
        else:
            hints.append("실제 평균기온이 예측보다 높았습니다.\n→ 맑은 날씨와 강한 일사는 기온을 어떻게 바꿀까요?\n→ 따뜻한 공기가 유입되었을 가능성은 없을까요?")

    if abs(errors["maxTa"]) >= 3:
        hints.append("최고기온 오차가 큽니다.\n→ 낮 동안의 운량, 일사량, 강수 발생 여부가 최고기온에 어떤 영향을 줄까요?")

    if abs(errors["avgRhm"]) >= 10:
        hints.append("평균습도 오차가 큽니다.\n→ 비가 오거나 바다 쪽 공기가 들어오면 습도는 어떻게 변할까요?\n→ 기온이 낮아지면 상대습도는 어떻게 변할까요?")

    if not np.isnan(t.get("sumRn", np.nan)) and t["sumRn"] >= 1:
        hints.append(f"예측 대상일 강수량이 {t['sumRn']:.1f} mm입니다.\n→ 강수는 기온 상승과 습도 변화에 어떤 영향을 줄까요?")

    if not np.isnan(t.get("avgTca", np.nan)) and t["avgTca"] >= 70:
        hints.append(f"평균 운량이 {t['avgTca']:.0f}%로 높은 편입니다.\n→ 구름이 많으면 낮 최고기온은 예측보다 높아질까요, 낮아질까요?")

    if not np.isnan(t.get("sumRad", np.nan)) and t["sumRad"] <= 5000:
        hints.append("단파복사량 합이 낮은 편입니다.\n→ 지표에 도달하는 태양 복사 에너지가 적으면 기온은 어떻게 달라질까요?")

    if y is not None and yy is not None:
        if not np.isnan(y.get("avgPs", np.nan)) and not np.isnan(yy.get("avgPs", np.nan)):
            pressure_change = y["avgPs"] - yy["avgPs"]
            if pressure_change <= -4:
                hints.append(f"전날 해면기압이 전전날보다 {pressure_change:.1f} hPa 하강했습니다.\n→ 저기압이나 기압골이 접근하면 날씨는 어떻게 변할까요?")
            elif pressure_change >= 4:
                hints.append(f"전날 해면기압이 전전날보다 {pressure_change:.1f} hPa 상승했습니다.\n→ 고기압이 확장하면 구름, 습도, 바람은 어떻게 달라질까요?")

        if not np.isnan(y.get("avgRhm", np.nan)) and not np.isnan(yy.get("avgRhm", np.nan)):
            rhm_change = y["avgRhm"] - yy["avgRhm"]
            if rhm_change >= 15:
                hints.append(f"전날 평균습도가 전전날보다 {rhm_change:.1f}%p 증가했습니다.\n→ 수증기 유입이나 강수 전조로 해석할 수 있을까요?")

        wind_info = circular_wind_change(y, yy)
        if wind_info is not None:
            diff, angle0, angle1 = wind_info
            if diff >= 80:
                hints.append(f"전날 풍향이 전전날에 비해 약 {diff:.0f}° 바뀌었습니다.\n→ 풍향 변화는 다른 성질의 공기 덩어리 유입과 관련 있을까요?")

    if y is not None and not np.isnan(y.get("avgWs", np.nan)) and y["avgWs"] >= 5:
        hints.append(f"전날 평균풍속이 {y['avgWs']:.1f} m/s로 비교적 큽니다.\n→ 바람이 강하면 공기 덩어리의 이동이 활발했다는 증거일까요?")

    code = int(t.get("weatherCode", 0)) if not np.isnan(t.get("weatherCode", np.nan)) else 0
    weather_name = WMO_WEATHER_CODES.get(code, f"코드 {code}")
    if code not in [0, 1, 2, 3]:
        hints.append(f"예측 대상일 대표 날씨는 '{weather_name}'입니다.\n→ 맑거나 단순히 흐린 날보다 예측이 어려운 이유는 무엇일까요?")

    if not hints:
        hints.append("큰 특이 신호는 뚜렷하지 않습니다.\n→ 이런 날에는 과거 패턴 기반 예측이 비교적 잘 맞을 가능성이 큽니다.")

    hints.append("추가 탐구\n→ 실제 일기도에서 기압 배치와 전선을 확인하고, 천리안위성 2A호 영상에서 구름 분포를 확인해 AI 예측 오차와 연결해 봅시다.")
    return hints


# ---------------- 외부 이미지 URL ----------------

def make_gk2a_rgb_ea_url(target_date, hour_kst=15, minute_kst=20):
    kst_time = pd.to_datetime(target_date).normalize() + pd.Timedelta(hours=hour_kst, minutes=minute_kst)
    utc_time = kst_time - pd.Timedelta(hours=9)

    yyyymm = utc_time.strftime("%Y%m")
    dd = utc_time.strftime("%d")
    hh = utc_time.strftime("%H")
    yyyymmddhhmm = utc_time.strftime("%Y%m%d%H%M")

    url = (
        "https://nmsc.kma.go.kr/IMG/GK2A/AMI/PRIMARY/L1B/COMPLETE/EA/"
        f"{yyyymm}/{dd}/{hh}/"
        f"gk2a_ami_le1b_rgb-s-true_ea020lc_{yyyymmddhhmm}.srv.png"
    )
    return url, kst_time, utc_time


def make_jma_digital_typhoon_chart_url(target_date, hour_kst=12):
    kst_time = pd.to_datetime(target_date).normalize() + pd.Timedelta(hours=hour_kst)
    utc_time = kst_time - pd.Timedelta(hours=9)

    yyyymm = utc_time.strftime("%Y%m")
    yyyymmddhhmm = utc_time.strftime("%Y%m%d%H%M")

    return (
        f"https://agora.ex.nii.ac.jp/digital-typhoon/weather-chart/"
        f"wxchart/{yyyymm}/SPAS_COLOR_{yyyymmddhhmm}.png"
    ), kst_time


def fetch_weather_chart_image(target_date):
    candidate_hours_kst = [12, 9, 15, 18, 21, 6, 3, 0]

    last_error = None
    for hour_kst in candidate_hours_kst:
        url, kst_time = make_jma_digital_typhoon_chart_url(target_date, hour_kst)
        try:
            response = requests.get(url, timeout=20)
            if response.status_code == 200 and len(response.content) > 1000:
                return response.content, url, kst_time
            last_error = f"{response.status_code}: {url}"
        except Exception as e:
            last_error = str(e)

    raise RuntimeError(
        "해당 날짜의 실제 일기도 이미지를 불러오지 못했습니다. "
        "날짜가 너무 최신이거나 자료가 아직 반영되지 않았을 수 있습니다.\n"
        f"마지막 시도 결과: {last_error}"
    )


# ---------------- 그래프 ----------------

def make_result_figure(df, target_date, prediction, lower, upper, actual, valid_summary):
    target_date = pd.to_datetime(target_date)
    setup_korean_font()

    target_labels = list(TARGETS.values())
    x = np.arange(len(target_labels))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"{target_date.strftime('%Y-%m-%d')} AI 예측과 실제 날씨 비교", fontsize=14)

    ax = axes[0, 0]
    width = 0.35
    ax.bar(x - width / 2, prediction, width, label="AI 예측")
    ax.bar(x + width / 2, actual, width, label="실제")
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels, rotation=20, ha="right")
    ax.set_title("기온·습도 예측 비교")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    errors = actual - prediction
    ax.bar(x, errors)
    ax.axhline(0, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels, rotation=20, ha="right")
    ax.set_title("실제값 - AI 예측값")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    recent = df[(df["date"] >= target_date - pd.Timedelta(days=14)) & (df["date"] <= target_date)]
    ax.plot(recent["date"], recent["avgTa"], marker="o", label="평균기온")
    ax.axvline(target_date, linestyle="--", label="예측 대상일")
    ax.set_title("예측 대상일 전후 평균기온 흐름")
    ax.set_ylabel("℃")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    if valid_summary is not None and len(valid_summary) > 0:
        ax.plot(valid_summary["date"], valid_summary["actual_avgTa"], label="실제 평균기온")
        ax.plot(valid_summary["date"], valid_summary["pred_avgTa"], label="검증 예측 평균기온")
        ax.set_title("검증구간 예측 성능")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.3)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "검증 자료 없음", ha="center", va="center")
        ax.axis("off")

    plt.tight_layout()
    return fig


# ---------------- 전체 분석 ----------------

def run_full_analysis(latitude, longitude, target_date):
    start_date, end_date = get_auto_dates_from_target(target_date)
    data = fetch_open_meteo_archive(float(latitude), float(longitude), start_date, end_date)
    df = make_daily_dataframe(data)
    model_df, feature_cols = prepare_model_data(df)

    model, maes, valid_summary, rain_model, rain_metrics, feature_importance = train_model(
        model_df,
        feature_cols,
        target_date,
    )

    prediction, lower, upper, actual, target_row = predict_target_day(
        model,
        model_df,
        feature_cols,
        target_date,
    )

    rain_prediction, rain_probability, rain_actual = predict_precipitation(
        rain_model,
        model_df,
        feature_cols,
        target_date,
    )

    simple_lag1, simple_roll3 = make_simple_predictions(target_row)
    hints = make_interpretation(df, target_date, prediction, actual)

    return {
        "start_date": start_date,
        "end_date": end_date,
        "df": df,
        "model_df": model_df,
        "feature_cols": feature_cols,
        "prediction": prediction,
        "lower": lower,
        "upper": upper,
        "actual": actual,
        "target_row": target_row,
        "maes": maes,
        "valid_summary": valid_summary,
        "rain_prediction": rain_prediction,
        "rain_probability": rain_probability,
        "rain_actual": rain_actual,
        "rain_metrics": rain_metrics,
        "simple_lag1": simple_lag1,
        "simple_roll3": simple_roll3,
        "feature_importance": feature_importance,
        "hints": hints,
    }


# ---------------- Streamlit UI ----------------

st.set_page_config(
    page_title="AI Weather Forecast Lab",
    page_icon="🌦️",
    layout="wide",
)

setup_korean_font()

st.title("🌦️ AI Weather Forecast Lab")
st.caption("과거 기상자료를 이용해 머신러닝으로 날씨를 예측하고, 실제 날씨와 비교하는 수업용 웹앱입니다.")

with st.sidebar:
    st.header("입력 설정")

    location_name = st.selectbox("지역 선택", list(LOCATIONS.keys()), index=0)
    default_lat, default_lon = LOCATIONS[location_name]

    if location_name == "사용자 지정":
        latitude = st.number_input("위도", value=float(default_lat), format="%.4f")
        longitude = st.number_input("경도", value=float(default_lon), format="%.4f")
    else:
        latitude = default_lat
        longitude = default_lon
        st.write(f"위도: `{latitude}`")
        st.write(f"경도: `{longitude}`")

    target_date = st.date_input("예측 대상일", value=default_target_date())
    run_button = st.button("자료 불러오기 + 머신러닝 예측 실행", type="primary")

    st.divider()
    st.markdown(
        """
        **수업 안내**
        - 이 프로그램은 **지도학습**을 사용합니다.
        - 기온·습도 예측은 **회귀**
        - 강수 여부 예측은 **분류**
        - 예측 대상일 이전 1년 자료로 학습합니다.
        """
    )

st.info(
    "예측 대상일은 이미 지나간 날짜로 설정하세요. 최근 날짜는 자료 반영이 늦어 오류가 날 수 있어요. "
    "기본값은 7일 전입니다."
)

if run_button:
    with st.spinner("자료를 불러오고 머신러닝 모델을 학습하는 중입니다..."):
        try:
            result = run_full_analysis(latitude, longitude, str(target_date))
            st.session_state["result"] = result
            st.session_state["target_date"] = str(target_date)
            st.session_state["location_name"] = location_name
            st.session_state["latitude"] = latitude
            st.session_state["longitude"] = longitude
        except Exception as e:
            st.error(f"오류가 발생했습니다: {e}")

if "result" not in st.session_state:
    st.markdown(
        """
        ### 사용 방법
        1. 왼쪽에서 지역과 예측 대상일을 선택합니다.
        2. **자료 불러오기 + 머신러닝 예측 실행** 버튼을 누릅니다.
        3. AI 예측과 실제 날씨를 비교합니다.
        4. 일기도와 천리안위성 영상을 보며 AI가 틀린 이유를 토의합니다.
        """
    )
    st.stop()

result = st.session_state["result"]
target_date = st.session_state["target_date"]
location_name = st.session_state["location_name"]
latitude = st.session_state["latitude"]
longitude = st.session_state["longitude"]

prediction = result["prediction"]
lower = result["lower"]
upper = result["upper"]
actual = result["actual"]
maes = result["maes"]
valid_summary = result["valid_summary"]

st.success(
    f"{location_name} / 위도 {latitude}, 경도 {longitude} / "
    f"학습 기간: {result['start_date']} ~ {(pd.to_datetime(target_date) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')} / "
    f"예측 대상일: {target_date}"
)

overall = summarize_overall_judgement(prediction, actual)
st.subheader("1. 분석 결과 요약")
st.write(f"**전체 판정:** {overall}")

cols = st.columns(4)
errors = actual - prediction

for i, key in enumerate(TARGETS.keys()):
    label = TARGETS[key]
    unit = "%" if key == "avgRhm" else "℃"
    judgement = judge_numeric_error(key, errors[i])
    with cols[i]:
        st.metric(
            label=label,
            value=f"{prediction[i]:.1f}{unit}",
            delta=f"실제 {actual[i]:.1f}{unit} / 오차 {errors[i]:+.1f}{unit}",
        )
        st.caption(f"판정: {judgement}")

comparison_df = pd.DataFrame({
    "요소": list(TARGETS.values()),
    "AI 예측": [f"{v:.1f}" for v in prediction],
    "실제": [f"{v:.1f}" for v in actual],
    "실제-예측": [f"{v:+.1f}" for v in errors],
    "검증 MAE": [f"{maes[k]:.2f}" for k in TARGETS.keys()],
    "판정": [judge_numeric_error(k, errors[i]) for i, k in enumerate(TARGETS.keys())],
})
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.subheader("2. 강수 여부 예측")
rain_pred_text, rain_actual_text, rain_result_text = rainfall_text(
    result["rain_probability"],
    result["rain_prediction"],
    result["rain_actual"],
)

rain_cols = st.columns(3)
with rain_cols[0]:
    st.metric("AI 강수 판단", rain_pred_text)
with rain_cols[1]:
    st.metric("비가 올 확률", f"{result['rain_probability'] * 100:.1f}%")
with rain_cols[2]:
    st.metric("실제 강수 여부", rain_actual_text)
st.write(f"**결과:** {rain_result_text}")
st.caption(
    f"검증구간 강수 여부 정확도: {result['rain_metrics']['accuracy'] * 100:.1f}% "
    f"({result['rain_metrics']['valid_count']}일 중 평가)"
)

st.subheader("3. AI 예측과 단순 예측 비교")
simple_scores, best_name = compare_ai_with_simple(
    prediction,
    actual,
    result["simple_lag1"],
    result["simple_roll3"],
)
simple_df = pd.DataFrame({
    "방법": list(simple_scores.keys()),
    "평균기온 절대오차(℃)": [round(v, 2) for v in simple_scores.values()],
})
st.dataframe(simple_df, use_container_width=True, hide_index=True)
st.write(f"이번 날짜의 평균기온 예측에서는 **{best_name}**의 오차가 가장 작았습니다.")

st.subheader("4. 그래프")
fig = make_result_figure(
    result["df"],
    target_date,
    prediction,
    result["lower"],
    result["upper"],
    actual,
    valid_summary,
)
st.pyplot(fig)

tab1, tab2, tab3, tab4 = st.tabs(["탐구 단서", "AI 판단 근거", "탐구 날짜 추천", "일기도·위성영상"])

with tab1:
    st.markdown("아래 내용은 정답이 아니라, 예측이 빗나간 이유를 생각해 보기 위한 단서입니다.")
    for i, hint in enumerate(result["hints"], start=1):
        st.markdown(f"**단서 {i}**")
        st.write(hint)

with tab2:
    st.markdown("랜덤포레스트 모델이 예측할 때 상대적으로 많이 참고한 입력 특성입니다.")
    importance = result["feature_importance"].head(10).copy()
    importance["중요도"] = importance["importance"].round(4)
    st.dataframe(
        importance[["name", "중요도"]].rename(columns={"name": "입력 특성"}),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(importance.set_index("name")["importance"])

with tab3:
    rec = recommend_dates(valid_summary).copy()
    if len(rec) == 0:
        st.write("추천할 날짜가 없습니다.")
    else:
        rec_show = pd.DataFrame({
            "추천 날짜": pd.to_datetime(rec["date"]).dt.strftime("%Y-%m-%d"),
            "평균기온 오차(℃)": rec["avgTa_abs_error"].round(2),
            "최고기온 오차(℃)": rec["maxTa_abs_error"].round(2),
            "습도 오차(%p)": rec["avgRhm_abs_error"].round(2),
            "실제 비": rec["actual_rain"].map({1: "비 옴", 0: "비 안 옴"}),
            "AI 비 예측": rec["pred_rain"].map({1: "비 예측", 0: "비 없음 예측"}),
        })
        st.dataframe(rec_show, use_container_width=True, hide_index=True)
        st.caption("이 날짜들을 예측 대상일로 다시 입력하면 AI가 크게 틀린 사례를 탐구할 수 있습니다.")

with tab4:
    st.markdown("실제 기압 배치, 전선, 구름 분포를 보며 AI 예측과 실제 날씨가 달라진 이유를 해석해 봅시다.")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 실제 일기도")
        if st.button("실제 일기도 불러오기"):
            try:
                chart_bytes, chart_url, chart_kst = fetch_weather_chart_image(target_date)
                st.image(chart_bytes, caption=f"{chart_kst.strftime('%Y-%m-%d %H:%M')} KST 부근 실제 일기도")
                st.caption(f"이미지 출처 URL: {chart_url}")
            except Exception as e:
                st.error(f"일기도를 불러오지 못했습니다: {e}")

    with c2:
        st.markdown("#### 천리안위성 2A호 기본 RGB 동아시아 영상")
        sat_url, sat_kst, sat_utc = make_gk2a_rgb_ea_url(target_date, hour_kst=15, minute_kst=20)
        if st.button("천리안위성 영상 불러오기"):
            try:
                response = requests.get(sat_url, timeout=30)
                response.raise_for_status()
                if len(response.content) < 1000:
                    raise RuntimeError("이미지 파일로 보이지 않는 응답입니다.")
                st.image(
                    response.content,
                    caption=f"{sat_kst.strftime('%Y-%m-%d %H:%M')} KST / UTC {sat_utc.strftime('%Y-%m-%d %H:%M')}",
                )
                st.caption(f"이미지 출처 URL: {sat_url}")
            except Exception as e:
                st.error(f"천리안위성 영상을 불러오지 못했습니다: {e}")

st.divider()
st.caption(
    "Data: Open-Meteo Historical Weather API. "
    "Open-Meteo 자료는 특정 관측소 실측값이 아니라 좌표 기반 과거 기상자료로 설명하는 것이 적절합니다."
)
