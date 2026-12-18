import pandas as pd
import requests


API_URLS = {
    "Madrid": "https://meteometrics.rlopez.org/clean-historical-data/MAD",
    "Londres": "https://meteometrics.rlopez.org/clean-historical-data/LON",
}


def fetch_city_data(city: str, api_url: str) -> pd.DataFrame:
    response = requests.get(api_url, timeout=30)
    response.raise_for_status()
    raw_data = response.json()

    if not isinstance(raw_data, list):
        raise ValueError(f"La API de {city} no devolvió una lista de registros.")

    city_df = pd.json_normalize(raw_data)
    city_df["city"] = city
    return city_df


def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = df.copy()
    temperature_columns = [
        "metrics.temperature.max",
        "metrics.temperature.avg",
        "metrics.temperature.min",
    ]

    # La máscara limita la conversión vectorizada a las filas expresadas en Fahrenheit.
    fahrenheit_rows = normalized_df["metrics.temperature.unit"].eq("F")
    normalized_df.loc[fahrenheit_rows, temperature_columns] = (
        normalized_df.loc[fahrenheit_rows, temperature_columns] - 32
    ) * 5 / 9
    normalized_df.loc[fahrenheit_rows, "metrics.temperature.unit"] = "C"

    # Una pulgada equivale a 25,4 mm; solo se convierten las filas marcadas como inches.
    inches_rows = normalized_df["metrics.precipitation.unit"].eq("inches")
    normalized_df.loc[inches_rows, "metrics.precipitation.avg"] = (
        normalized_df.loc[inches_rows, "metrics.precipitation.avg"] * 25.4
    )
    normalized_df.loc[inches_rows, "metrics.precipitation.unit"] = "mm"

    return normalized_df


def enrich_data(df_total: pd.DataFrame) -> pd.DataFrame:
    # Ordenar por fecha garantiza que el acumulado anual avance de enero a diciembre.
    df_total = df_total.sort_values(["city", "year", "month"]).reset_index(drop=True).copy()
    df_total["thermal_range"] = (
        df_total["metrics.temperature.max"] - df_total["metrics.temperature.min"]
    )
    df_total["cumulative_rain_year"] = df_total.groupby(
        ["city", "year"]
    )["metrics.precipitation.avg"].cumsum()

    # La división por lluvia cero no está definida; se representa como NaN.
    monthly_rain = df_total["metrics.precipitation.avg"]
    df_total["kpi.heat_stress_index"] = df_total["metrics.temperature.max"].div(
        monthly_rain.where(monthly_rain.ne(0))
    )

    # El Z-score compara cada temperatura media con el historial de su propia ciudad.
    city_temperature = df_total.groupby("city")["metrics.temperature.avg"]
    city_mean = city_temperature.transform("mean")
    city_std = city_temperature.transform("std")
    df_total["kpi.temp_zscore"] = (
        df_total["metrics.temperature.avg"] - city_mean
    ) / city_std

    return df_total


def main() -> None:
    madrid_df = fetch_city_data("Madrid", API_URLS["Madrid"])
    london_df = fetch_city_data("Londres", API_URLS["Londres"])
    df_total = pd.concat([madrid_df, london_df], ignore_index=True)
    df_total = normalize_units(df_total)
    df_total = enrich_data(df_total)

    print(df_total)
    print(f"\nDatos unificados y enriquecidos: {len(df_total)} registros de Madrid y Londres.")


if __name__ == "__main__":
    try:
        main()
    except (requests.exceptions.RequestException, ValueError, TypeError) as error:
        print(f"Error al obtener o unificar los datos: {error}")
        raise SystemExit(1) from error