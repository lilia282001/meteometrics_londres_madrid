import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from app import API_URLS, fetch_city_data, normalize_units


CITY_COLORS = {"Madrid": "#d62728", "Londres": "#1f77b4"}
MONTH_NAMES = [
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
]


@st.cache_data(ttl=3600)
def load_city_data() -> pd.DataFrame:
    city_frames = [
        fetch_city_data(city, api_url)
        for city, api_url in API_URLS.items()
    ]
    df_total = normalize_units(pd.concat(city_frames, ignore_index=True))
    if df_total.empty:
        raise ValueError("La API no devolvió datos meteorológicos.")

    df_total["date"] = pd.to_datetime(
        {"year": df_total["year"], "month": df_total["month"], "day": 1}
    )
    return df_total.sort_values(["date", "city"]).reset_index(drop=True)


def build_evolution_figure(df_total: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for city, color, fill_color in (
        ("Madrid", CITY_COLORS["Madrid"], "rgba(214, 39, 40, 0.16)"),
        ("Londres", CITY_COLORS["Londres"], "rgba(31, 119, 180, 0.16)"),
    ):
        city_data = df_total[df_total["city"] == city].sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.min"],
                mode="lines",
                line={"color": color, "width": 1, "dash": "dot"},
                name=f"{city}: mínima",
                legendgroup=city,
                showlegend=False,
                hovertemplate="%{x|%b %Y}<br>Mínima: %{y:.1f} °C<extra>" + city + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.max"],
                mode="lines",
                line={"color": color, "width": 1, "dash": "dot"},
                fill="tonexty",
                fillcolor=fill_color,
                name=f"{city}: rango mínima–máxima",
                legendgroup=city,
                hovertemplate="%{x|%b %Y}<br>Máxima: %{y:.1f} °C<extra>" + city + "</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_data["date"],
                y=city_data["metrics.temperature.avg"],
                mode="lines",
                line={"color": color, "width": 2.5},
                name=f"{city}: media",
                legendgroup=city,
                hovertemplate="%{x|%b %Y}<br>Media: %{y:.1f} °C<extra>" + city + "</extra>",
            )
        )

    fig.update_layout(
        title="Evolución mensual de la temperatura: máximas, mínimas y medias",
        xaxis_title="Fecha",
        yaxis_title="Temperatura (°C)",
        hovermode="x unified",
        legend_title="Ciudad y medida",
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
    )
    return fig


def build_climate_radar(df_total: pd.DataFrame) -> go.Figure:
    monthly_climate = (
        df_total.groupby(["city", "month"], as_index=False)
        .agg(
            mean_temperature=("metrics.temperature.avg", "mean"),
            mean_precipitation=("metrics.precipitation.avg", "mean"),
        )
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "polar"}, {"type": "polar"}]],
        subplot_titles=("Temperatura media (°C)", "Precipitación media (mm)"),
        horizontal_spacing=0.15,
    )
    closed_month_names = MONTH_NAMES + [MONTH_NAMES[0]]

    for city, color, fill_color in (
        ("Madrid", CITY_COLORS["Madrid"], "rgba(214, 39, 40, 0.12)"),
        ("Londres", CITY_COLORS["Londres"], "rgba(31, 119, 180, 0.12)"),
    ):
        city_months = (
            monthly_climate[monthly_climate["city"] == city]
            .set_index("month")
            .reindex(range(1, 13))
        )
        temperature_values = city_months["mean_temperature"].tolist()
        precipitation_values = city_months["mean_precipitation"].tolist()

        fig.add_trace(
            go.Scatterpolar(
                r=temperature_values + [temperature_values[0]],
                theta=closed_month_names,
                name=city,
                legendgroup=city,
                line={"color": color, "width": 2},
                fill="toself",
                fillcolor=fill_color,
                hovertemplate="%{theta}<br>%{r:.1f} °C<extra>" + city + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatterpolar(
                r=precipitation_values + [precipitation_values[0]],
                theta=closed_month_names,
                name=city,
                legendgroup=city,
                showlegend=False,
                line={"color": color, "width": 2},
                fill="toself",
                fillcolor=fill_color,
                hovertemplate="%{theta}<br>%{r:.1f} mm<extra>" + city + "</extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Perfil climático mensual medio por ciudad",
        polar={
            "radialaxis": {"visible": True, "title": {"text": "°C"}},
            "angularaxis": {"direction": "clockwise", "rotation": 90},
        },
        polar2={
            "radialaxis": {"visible": True, "title": {"text": "mm"}},
            "angularaxis": {"direction": "clockwise", "rotation": 90},
        },
        legend={"title": "Ciudad", "orientation": "h", "x": 0.5, "xanchor": "center"},
        margin={"l": 30, "r": 30, "t": 90, "b": 30},
    )
    return fig


def render_summary(df_total: pd.DataFrame) -> None:
    st.subheader("Resumen instantáneo")
    city_columns = st.columns(2)
    for city, column in zip(CITY_COLORS, city_columns):
        latest = (
            df_total[df_total["city"] == city]
            .sort_values("date")
            .iloc[-1]
        )
        month_name = MONTH_NAMES[int(latest["month"]) - 1]
        with column:
            st.markdown(f"### {city}")
            st.caption(f"Último dato disponible: {month_name} de {int(latest['year'])}")
            metric_columns = st.columns(2)
            metric_columns[0].metric(
                "Temperatura media",
                f"{latest['metrics.temperature.avg']:.1f} °C",
            )
            metric_columns[1].metric(
                "Precipitación media",
                f"{latest['metrics.precipitation.avg']:.1f} mm",
            )


def render_evolution_interpretation(df_total: pd.DataFrame) -> None:
    ranges = (
        df_total.assign(
            thermal_range=df_total["metrics.temperature.max"]
            - df_total["metrics.temperature.min"]
        )
        .groupby("city")["thermal_range"]
        .mean()
    )
    warmest_records = df_total.loc[
        df_total.groupby("city")["metrics.temperature.avg"].idxmax()
    ]
    interpretations = []
    for _, row in warmest_records.iterrows():
        city = row["city"]
        interpretations.append(
            f"{city}: amplitud térmica media de {ranges[city]:.1f} °C y "
            f"temperatura media más alta de {row['metrics.temperature.avg']:.1f} °C "
            f"en {MONTH_NAMES[int(row['month']) - 1]} de {int(row['year'])}"
        )
    st.markdown(
        "**Interpretación:** La banda muestra el intervalo entre las temperaturas "
        "mínima y máxima; la línea continua representa la media. "
        + ". ".join(interpretations)
        + "."
    )


def render_radar_interpretation(df_total: pd.DataFrame) -> None:
    monthly_climate = (
        df_total.groupby(["city", "month"], as_index=False)
        .agg(
            mean_temperature=("metrics.temperature.avg", "mean"),
            mean_precipitation=("metrics.precipitation.avg", "mean"),
        )
    )
    interpretations = []
    for city in CITY_COLORS:
        city_months = monthly_climate[monthly_climate["city"] == city].set_index("month")
        warmest_month = city_months["mean_temperature"].idxmax()
        wettest_month = city_months["mean_precipitation"].idxmax()
        interpretations.append(
            f"{city}: mayor temperatura media en {MONTH_NAMES[int(warmest_month) - 1]} "
            f"({city_months.loc[warmest_month, 'mean_temperature']:.1f} °C) y "
            f"mayor precipitación media en {MONTH_NAMES[int(wettest_month) - 1]} "
            f"({city_months.loc[wettest_month, 'mean_precipitation']:.1f} mm)"
        )
    st.markdown(
        "**Interpretación:** Cada eje radial compara las medias históricas de un mes; "
        "temperatura y precipitación usan paneles separados porque tienen unidades y "
        "escalas distintas. "
        + ". ".join(interpretations)
        + "."
    )


def main() -> None:
    st.set_page_config(page_title="Clima de Madrid y Londres", layout="wide")
    st.title("Comparativa climática: Madrid y Londres")
    st.markdown(
        "Datos históricos normalizados a °C y mm. **Madrid** aparece en rojo y "
        "**Londres** en azul."
    )

    try:
        df_total = load_city_data()
        if set(df_total["city"].unique()) != set(CITY_COLORS):
            raise ValueError("No se recibieron datos de ambas ciudades.")
    except (
        requests.exceptions.RequestException,
        ValueError,
        TypeError,
        KeyError,
    ) as error:
        st.error(f"No se pudo cargar el dashboard: {error}")
        st.stop()

    render_summary(df_total)

    st.subheader("Evolución de la temperatura")
    st.plotly_chart(build_evolution_figure(df_total), width="stretch")
    render_evolution_interpretation(df_total)

    st.subheader("Perfil climático: radar mensual")
    st.plotly_chart(build_climate_radar(df_total), width="stretch")
    render_radar_interpretation(df_total)


if __name__ == "__main__":
    main()
