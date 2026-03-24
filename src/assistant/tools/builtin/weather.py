"""Weather tool using Open-Meteo API (free, no API key needed)."""

from __future__ import annotations


import httpx
import structlog

from src.assistant.tools.registry import ToolRegistry

log = structlog.get_logger()

# Weather code descriptions
WMO_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


async def _geocode(city: str) -> tuple[float, float, str] | None:
    """Get lat/lon for a city name using Open-Meteo geocoding."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en"},
        )
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return None
        r = results[0]
        return r["latitude"], r["longitude"], f"{r['name']}, {r.get('country', '')}"


def register(registry: ToolRegistry) -> None:
    """Register weather tool."""

    @registry.tool(
        name="get_weather",
        description="Get current weather and forecast for a city. Parameters: city (name like 'San Francisco', 'London', 'Tokyo').",
    )
    async def get_weather(city: str) -> str:
        try:
            # Geocode city
            location = await _geocode(city)
            if not location:
                return f"Could not find city: {city}"

            lat, lon, display_name = location

            # Get weather
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                        "timezone": "auto",
                        "forecast_days": 3,
                    },
                )
                data = resp.json()

            current = data.get("current", {})
            daily = data.get("daily", {})

            # Current weather
            temp = current.get("temperature_2m", "?")
            feels = current.get("apparent_temperature", "?")
            humidity = current.get("relative_humidity_2m", "?")
            wind = current.get("wind_speed_10m", "?")
            code = current.get("weather_code", 0)
            condition = WMO_CODES.get(code, "unknown")

            lines = [
                f"Weather in {display_name}:",
                f"  Now: {temp}°C (feels like {feels}°C), {condition}",
                f"  Humidity: {humidity}%, Wind: {wind} km/h",
            ]

            # 3-day forecast
            if daily.get("time"):
                lines.append("  Forecast:")
                for i in range(min(3, len(daily["time"]))):
                    day = daily["time"][i]
                    hi = daily["temperature_2m_max"][i]
                    lo = daily["temperature_2m_min"][i]
                    rain = daily["precipitation_probability_max"][i]
                    dcode = daily["weather_code"][i]
                    dcond = WMO_CODES.get(dcode, "")
                    lines.append(f"    {day}: {lo}°-{hi}°C, {dcond}, {rain}% rain chance")

            return "\n".join(lines)

        except Exception as e:
            return f"Weather lookup failed: {e}"
