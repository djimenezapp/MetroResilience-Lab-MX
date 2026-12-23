# External events

- `rain_open-meteo_daily.csv`: daily precipitation (mm) at 19.37° N, 99.10° W from the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), CC BY 4.0. Gridded model data at about 9 km: local storms can be missed or misplaced.
- `events.csv`: dated events, scope and press source of each one.
- Earthquakes in `code/events.py`: [USGS ComCat](https://earthquake.usgs.gov/fdsnws/event/1/), magnitude 5.5 or more, felt-relevant events within 700 km of Mexico City. Dates in local time.
