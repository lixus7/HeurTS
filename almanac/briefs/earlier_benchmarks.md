# Task: write down what you already know about some data sources

Each source below has a short description and the names of its series. Somebody will forecast these series, from a day to a few months ahead, with a program that sees only the past of one series. Your card tells that program what the recent past cannot show. For example, a program that has seen road traffic only in October and November does not know that the roads are empty on 25 December, and a program that has watched the temperature since October does not know how fast a typical year cools down in December.

You get no data. Do not look for any: no network, no search on this disk. Use only what you know about the world. The card is written once and is not revised after anyone has seen a forecast.

**Public data.** These are public data sets, and you may have read about them. Do not try to recall their values or the events of a particular year. Write what holds in a typical year for this kind of series at this place.

**Period.** Each source states its period. Forecasts are made in the last tenth to the last third of it, so the special days there matter most.

## What to write

Write `cards.json` in this folder. It maps each source name to a list of groups. A group holds series that behave alike, and every series of the source must belong to exactly one group.

| Field | Meaning |
|---|---|
| `series` | list of series names, or `"all"` |
| `clock` | `"wall"` if the daily rhythm follows people and their clocks, so that it moves by one hour in universal time when daylight saving time begins or ends. `"sun"` if it follows the sun or nature. `"none"` if there is no daily rhythm or the series is daily |
| `tz` | the IANA time zone whose clocks and dates matter for this group, such as `"Europe/Oslo"` |
| `tide` | `true` only if the moon's tides drive the series |
| `sun` | `{"lat": .., "lon": ..}` only if the value is roughly proportional to the sunlight at that place, such as solar power. Otherwise `null` |
| `scale` | `"ratio"` if seasonal and holiday effects multiply the level, as for counts and electricity. `"add"` if they add to it, as for temperature |
| `months` | twelve numbers, the typical level in the middle of January to December, averaged over whole days and over many years. With `"ratio"` only the proportions matter. With `"add"` use the unit of the series. Write `null` if you do not expect a stable seasonal pattern |
| `sure_months` | 0 to 1, how much of the typical seasonal change you would bet on for this group in this year |
| `days` | list of special days, each `{"date": "2014-12-25", "like": "Sun", "times": 0.6}`. `like` is the weekday whose pattern that day follows, `"Mon"` to `"Sun"`, or `"same"` for its own weekday. `times` is a factor on top of that pattern, 1 if there is nothing more to say |
| `sure_days` | 0 to 1, how much of these effects you would bet on |

About the special days:
- Cover the whole period of the source, so that the program also knows which days of the past were special. When a period spans many years, write a small script with the rules of the holidays instead of typing dates.
- Ask first whether the series measures work or free time. On a day off, work-related activity falls. Free-time activity such as reading, browsing, sport or going out often looks like a Sunday and can even rise. Some series contain both.
- For an ordinary public holiday, `"like": "Sun"` with `times` near 1 is the natural starting point. Move away from it only where you know better.
- Think of public holidays in that place, the days around them, bridge days, school and university holidays, the weeks before and after Christmas, shopping events, elections, and customs that move people or machines. List a day only if you expect an effect of more than about 5 percent.
- `times` is a factor even when `scale` is `"add"`. For series that do not react to people, leave the list empty.
- Give typical values and do not exaggerate. An honest small effect is worth more than a dramatic one.

Different places, products or kinds of series in one source deserve their own groups when their seasons or holidays differ. You may write a small Python script to produce the file, for example to give each station its own twelve numbers.

Also write `notes.md` with one line per group on why you chose these values. Check at the end that `cards.json` parses, that every series is covered once, that `months` has twelve finite numbers or is null, and that all dates are valid. Finish within 25 minutes.

## Sources

### `electricity_portugal`

Electricity use of 370 clients in Portugal, such as homes, shops, offices and factories, metered every 15 minutes. Forecasts are made for each client by quarter hour, hour, day and week. Unit: kW or kWh. Time stamps: local time of Portugal. Period: 2011-01-01 to 2014-12-31.

Series: `clients`

### `solar_alabama`

Output of 137 solar power plants in the state of Alabama, United States. Forecasts are made for each plant by ten minutes, hour, day and week. Unit: MW. Time stamps: local standard time, UTC-6. Period: 2006-01-01 to 2006-12-31.

Series: `plants`

### `us_births`

Number of births in the United States per day. Forecasts are made by day and by week. Unit: births. Time stamps: local calendar days. Period: 1969-01-01 to 1988-12-31.

Series: `births`

### `saugeen_river`

Mean daily flow of the Saugeen River at Walkerton, Ontario, Canada. Forecasts are made by day and by week. Unit: cubic metres per second. Time stamps: local calendar days. Period: 1915-01-01 to 1979-12-31.

Series: `flow`

### `restaurant_japan`

Number of visitors per day at 807 restaurants in Japan. Unit: visitors. Time stamps: local calendar days. Period: 2016-01-01 to 2017-04-22.

Series: `restaurants`

### `pasta_italy`

Packs sold per day of 118 pasta products from four brands in one grocery store in Italy. Forecasts are made by day and by week. Unit: packs. Time stamps: local calendar days. Period: 2014-01-02 to 2018-12-31.

Series: `products`

### `seattle_freeway_speed`

Average speed of traffic at 323 detector stations on the freeways I-5, I-405, I-90 and SR-520 around Seattle, United States. Forecasts are made by five minutes, hour and day. The series is a speed: it is high when the road is empty and falls in congestion. Unit: miles per hour. Time stamps: local time. Period: 2015-01-01 to 2015-12-31.

Series: `stations`

### `shenzhen_taxi_speed`

Average speed of taxis on 156 major roads in Luohu District, Shenzhen, China. The series is a speed: it is high when the road is empty and falls in congestion. Forecasts are made by quarter hour and hour. Unit: kilometres per hour. Time stamps: local time. Period: 2015-01-01 to 2015-01-31.

Series: `roads`

### `madrid_traffic`

Traffic intensity at 30 measuring points on streets in Madrid, Spain. Forecasts are made by hour and by day. Unit: vehicles per hour. Time stamps: local time. Period: 2018-01-01 to 2019-12-31.

Series: `points`

### `ett1`

An electricity transformer in a county of a province in China: loads on the high, middle and low voltage side, each as useful and useless (reactive) load, and the temperature of the oil in the transformer. Loads can be negative. Forecasts are made by quarter hour, hour, day and week. Unit: MW or MVar for loads, degrees Celsius for oil temperature. Time stamps: local time. Period: 2016-07-01 to 2018-06-26.

Series: `high useful load`, `high useless load`, `middle useful load`, `middle useless load`, `low useful load`, `low useless load`, `oil temperature`

### `ett2`

A second electricity transformer in another county of the same province in China, with the same seven series. Forecasts are made by quarter hour, hour, day and week. Unit: MW or MVar for loads, degrees Celsius for oil temperature. Time stamps: local time. Period: 2016-07-01 to 2018-06-26.

Series: `high useful load`, `high useless load`, `middle useful load`, `middle useless load`, `low useful load`, `low useless load`, `oil temperature`

### `jena_weather`

Weather station on the roof of the Max Planck Institute for Biogeochemistry in Jena, Germany (50.91 N 11.57 E). Forecasts are made by ten minutes, hour and day. Unit: as given with each name. Time stamps: local standard time, UTC+1 all year. Period: 2020-01-01 to 2020-12-31.

Series: `air pressure (mbar)`, `air temperature (degC)`, `potential temperature (K)`, `dew point (degC)`, `relative humidity (%)`, `saturation water vapour pressure (mbar)`, `actual water vapour pressure (mbar)`, `water vapour pressure deficit (mbar)`, `specific humidity (g/kg)`, `water vapour concentration (mmol/mol)`, `air density (g/m3)`, `wind speed (m/s)`, `maximum wind speed (m/s)`, `wind direction (deg)`, `rainfall (mm)`, `duration of rain (s)`, `short wave downward radiation (W/m2)`, `photosynthetically active radiation (umol/m2/s)`, `maximum photosynthetically active radiation (umol/m2/s)`, `logger temperature (degC)`, `carbon dioxide (ppm)`

### `berkeley_campus`

Electricity use per hour of buildings on the campus of the University of California in Berkeley, United States. Each series name is the main use of a building. Unit: kWh. Time stamps: local time. Period: 2016-01-01 to 2017-12-31.

Series: `education`, `assembly`, `public`, `lodging`, `parking`, `science`, `utility`

### `minneapolis_buildings`

Electricity use per hour of buildings of one large institution in Minneapolis, United States. Each series name is the main use of a building. Unit: kWh. Time stamps: local time. Period: 2016-01-01 to 2017-12-31.

Series: `office`, `education`, `public`, `lodging`

### `london_homes`

Electricity use per hour of single homes in London, United Kingdom, from smart meters. Unit: kWh. Time stamps: local time. Period: 2011-11-01 to 2014-02-28.

Series: `homes`

### `ontario_homes`

Electricity use per hour of single homes in Waterloo, Ontario, Canada. Unit: kW. Time stamps: local time. Period: 2011-01-01 to 2011-12-31.

Series: `homes`

### `spain_load`

Electricity demand of the whole of Spain per hour. Unit: MW. Time stamps: central European standard time, UTC+1 all year. Period: 2015-01-01 to 2018-12-31.

Series: `Spain`

### `newengland_load`

Electricity demand per hour in the eight load zones of the grid operator ISO New England, United States. Unit: MW. Time stamps: local time. Period: 2016-01-01 to 2017-12-31.

Series: `Connecticut`, `Maine`, `New Hampshire`, `Rhode Island`, `Vermont`, `Northeast Massachusetts and Boston`, `Southeast Massachusetts`, `West and Central Massachusetts`

### `sceaux_home`

Electricity use per hour of one house in Sceaux, a suburb of Paris, France. Electric water heater and air conditioner are among the appliances. Unit: kW. Time stamps: local time. Period: 2007-01-01 to 2010-11-26.

Series: `house`

### `bayarea_occupancy`

Road occupancy per hour at 862 sensors on freeways in the San Francisco Bay Area, United States. The series gives the share of time that a sensor is covered by vehicles, so that it is high in dense traffic. Unit: share between 0 and 1. Time stamps: local time. Period: 2015-01-01 to 2016-12-31.

Series: `sensors`

### `pems03`

Traffic flow every five minutes at 358 stations on freeways in Caltrans District 3, around Sacramento, California. Unit: vehicles in five minutes. Time stamps: local time. Period: 2018-09-01 to 2018-11-30.

Series: `stations`

### `pems04`

Traffic flow every five minutes at 307 stations on freeways in Caltrans District 4, the San Francisco Bay Area, California. Unit: vehicles in five minutes. Time stamps: local time. Period: 2018-01-01 to 2018-02-28.

Series: `stations`

### `pems07`

Traffic flow every five minutes at 883 stations on freeways in Caltrans District 7, Los Angeles and Ventura, California. Unit: vehicles in five minutes. Time stamps: local time. Period: 2017-05-01 to 2017-08-06.

Series: `stations`

### `pems08`

Traffic flow every five minutes at 170 stations on freeways in Caltrans District 8, San Bernardino and Riverside, California. Unit: vehicles in five minutes. Time stamps: local time. Period: 2016-07-01 to 2016-08-31.

Series: `stations`

