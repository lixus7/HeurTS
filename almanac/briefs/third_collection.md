# Task: write down what you already know about some data sources

Each source below has a short description and the names of its series. Somebody will forecast these series seven days ahead with a program that sees only the recent past of one series, one to three months of it. Your card tells that program what the recent past cannot show. For example, a program that has seen road traffic only in October and November does not know that the roads are empty on 25 December, and a program that has watched the temperature since October does not know how fast a typical year cools down in December.

You get no data. Do not look for any: no network, no search on this disk. Use only what you know about the world. The card is written once and is not revised after anyone has seen a forecast.

**Period.** Sub-daily series start on 2026-10-01 and daily series on 2026-07-01. Forecasts start once a week from 2026-11-01 to 2026-12-20, and each covers seven days.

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
| `days` | list of special days, each `{"date": "2026-12-25", "like": "Sun", "times": 0.6}`. `like` is the weekday whose pattern that day follows, `"Mon"` to `"Sun"`, or `"same"` for its own weekday. `times` is a factor on top of that pattern, 1 if there is nothing more to say |
| `sure_days` | 0 to 1, how much of these effects you would bet on |

About the special days:
- Cover the whole period from the first observation to 2026-12-27, so that the program also knows which days of the past were special.
- Ask first whether the series measures work or free time. On a day off, work-related activity falls. Free-time activity such as reading, browsing, sport or going out often looks like a Sunday and can even rise. Some series contain both.
- For an ordinary public holiday, `"like": "Sun"` with `times` near 1 is the natural starting point. Move away from it only where you know better.
- Think of public holidays in that place, the days around them, bridge days, school and university holidays, the weeks before and after Christmas, shopping events, elections, and customs that move people or machines. List a day only if you expect an effect of more than about 5 percent.
- `times` is a factor even when `scale` is `"add"`. For series that do not react to people, leave the list empty.
- Give typical values and do not exaggerate. An honest small effect is worth more than a dramatic one.

Different places, products or kinds of series in one source deserve their own groups when their seasons or holidays differ. You may write a small Python script to produce the file, for example to give each station its own twelve numbers.

Also write `notes.md` with one line per group on why you chose these values. Check at the end that `cards.json` parses, that every series is covered once, that `months` has twelve finite numbers or is null, and that all dates are valid. Finish within 25 minutes.

## Sources

### `dkpow`

Electricity in Denmark in real time, from the Danish transmission operator Energinet: production by group of plants and exchange with neighbouring areas (positive is import) for the two price areas DK1 (west) and DK2 (east). Unit: MW, average over five minutes. One value is five minutes. Time stamps are in universal time, local time zone Europe/Copenhagen.

Series: `DK1_ExchangeGermany`, `DK1_ExchangeGreatBelt`, `DK1_ExchangeNorway`, `DK1_ExchangeSweden`, `DK1_OffshoreWindPower`, `DK1_OnshoreWindPower`, `DK1_ProductionGe100MW`, `DK1_ProductionLt100MW`, `DK2_BornholmSE4`, `DK2_ExchangeGermany`, `DK2_ExchangeSweden`, `DK2_OffshoreWindPower`, `DK2_OnshoreWindPower`, `DK2_ProductionGe100MW`, `DK2_ProductionLt100MW`

### `firoad`

Road traffic in Finland, vehicles counted by automatic stations of Fintraffic on main roads, both directions together. Unit: vehicles in five minutes. One value is five minutes. Time stamps are in universal time, local time zone Europe/Helsinki.

Series: `1` (vt7_Rita, 60.42 N 25.69 E), `1001` (vt3_Ilmajoki_Majakangas, 62.79 N 22.28 E), `1043` (yt17367_Kurikka_Panttil, 62.67 N 22.38 E), `1070` (st724_Vaasa_Onkilahti, 63.11 N 21.62 E), `114` (vt25_Virkkala, 60.20 N 24.02 E), `1234` (vt5_Toranki, 65.95 N 29.16 E), `1325` (kt89_Vartius, 64.50 N 29.91 E), `143` (kt51_Sundsberg, 60.14 N 24.55 E), `1444` (vt4_Utsjoki, 69.91 N 27.03 E), `1603` (vt1_Syvälampi, 60.38 N 23.63 E), `184` (vt7_Porvoo_Uusikrouvi, 60.43 N 25.75 E), `20033` (st170_Hagaböle_Topo, 60.49 N 26.00 E), `226` (vt23_Kankaanpää, 61.79 N 22.25 E), `304` (vt7_Hamina_Husula, 60.59 N 27.16 E), `438` (vt12_Tre_Paasikiventie, 61.51 N 23.70 E), `503` (vt26_Kouvola_Loveslampi, 60.85 N 27.41 E), `575` (vt7_Pyhtää2, 60.49 N 26.55 E), `630` (vt5_Pertunmaa_Kuortti LAM, 61.40 N 26.39 E), `827` (vt9_Kuopio_Jännevirta LAM, 62.95 N 27.88 E)

### `dewind`

Wind speed at weather stations of the German weather service DWD. Unit: m/s, average over ten minutes. One value is ten minutes. Time stamps are in universal time, local time zone Europe/Berlin.

Series: `00011` (Donaueschingen (Landeplatz), Baden-Württemberg, 680 m above sea level, 47.9736 N 8.5205 E), `00303` (Baruth, Brandenburg, 55 m above sea level, 52.0613 N 13.4997 E), `00691` (Bremen, Bremen, 4 m above sea level, 53.0451 N 8.7981 E), `00963` (Diepholz, Niedersachsen, 38 m above sea level, 52.5881 N 8.3424 E), `01358` (Fichtelberg, Sachsen, 1213 m above sea level, 50.4283 N 12.9536 E), `01612` (Gera-Leumnitz, Thüringen, 311 m above sea level, 50.8812 N 12.1289 E), `01886` (Günzburg, Bayern, 444 m above sea level, 48.4878 N 10.2608 E), `02349` (Hornisgrinde, Baden-Württemberg, 1138 m above sea level, 48.6136 N 8.2033 E), `02667` (Köln/Bonn, Nordrhein-Westfalen, 91 m above sea level, 50.8645 N 7.1575 E), `02985` (Lichtenhain-Mittelndorf, Sachsen, 321 m above sea level, 50.9383 N 14.2094 E), `03244` (Memmingen, Bayern, 614 m above sea level, 47.9821 N 10.1384 E), `03651` (Northeim-Stöckheim, Niedersachsen, 111 m above sea level, 51.7521 N 9.9450 E), `04024` (Putbus, Mecklenburg-Vorpommern, 40 m above sea level, 54.3643 N 13.4771 E), `04393` (Sankt Peter-Ording, Schleswig-Holstein, 5 m above sea level, 54.3279 N 8.6031 E), `04931` (Stuttgart-Echterdingen, Baden-Württemberg, 371 m above sea level, 48.6883 N 9.2235 E), `05397` (Weiden, Bayern, 440 m above sea level, 49.6662 N 12.1844 E), `05779` (Zinnwald-Georgenfeld, Sachsen, 877 m above sea level, 50.7313 N 13.7516 E), `06091` (Spiekeroog (SWN), Niedersachsen, 14 m above sea level, 53.7674 N 7.6721 E), `06163` (Dörnick, Schleswig-Holstein, 27 m above sea level, 54.1654 N 10.3519 E), `07370` (Waldmünchen, Bayern, 499 m above sea level, 49.3910 N 12.6838 E), `07416` (Birkelbach, Nordrhein-Westfalen, 541 m above sea level, 51.0112 N 8.2733 E), `14138` (Falkenberg (Grenzschichtmessfeld), Brandenburg, 73 m above sea level, 52.1655 N 14.1224 E), `15520` (Frasdorf-Greimelberg, Bayern, 656 m above sea level, 47.8190 N 12.2956 E), `19912` (Bichl, Bayern, 630 m above sea level, 47.7147 N 11.4166 E)

### `uklevel`

Water level of rivers and other waters in England, from the gauges of the Environment Agency. Unit: m. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/London.

Series: `0abceabb-9c79-49b8-90d5-7a69e7409e5b` (Roe Bridge, River Brock, 53.862620, -2.791103), `15eae722-7f1f-41cb-a93e-2acdeca10a0a` (North Muskham, River Trent, 53.136170, -0.799124), `22418fd8-096e-4337-b2f7-6bb22097cc7c` (Braunton Butts Bridge, River Caen, 51.111292, -4.161795), `2b7dbc4a-cbef-464e-a817-43ce09d239e2` (Moorhouse, Trout Beck, 54.696047, -2.377259), `3f7974e1-81b7-4304-b7ac-13ebd7d38693` (Huddersfield York Avenue, Allison Dyke, 53.665909, -1.780614), `495f77ee-11d2-4e3d-999a-9b1b6628ac61` (Cleobury Mortimer Eagle Lane, 52.377799, -2.481344), `9bd32816-7703-4e7c-b3d8-08efab6f5ad1` (Bridge Street Shaw, River Beal, 53.586045, -2.088957), `c74ff5fd-358f-460d-a8a7-c8aec3d65798` (Tame Street, 53.480381, -2.071106), `d2d2a44c-25cb-4b0d-b4a5-4929e1d11975` (Torrington, River Torridge, 50.946929, -4.137288), `def06321-a000-40ba-bb67-289467dddf5b` (Fairburn Sluices, Aire Washlands, 53.738253, -1.290587), `f57fef86-d163-4c07-a796-6da7f5f90cd9` (Kirkland Bridge, River Wyre, 53.880887, -2.779552), `fff0c2da-54e5-40af-9618-a97848d71c2e` (Brent Cross, River Brent, 51.577539, -0.217549)

### `msbike`

Bicycle counts at the permanent counting stations of the city of Münster, Germany. Unit: bicycles in a quarter of an hour. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Berlin.

Series: `100020113` (Wolbecker Straße), `100031297` (Promenade (nördl. Salzstraße)), `100031300` (Hafenstraße), `100034978` (Gartenstraße), `100034980` (Hammer Straße), `100034981` (Weseler Straße), `100034982` (Hüfferstraße), `100034983` (Warendorfer Straße), `100035541` (Neutor), `100053305` (Kanalpromenade, Abschnitt 5), `300037405` (Promenade (westl. Hals)), `300037544` (Kanalpromenade, Abschnitt 1 (Dingstiege)), `300037920` (Lütkenbecker Str.), `300037925` (Goldstraße), `300037928` (Kinderhauser Str.), `300037931` (Gasselstiege), `300037932` (Schmeddingstraße), `300037933` (Weißenburg Str.), `300037936` (Kanalpromenade, Abschnitt 6), `300038855` (Bismarckallee), `300039328` (Coesfelder Kreuz), `300039331` (Grevener Straße)

### `parking`

Free spaces in public car parks in the city of Basel, Switzerland. The series counts free spaces, so that it is low when the car park is busy. Unit: free parking spaces. One value is an hour. Time stamps are in universal time, local time zone Europe/Zurich.

Series: `aeschen`, `badbahnhof`, `bahnhofsued`, `centralbahn`, `city`, `claramatte`, `elisabethen`, `europe`, `steinen`, `storchen`

### `o3`

Ozone at air quality stations in Germany, from the German Environment Agency. Unit: micrograms per cubic metre, hourly mean. One value is an hour. Time stamps are in universal time, local time zone Europe/Berlin.

Series: `1114` (Köln-Rodenkirchen, Köln, North Rhine-Westphalia, suburban area, background), `1139` (Aachen-Burtscheid, Aachen, North Rhine-Westphalia, urban area, background), `1452` (Westeifel Wascheid, Wascheid, Rhineland-Palatinate, rural area, background), `1494` (Pirmasens-Innenstadt, Pirmasens, Rhineland-Palatinate, urban area, background), `1777` (Leuna, Leuna, Saxony-Anhalt, suburban area, industry), `1846` (Neuhaus, Neuhaus, Thuringia, rural secluded, background), `21` (Potsdam-Zentrum, Potsdam, Brandenburg, urban area, background), `216` (Mannheim-Nord, Mannheim, Baden-Württemberg, suburban area, background), `242` (Pforzheim, Pforzheim, Baden-Württemberg, urban area, background), `286` (Freiburg, Freiburg, Baden-Württemberg, urban area, background), `465` (Kempten (Allgäu)/Westendstraße, Kempten (Allgäu), Bavaria, suburban area, background), `513` (Bad Reichenhall/Kirchholzstraße, Bad Reichenhall,Kirchholzstraße, Bavaria, urban area, background), `615` (Garmisch-Partenkirchen/Wasserwerk, Garmisch-Partenkirchen, Bavaria, rural near town, background), `650` (Wiesbaden Süd, Wiesbaden, Hesse, urban area, background), `680` (Kleiner Feldberg, Glashütten, Hesse, rural area, background), `81` (Spremberg, Spremberg, Brandenburg, suburban area, background), `870` (Rostock-Warnemünde, Rostock-Warnemünde, Mecklenburg-West Pomerania, urban area, background), `931` (Emsland, Lingen, Lower Saxony, suburban area, background), `959` (Solling-Süd, Uslar, OT Schönhagen, Lower Saxony, rural area, background)

### `hkborder`

Passengers who arrive in or depart from Hong Kong, by control point, from the Hong Kong Immigration Department. Unit: persons per day. One value is a day. Days follow the local calendar, local time zone Asia/Hong_Kong.

Series: `Airport_Arrival`, `Airport_Departure`, `China Ferry Terminal_Arrival`, `China Ferry Terminal_Departure`, `Express Rail Link West Kowloon_Arrival`, `Express Rail Link West Kowloon_Departure`, `Harbour Control_Arrival`, `Harbour Control_Departure`, `Heung Yuen Wai_Arrival`, `Heung Yuen Wai_Departure`, `Hong Kong-Zhuhai-Macao Bridge_Arrival`, `Hong Kong-Zhuhai-Macao Bridge_Departure`, `Kai Tak Cruise Terminal_Arrival`, `Kai Tak Cruise Terminal_Departure`, `Lo Wu_Arrival`, `Lo Wu_Departure`, `Lok Ma Chau Spur Line_Arrival`, `Lok Ma Chau Spur Line_Departure`, `Macao Ferry Terminal_Arrival`, `Macao Ferry Terminal_Departure`, `Man Kam To_Arrival`, `Man Kam To_Departure`, `Shenzhen Bay_Arrival`, `Shenzhen Bay_Departure`

### `edvisit`

Emergency department visits in German hospitals with a given syndrome, from the Robert Koch Institute. The name gives the syndrome and the age group in years: ARI acute respiratory infection, SARI severe acute respiratory infection, ILI influenza-like illness, COVID, RSV, GI gastrointestinal infection. 00+ means all ages. Unit: percent of all emergency visits of that age group. One value is a day. Days follow the local calendar, local time zone Europe/Berlin.

Series: `ARI_0-4`, `ARI_10-14`, `ARI_40-59`, `ARI_60-79`, `COVID_0-4`, `COVID_15-19`, `COVID_40-59`, `COVID_60-79`, `GI_0-4`, `GI_15-19`, `GI_40-59`, `GI_60-79`, `ILI_00+`, `ILI_15-19`, `ILI_40-59`, `ILI_80+`, `RSV_00+`, `RSV_40-59`, `RSV_80+`, `SARI_00+`, `SARI_15-19`, `SARI_5-9`, `SARI_80+`

### `webuse`

Visitors of data set pages on the open data portal of the canton of Basel-Landschaft, Switzerland. Unit: visitors per day. One value is a day. Days follow the local calendar, local time zone Europe/Zurich.

Series: `10010` (Wohnbevölkerung nach Geschlecht, Alter, Gemeinde und Jahr (seit 2003) (Bevölkerung und Gesellschaft)), `10090` (Überbauungsstand nach Zone, Erschliessung, Gemeinde und Jahr (seit 2016) (Umwelt)), `10190` (Endverbrauch von Elektrizität nach Gemeinde und Jahr (seit 1990) (Energie)), `10260` (Leerwohnungsziffer nach Zimmerzahl, Gemeinde und Jahr (seit 2002) (Bevölkerung und Gesellschaft)), `10350` (Covid-19: Tägliche Todesfälle (Februar 2020 - Januar 2023) (Gesundheit, Bevölkerung und Gesellschaft)), `10430` (Abschlüsse von Studierenden mit Wohnkanton BL an Schweizer Hochschulen nach Hochschultyp, Fachbereich, Geschlecht, Examensstufe und Jahr (seit 1980) (Bildung, Kultur und Sport)), `10600` (Staatssteuern der natürlichen Personen nach Vermögensklasse und Jahr (seit 2013) (Wirtschaft und Finanzen)), `10680` (Bilanz der Wohnbevölkerung nach Gemeinde und Quartal (seit 2003) (Bevölkerung und Gesellschaft)), `10990` (Arbeitsstätten und Beschäftigte nach Wirtschaftssektor, Gemeinde und Jahr (seit 2011) (Wirtschaft und Finanzen, Bevölkerung und Gesellschaft)), `11180` (Adressen der Berufs-, Mittel- und Hochschulen (Bildung, Kultur und Sport)), `11580` (Wohnbevölkerung nach höchster abgeschlossener Ausbildung nach Nationalität, Geschlecht, Altersklasse und Periode (seit 2010/2014) (Bevölkerung und Gesellschaft, Bildung, Kultur und Sport)), `11970` (Arealstatistik: Bodennutzung und -bedeckung nach Hauptbereich, Klasse, Gemeinde und Erhebungsperiode (seit 1982) (Umwelt)), `12150` (Wohnbevölkerung nach Gemeinde und Jahr (1699 - 2000) (Bevölkerung und Gesellschaft)), `12290` (Nationalratswahlen: Wähleranteil, Anzahl Kandidierende, Anzahl Listen, Anzahl Gewählte nach Partei und Jahr (seit 1991) (Regierung und öffentlicher Sektor)), `12430` (Gemeinderatsnachwahlen 2024: Kandidierendenresultate (Regierung und öffentlicher Sektor)), `12510` (Luftqualität Station A2 Hard (halbstündliche Messdaten seit Januar 2020) (Umwelt, Gesundheit)), `12710` (Wetter Messstation Liestal Gewerbeschule (halbstündliche Daten September 2024 - April 2025) (Umwelt)), `12780` (Eidgenössische und kantonale Wahlen: Kandidierendenresultate nach Gemeinde (seit 2003) (Regierung und öffentlicher Sektor)), `12860` (Wohnbevölkerung nach Religionszugehörigkeit, Gemeinde und Periode (seit 2010/2014) (Bevölkerung und Gesellschaft, Bildung, Kultur und Sport)), `12990` (Wirtschaftsflächen: Verfügbare Areale und Immobilien (Wirtschaft und Finanzen)), `13080` (Abstimmungsverhalten der Landratsmitglieder (seit 2018) (Regierung und öffentlicher Sektor)), `13150` (Mitglieder landrätlicher Gremien (seit 2017) (Regierung und öffentlicher Sektor)), `13230` (Alters- und Pflegeheime: Kennzahlen (seit 2006) (Gesundheit, Bevölkerung und Gesellschaft)), `df5befc9-9d5b-40ae-9310-84db9480f044_friedensrichterkreis`

