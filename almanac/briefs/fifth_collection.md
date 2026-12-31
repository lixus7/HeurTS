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

### `geo`

Air temperature in degrees Celsius measured at Austrian weather stations. Unit: °C. One value is ten minutes. Time stamps are in universal time, local time zone Europe/Vienna.

Series: `1` (Aflenz), `23` (Enns), `50` (Landeck), `71` (Preitenegg), `95` (St.Veit an der Glan), `121` (Nauders), `146` (Holzgau), `167` (Mürzzuschlag), `221` (Stockerau), `2602` (Hohenau), `4611` (Mattighofen), `5882` (Gumpoldskirchen), `7110` (Lunz am See), `9110` (Kössen), `10500` (Mönichkirchen), `11706` (Seefeld), `12530` (St. Johann im Pongau), `14103` (Bludenz), `15210` (Virgen), `16411` (St. Radegund), `17701` (St. Jakob im Defereggental), `19711` (Kornat), `21300` (Bad Eisenkappel)

### `fmi`

Hourly mean wind speed in metres per second at automatic weather stations in Finland. Unit: m/s. One value is an hour. Time stamps are in universal time, local time zone Europe/Helsinki.

Series: `100683` (Porvoo Kilpilahti satama), `100932` (Hanko Russarö), `100997` (Kirkkonummi Mäkiluoto), `101044` (Pori lentoasema), `101237` (Lappeenranta lentoasema), `101291` (Kankaanpää Niinisalo lentokenttä), `101485` (Vaasa Klemettilä), `101636` (Lieksa Lampela), `101690` (Ylivieska lentokenttä), `101826` (Suomussalmi Pesiö), `101939` (Sodankylä Luosto), `101987` (Kittilä Kenttärova), `102047` (Inari Kaamanen), `105392` (Sipoo Itätoukki), `108020` (Inkoo Jakobramsjö), `137190` (Rovaniemi lentoasema), `874863` (Espoo Tapiola)

### `vmm`

Water levels in metres at stream gauges in Flanders, Belgium. Unit: m. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Brussels.

Series: `L01_495` (Boezinge/Ieperlee), `L02_42B` (Bredene/Noordede), `L03_438` (Boekhoute/Leopoldkanaal), `L04_00C` (Letterhoutem/Molenbeek (Kottembeek)), `L04_038` (Merchtem/Grote Molenbeek), `L06_342` (Nederzwalm/Zwalmbeek), `L08_093` (Wilsele/Dijle), `L08_115` (Heverlee/Molenbeek), `L08_202` (Zaventem/Woluwe/opwaarts Henneaulaan), `L09_154` (Zoutleeuw/Kleine Gete), `L09_163` (Spalbeek/Herk), `L10_058` (Kasterlee/Kleine Nete/Desselsebaan), `L10_079` (Balen/Grote_Nete), `L11_025` (Neerpelt/Dommel), `L11_569` (Sint-Martens-Voeren/Veurs)

### `nea`

Air temperature in degrees Celsius at Singapore weather stations, averaged over each quarter hour. Unit: °C. One value is a quarter of an hour. Time stamps are in universal time, local time zone Asia/Singapore.

Series: `S06` (Paya Lebar Meteorological Station), `S102` (Semakau Island), `S104` (Woodlands Avenue 9), `S106` (Jalan Noordin (Pulau Ubin)), `S109` (Ang Mo Kio Avenue 5), `S111` (Scotts Road), `S115` (Tuas South Avenue 3), `S116` (Pasir Panjang Terminal), `S117` (Banyan Road (Jurong Island)), `S121` (Old Choa Chu Kang Road), `S23` (Tengah Meteorological Station), `S24` (Changi Meteorological Station), `S43` (Kim Chuan Road), `S44` (Nanyang Avenue), `S50` (Clementi Road), `S60` (Artillery Avenue (Sentosa)), `S80` (Sembawang Meteorological Station)

### `lt`

Hourly air temperature in degrees Celsius at Lithuanian meteorological stations. Unit: °C. One value is an hour. Time stamps are in universal time, local time zone Europe/Vilnius.

Series: `akmenes-ams` (Akmenės AMS), `anyksciu-ams` (Anykščių AMS), `birzu-ams` (Biržų AMS), `duksto-ams` (Dūkšto AMS), `jonavos-ams` (Jonavos AMS), `jurbarko-ams` (Jurbarko AMS), `kalvarijos-ams` (Kalvarijos AMS), `kelmes-ams` (Kelmės AMS), `kretingos-ams` (Kretingos AMS), `kybartu-ams` (Kybartų AMS), `lazdiju-ams` (Lazdijų AMS), `mazeikiu-ams` (Mažeikių AMS), `pagegiu-ams` (Pagėgių AMS), `panevezio-ams` (Panevėžio AMS), `prienu-ams` (Prienų AMS), `rietavo-ams` (Rietavo AMS), `sakiu-ams` (Šakių AMS), `siauliu-ams` (Šiaulių AMS), `skuodo-ams` (Skuodo AMS), `taurages-ams` (Tauragės AMS), `traku-ams` (Trakų AMS), `varenos-ams` (Varėnos AMS), `vezaiciu-ams` (Vėžaičių AMS), `zarasu-ams` (Zarasų AMS)

### `eccc`

Hourly air temperature in degrees Celsius at Canadian climate stations. Unit: °C. One value is an hour. Time stamps are in universal time, local time zone America/Vancouver.

Series: `1015630` (NORTH COWICHAN), `1057051` (SANDSPIT AIRPORT AUTO), `1096454` (PRINCE GEORGE MASSEY AUTO), `1128582` (VERNON AUTO), `119BLM0` (DEASE LAKE (AUT)), `2202102` (FORT SIMPSON CLIMATE), `3012209` (EDMONTON BLATCHFORD), `3044923` (ONEFOUR CDA), `4018642` (WATROUS EAST), `4057165` (SASKATOON RCS), `5013117` (WASAGAMING), `5032951` (VICTORIA BEACH (AUT)), `6092920` (GORE BAY CLIMATE), `6137154` (RIDGETOWN RCS), `7014160` (L'ASSOMPTION), `7043BP9` (ILE ROUGE), `7063370` (JONQUIERE), `8101605` (FREDERICTON CDA CS), `8204909` (ST PAUL ISLAND (AUT)), `8401298` (CORNER BROOK), `8502799` (NAIN)

### `mf`

Daily maximum air temperature under shelter in degrees Celsius at stations in metropolitan France. Unit: °C. One value is a day. Days follow the local calendar, local time zone Europe/Paris.

Series: `01014002` (ARBENT), `05063402` (LA MEIJE-NIVOSE), `07161001` (MONTPEZAT SA), `11168001` (GRANES), `15050001` (LE CLAUX), `19164001` (PEYRELEVADE), `21527001` (LA ROCHEPOT), `26056001` (BOURDEAUX), `30003001` (AIGUES-MORTES), `34032002` (BEZIERS-COURTADE), `37241001` (SAVIGNE/LATHAN), `41075003` (DROUE - MORACHE), `45004001` (AMILLY), `49191001` (MARTIGNE-BRIAND), `54171001` (DONCOURT-LES-CONFLANS), `58160001` (NEVERS-MARZY), `63222001` (MEILHAUD), `66137003` (LE PERTHUS), `70447002` (RIOZ), `73290002` (TERMIGNON-CLIM), `77239001` (JOUY-LE-CHATEL), `83044003` (COMPS-SUR-ARTUBY), `87009003` (BEAUMONT DU LAC), `95690001` (WY-DIT)

### `rmi`

Atmospheric pressure at station level in hectopascals, averaged over the last minute at Belgian automatic weather stations. Unit: hPa. One value is ten minutes. Time stamps are in universal time, local time zone Europe/Brussels.

Series: `6414` (BEITEM), `6418` (ZEEBRUGGE), `6434` (MELLE), `6438` (STABROEK), `6439` (SINT-KATELIJNE-WAVER), `6447` (UCCLE), `6455` (DOURBES), `6459` (ERNAGE), `6464` (RETIE), `6472` (HUMAIN), `6477` (DIEPENBEEK), `6484` (BUZENOL), `6494` (MONT RIGI)

### `xema`

Daily mean relative humidity in percent at automatic weather stations in Catalonia. Unit: %. One value is a day. Days follow the local calendar, local time zone Europe/Madrid.

Series: `C6` (Castellnou de Seana), `CI` (Sant Pau de Segúries), `CY` (Muntanyola), `D8` (Horta de Sant Joan), `DN` (Anglès), `U3` (Sant Martí Sarroca), `UF` (PN del Garraf - el Rascler), `UP` (Cabrils), `V4` (Montesquiu), `VK` (Raimat), `VX` (Tagamanent - PN del Montseny), `WB` (Albesa), `WN` (Montserrat - Sant Dimes), `WV` (Guardiola de Berguedà), `X6` (Baldomar), `XE` (Tarragona - Complex Educatiu), `XM` (els Alamús), `XU` (Canyelles), `YA` (Puigcerdà), `YK` (Terrassa), `YS` (Cabanes), `Z3` (Malniu (2.229 m)), `ZE` (el Port del Comte (2.288 m))

### `bologna`

Hourly bicycle counts at fixed counting stations in Bologna, using the reported total across directions. Unit: bicycles. One value is an hour. Time stamps are in universal time, local time zone Europe/Rome.

Series: `Laura_Bassi` (Bicycle counter at Laura Bassi), `Levante_I` (Bicycle counter at Levante I), `Levante_II` (Bicycle counter at Levante II), `Manzi` (Bicycle counter at Manzi), `Massarenti_I` (Bicycle counter at Massarenti I), `Massarenti_II` (Bicycle counter at Massarenti II), `Mazzini_I` (Bicycle counter at Mazzini I), `Mazzini_II` (Bicycle counter at Mazzini II), `Murri_I` (Bicycle counter at Murri I), `Murri_II` (Bicycle counter at Murri II), `Orti_II` (Bicycle counter at Orti II), `Saragozza_I` (Bicycle counter at Saragozza I), `Saragozza_II` (Bicycle counter at Saragozza II), `Stalingrado_I` (Bicycle counter at Stalingrado I), `Stalingrado_II` (Bicycle counter at Stalingrado II), `Sturzo_I` (Bicycle counter at Sturzo I), `Sturzo_II` (Bicycle counter at Sturzo II), `Zanardi_I` (Bicycle counter at Zanardi I), `Zanardi_II` (Bicycle counter at Zanardi II)

### `oslo`

Daily counts of bike share trips by departure station in Oslo, grouped by local start date. Unit: trips. One value is a day. Days follow the local calendar, local time zone Europe/Oslo.

Series: `392` (Bike station at Sjøsiden), `403` (Bike station at Parkveien), `425` (Bike station at Adamstuen), `461` (Bike station at Vålerenga), `500` (Bike station at Anker Hotel), `527` (Bike station at Biskop Gunnerus' gate), `572` (Bike station at Skøyen), `583` (Bike station at Galgeberg), `600` (Bike station at Dyvekes bru), `1755` (Bike station at Aker Brygge 1 mot Nasjonalmuseet), `2328` (Bike station at The Hub), `6026` (Bike station at Østbanehallen)

### `la`

Daily municipal service requests in Los Angeles by council district and local creation date. Unit: requests. One value is a day. Days follow the local calendar, local time zone America/Los_Angeles.

Series: `1` (City Council District 1), `2` (City Council District 2), `3` (City Council District 3), `4` (City Council District 4), `5` (City Council District 5), `6` (City Council District 6), `7` (City Council District 7), `8` (City Council District 8), `9` (City Council District 9), `10` (City Council District 10), `11` (City Council District 11), `12` (City Council District 12), `13` (City Council District 13), `14` (City Council District 14), `15` (City Council District 15)

### `austin`

Daily public service requests submitted to Austin’s municipal service system, grouped by creation date and council district. Unit: requests. One value is a day. Days follow the local calendar, local time zone America/Chicago.

Series: `1` (City Council District 1), `2` (City Council District 2), `3` (City Council District 3), `4` (City Council District 4), `5` (City Council District 5), `6` (City Council District 6), `7` (City Council District 7), `8` (City Council District 8), `9` (City Council District 9), `10` (City Council District 10)

### `boston`

Daily counts of Boston municipal service requests by council district and opening date, combining the legacy and new case systems. Unit: requests. One value is a day. Days follow the local calendar, local time zone America/New_York.

Series: `1` (City Council District 1), `2` (City Council District 2), `3` (City Council District 3), `4` (City Council District 4), `5` (City Council District 5), `6` (City Council District 6), `7` (City Council District 7), `8` (City Council District 8), `9` (City Council District 9)

### `nola`

Hourly counts of published calls for service in New Orleans, grouped by police district and call creation time. Unit: calls. One value is an hour. Time stamps are in universal time, local time zone America/Chicago.

Series: `1` (Police District 1), `2` (Police District 2), `3` (Police District 3), `4` (Police District 4), `5` (Police District 5), `6` (Police District 6), `7` (Police District 7), `8` (Police District 8)

### `moco`

Daily police dispatch incidents in Montgomery County, Maryland, grouped by start date and police district. Unit: incidents. One value is a day. Days follow the local calendar, local time zone America/New_York.

Series: `1D` (Police District 1), `2D` (Police District 2), `3D` (Police District 3), `4D` (Police District 4), `5D` (Police District 5), `6D` (Police District 6)

### `nantes`

Hourly bicycle passages recorded by counting loops in Nantes Métropole. Unit: bicycles. One value is an hour. Time stamps are in universal time, local time zone Europe/Paris.

Series: `664` (Bicycle loop at Bonduelle, southbound), `667` (Bicycle loop at Entrée pont Audibert, northbound), `674` (Bicycle loop at Pont Haudaudine, southbound), `677` (Bicycle loop at Pont Willy Brandt, toward Malakoff), `681` (Bicycle loop at Stalingrad, eastbound), `742` (Bicycle loop at Philippot, eastbound), `745` (Bicycle loop at Calvaire, westbound), `785` (Bicycle loop at 50 Otages, southbound), `788` (Bicycle loop at 50 Otages, northbound), `881` (Bicycle loop at Madeleine, southbound), `944` (Bicycle loop at Magellan, eastbound), `947` (Bicycle loop at Bd Malakoff, westbound), `981` (Bicycle loop at Pont Tabarly, northbound), `988` (Bicycle loop at Kennedy, eastbound), `994` (Bicycle loop at Ceineray, eastbound), `997` (Bicycle loop at Van Iseghem, southbound), `1064` (Bicycle loop at Gachet, westbound), `1067` (Bicycle loop at Européens, southbound), `1145` (Bicycle loop at Côte de Saint Sébastien, westbound), `1184` (Bicycle loop at Route de Nantes, northbound)

### `kcmo`

Daily MyKCMO call center issues by opening date and council district in Kansas City, Missouri. Unit: requests. One value is a day. Days follow the local calendar, local time zone America/Chicago.

Series: `1` (City Council District 1), `2` (City Council District 2), `3` (City Council District 3), `4` (City Council District 4), `5` (City Council District 5), `6` (City Council District 6)

### `neso`

Regional forecasts of electricity carbon intensity in Great Britain, in grams of carbon dioxide per kilowatt-hour. Unit: gCO2/kWh. One value is half an hour. Time stamps are in universal time, local time zone Europe/London.

Series: `2` (South Scotland), `3` (North West England), `5` (Yorkshire), `6` (North Wales & Merseyside), `7` (South Wales), `8` (West Midlands), `9` (East Midlands), `10` (East England), `11` (South West England), `12` (South England), `13` (London), `14` (South East England), `15` (England), `16` (Scotland), `17` (Wales)

### `elhub`

Hourly electricity consumption in kilowatt-hours by Norwegian price area and consumption group. Unit: kWh. One value is an hour. Time stamps are in universal time, local time zone Europe/Oslo.

Series: `NO1_cabin` (NO1 cabin), `NO1_household` (NO1 household), `NO1_primary` (NO1 primary), `NO1_secondary` (NO1 secondary), `NO1_tertiary` (NO1 tertiary), `NO2_cabin` (NO2 cabin), `NO2_household` (NO2 household), `NO2_primary` (NO2 primary), `NO2_secondary` (NO2 secondary), `NO2_tertiary` (NO2 tertiary), `NO3_cabin` (NO3 cabin), `NO3_household` (NO3 household), `NO3_secondary` (NO3 secondary), `NO3_tertiary` (NO3 tertiary), `NO4_cabin` (NO4 cabin), `NO4_household` (NO4 household), `NO4_primary` (NO4 primary), `NO4_secondary` (NO4 secondary), `NO4_tertiary` (NO4 tertiary), `NO5_cabin` (NO5 cabin), `NO5_household` (NO5 household), `NO5_primary` (NO5 primary), `NO5_secondary` (NO5 secondary), `NO5_tertiary` (NO5 tertiary)

### `france`

Daily mean of the last diesel price reported by each reporting station in each French department, in euros per litre. Unit: EUR/L. One value is a day. Days follow the local calendar, local time zone Europe/Paris.

Series: `01` (French department 01), `05` (French department 05), `09` (French department 09), `13` (French department 13), `17` (French department 17), `22` (French department 22), `26` (French department 26), `30` (French department 30), `34` (French department 34), `38` (French department 38), `42` (French department 42), `46` (French department 46), `51` (French department 51), `55` (French department 55), `59` (French department 59), `63` (French department 63), `67` (French department 67), `71` (French department 71), `75` (French department 75), `79` (French department 79), `83` (French department 83), `87` (French department 87), `91` (French department 91), `95` (French department 95)

### `fuelwatch`

Daily unleaded petrol prices reported by Western Australian fuel retailers, in cents per litre. Unit: AUD cents/L. One value is a day. Days follow the local calendar, local time zone Australia/Perth.

Series: `6000 PERTH 157 Lord St` (Station at 6000 PERTH 157 Lord St), `6021 BALCATTA 229 Balcatta Rd` (Station at 6021 BALCATTA 229 Balcatta Rd), `6031 BANKSIA GROVE 1001 Joondalup Dr` (Station at 6031 BANKSIA GROVE 1001 Joondalup Dr), `6062 MORLEY 298 Benara Rd` (Station at 6062 MORLEY 298 Benara Rd), `6104 BELMONT 33 Belvidere St` (Station at 6104 BELMONT 33 Belvidere St), `6110 HUNTINGDALE 68 Warton Rd` (Station at 6110 HUNTINGDALE 68 Warton Rd), `6147 LANGFORD 230-234 Nicholson Rd` (Station at 6147 LANGFORD 230-234 Nicholson Rd), `6167 ANKETELL 5 Albina Ave` (Station at 6167 ANKETELL 5 Albina Ave), `6176 KARNUP 2263 Mandurah Rd` (Station at 6176 KARNUP 2263 Mandurah Rd), `6220 HARVEY 77 Uduc Rd` (Station at 6220 HARVEY 77 Uduc Rd), `6239 DONNYBROOK 45 South Western Hwy` (Station at 6239 DONNYBROOK 45 South Western Hwy), `6330 LOWER KING 629 Lower King Rd` (Station at 6330 LOWER KING 629 Lower King Rd), `6450 ESPERANCE 59 Dempster St` (Station at 6450 ESPERANCE 59 Dempster St)

### `usbr`

Daily total release from reservoirs in the western United States, in cubic feet per second. Unit: ft³/s. One value is a day. Days follow the local calendar, local time zone America/Denver.

Series: `912` (TAYLOR PARK RESERVOIR), `915` (CRYSTAL RESERVOIR), `919` (LAKE POWELL), `922` (Lake Mohave), `928` (STARVATION RESERVOIR), `932` (JOES VALLEY RESERVOIR), `944` (MEEKS CABIN RESERVOIR), `953` (DEER CREEK RESERVOIR), `956` (HUNTINGTON NORTH RESERVOIR), `962` (STRAWBERRY RESERVOIR (EXPANDED)), `2002` (RUEDI RESERVOIR), `2688` (PLATORO RESERVOIR), `3607` (TRIAL LAKE), `3866` (SMITH & MOREHOUSE RESERVOIR)

### `uscrn`

Hourly mean air temperature in degrees Celsius at United States Climate Reference Network stations. Unit: degC. One value is an hour. Time stamps are in universal time, local time zone America/New_York.

Series: `1001` (MT Wolf Point 29 ENE), `1008` (AK Fairbanks 11 NE), `1014` (CO Nunn 7 NNE), `1022` (ID Murphy 10 W), `1028` (KY Versailles 3 NNW), `1035` (ME Limestone 4 NNW), `1041` (NH Durham 2 N), `1050` (CA Merced 23 WSW), `1106` (NV Baker 5 W), `1114` (WI Necedah 5 WNW), `1120` (GA Brunswick 23 S), `1129` (AR Batesville 8 WNW), `1142` (MO Chillicothe 22 ENE), `1233` (WA Quinault 4 NE), `1346` (VA Charlottesville 2 SSE), `1446` (SD Aberdeen 35 WNW), `1508` (CA Yosemite Village 12 W), `1532` (NV Denio 52 WSW), `1613` (AZ Williams 35 NNW), `1787` (AK Metlakatla 6 S), `1794` (AK Denali 27 N), `1801` (AK Aleknagik 1 NNE)

### `eredes`

Electricity consumption by voltage level, generation by regime and energy injected into the Portuguese distribution network by technology, in kilowatt-hours per quarter hour. Unit: kWh. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Lisbon.

Series: `injection_cogeracao` (Injection Cogeneration (kWh)), `injection_eolica` (Injection Wind (kWh)), `injection_fotovoltaica` (Injection Photovoltaics (kWh)), `injection_hidrica` (Injection Hydro (kWh)), `injection_outras_tecnologias` (Injection Other Technologies (kWh)), `injection_rede_dist` (Injection Distribution Network (kWh)), `consumption_bt` (Consumption Low Voltage (kWh)), `consumption_mt` (Consumption Medium Voltage (kWh)), `consumption_at` (Consumption High Voltage (kWh)), `consumption_mat` (Consumption Very High Voltage (kWh)), `consumption_total` (Consumption Total (kWh)), `production_dgm` (Production Market (kWh)), `production_total` (Production Total (kWh))

### `jma`

Daily mean air temperature in degrees Celsius at meteorological stations in Japan. Unit: degC. One value is a day. Days follow the local calendar, local time zone Asia/Tokyo.

Series: `11016` (Wakkanai), `14163` (Sapporo), `21323` (Muroran), `31312` (Aomori), `34392` (Sendai), `36127` (Fukushima), `41277` (Utsunomiya), `44132` (Tokyo), `46106` (Yokohama), `50331` (Shizuoka), `52586` (Gifu), `54232` (Niigata), `57066` (Fukui), `61286` (Kyoto), `63518` (Kobe), `66408` (Okayama), `68132` (Matsue), `72086` (Takamatsu), `74182` (Kochi), `82182` (Fukuoka), `85142` (Saga), `87376` (Miyazaki), `92011` (Minami-Daito), `94081` (Ishigakijima Island)

### `imo`

Wind speed in metres per second at automatic weather stations in Iceland, averaged over ten minutes on the hour. Unit: m/s. One value is an hour. Time stamps are in universal time, local time zone Atlantic/Reykjavik.

Series: `1350` (Keflavíkurflugvöllur), `1478` (Reykjavík Geirsnef), `1579` (Mosfellsbær Blikastaðanes), `2050` (Stykkishólmur), `2631` (Flateyri), `2941` (Straumnesviti), `3463` (Möðruvellir), `3797` (Mánárbakki), `5309` (Fagurhólsmýri), `5975` (Kollaleira), `6134` (Önundarhorn), `6472` (Laufbali), `7001` (Fagradals - Hagafell), `31387` (Þrengsli), `31840` (Hraunsmúli), `32250` (Flatey á Breiðafirði), `32635` (Botn í Súgandafirði), `33563` (Hámundarstaðaháls), `34238` (Möðrudalsöræfi II), `36127` (Hvammur)

