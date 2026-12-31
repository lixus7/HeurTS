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

### `pvlive`

Estimated solar photovoltaic power generation in megawatts aggregated by PES region in Great Britain. Unit: MW. One value is half an hour. Time stamps are in universal time, local time zone Europe/London.

Series: `10` (UKPN (East)), `11` (WPD (East Midlands)), `12` (UKPN (London)), `13` (SPEN (SP MANWEB)), `14` (WPD (Midlands)), `15` (NPG (Northern Electric)), `16` (ENWL), `17` (SSE), `18` (SPEN (SP Distribution)), `19` (UKPN (South)), `20` (SSE (Southern)), `21` (WPD (South Wales)), `22` (WPD (South West)), `23` (NPG (Yorkshire Electric))

### `smhi_humidity`

Instantaneous relative humidity in percent at Swedish weather stations, observed hourly. Unit: %. One value is an hour. Time stamps are in universal time, local time zone Europe/Stockholm.

Series: `9013` (Alskog), `25080` (Kiruna), `62040` (Helsingborg A), `66110` (Ölands södra udde A), `83420` (Naven A), `96560` (Sala A), `99450` (Söderarm A), `106570` (Åmot A), `114140` (Älvdalen A), `123060` (Dravagen A), `139260` (Järnäsklubb A), `147090` (Åsele A), `161710` (Pite-Rönnskär A), `167710` (Arjeplog A), `173900` (Ylinenjärvi A), `182810` (Saittarova A), `192840` (Karesuando A)

### `swiss_radiation`

Mean global radiation in watts per square metre over the preceding ten minutes at Swiss automatic weather stations. Unit: W/m². One value is ten minutes. Time stamps are in universal time, local time zone Europe/Zurich.

Series: `ABO` (Adelboden), `ARO` (Arosa), `BEZ` (Beznau), `BOL` (Boltigen), `CGI` (Nyon / Changins), `CIM` (Cimetta), `DEM` (Delémont), `EGO` (Egolzwil), `FAH` (Fahy), `GLA` (Glarus), `GRH` (Grimsel Hospiz), `HAI` (Salen-Reutenen), `KLO` (Zürich / Kloten), `LUG` (Lugano), `MOA` (Mosen), `MVE` (Montana), `PAY` (Payerne), `PSI` (Würenlingen / PSI), `RUE` (Rünenberg), `SHA` (Schaffhausen), `SPF` (Schüpfheim), `TIT` (Titlis), `VIO` (Vicosoprano), `ZER` (Zermatt)

### `sepa`

River level in metres at gauging stations in Scotland, reported at quarter-hour intervals. Unit: m. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/London.

Series: `635` (Musselburgh (Esk (Lothian))), `14876` (Liberton (Braid Burn)), `14902` (Lathro (North Queich)), `14922` (Arbroath (Brothock Water)), `14945` (Mill Bank (Lunan Burn)), `14964` (Auchinner (Allt Srath a Ghlinne)), `14983` (Craig Douglas (Yarrow Water)), `15015` (Grantshouse (Eye Water)), `133062` (Balnowlart (Stinchar)), `133086` (Gaidrew (Endrick Water)), `133108` (Luss (Luss Water)), `133131` (Victoria Bridge (Linne nam Beathach)), `133157` (Glenlochar (Dee (Solway))), `133182` (Woodfoot (Annan)), `234174` (Bruachrobie (Brora)), `234217` (Feshie Bridge (Feshie)), `234248` (Invertruim (Spey)), `234289` (New Kelso (Carron (Wester Ross))), `234315` (Spey Dam (Spey)), `327231` (Irvine Waterside (Irvine))

### `aurn`

Hourly fine particulate matter mass concentration in micrograms per cubic metre at UK Automatic Urban and Rural Network stations. Unit: µg/m³. One value is an hour. Time stamps are in universal time, local time zone Europe/London.

Series: `ABD9` (Aberdeen Erroll Park), `BEDC` (Bedworth Collycroft), `BMLD` (Birmingham Ladywood), `BRIW` (Bridgwater A372 Westonzoyland), `CAMK` (Cambridge King's Hedges), `CHLG` (Chesterfield Loundsley Green), `DARF` (Darlington Firthmoor), `EB` (Eastbourne), `GLOT` (Gloucester Tredworth), `HM` (High Muffles), `HUL2` (Hull Freetown), `LEAM` (Leamington Spa), `LN` (Lough Navar), `LVPT` (Liverpool Thirlmere Park), `MKCC` (Milton Keynes Civic Centre), `NPT3` (Newport), `PMTH` (Portsmouth), `ROED` (Rotherham East Dene), `SHDG` (Sheffield Devonshire Green), `SWHO` (Swindon Walcot), `TRAN` (Wirral Tranmere), `WIGS` (Wigston Centre), `YW` (Yarner Wood)

### `ndbc`

Significant wave height in metres at NDBC moored buoys in the Atlantic and Pacific basins, averaged within each UTC hour. Unit: m. One value is an hour. Time stamps are in universal time, local time zone America/Los_Angeles.

Series: `41004` (EDISTO - 41 NM Southeast of Charleston, SC), `41010` (CANAVERAL EAST - 120NM East of Cape Canaveral), `41041` (NORTH EQUATORIAL TWO - 890 NM East of Martinique), `41047` (NE BAHAMAS - 350 NM ENE of Nassau, Bahamas), `42001` (MID GULF - 180 nm South of Southwest Pass, LA), `42035` (GALVESTON,TX -  22 NM East of Galveston, TX), `42056` (Yucatan Basin - 120 NM ESE of Cozumel, MX), `44007` (PORTLAND - 12 NM Southeast of Portland,ME), `44011` (GEORGES BANK 170 NM East of Hyannis, MA), `44020` (NANTUCKET SOUND), `46005` (WEST WASHINGTON - 300NM West of Aberdeen, WA), `46014` (PT ARENA - 19NM North of Point Arena, CA), `46025` (Santa Monica Basin - 33NM WSW of Santa Monica, CA), `46028` (CAPE SAN MARTIN - 55NM West NW of Morro Bay, CA), `46042` (MONTEREY - 27NM WNW of Monterey, CA), `46060` (WEST ORCA BAY - 8NM NW of Hinchinbrook Is., AK), `46069` (SOUTH SANTA ROSA - 14 NM SW of Santa Rosa Island, CA), `46073` (SOUTHEAST BERING SEA - 205 NM WNW of Dutch Harbor, AK), `46077` (SHELIKOF STRAIT, AK), `46083` (FAIRWEATHER GROUND - 105 NM West  of Juneau, AK), `46088` (NEW DUNGENESS - 17 NM NE of Port Angeles, WA), `51002` (SOUTHWEST HAWAII - 215NM SSW of Hilo, HI), `51101` (NORTHWESTERN HAWAII TWO - 186 NM NW of Kauai Is., HI)

### `ieso`

Hourly electricity demand in megawatts by electrical zone in Ontario, Canada. Unit: MW. One value is an hour. Time stamps are in universal time, local time zone America/Toronto.

Series: `Bruce` (Bruce zone), `East` (East zone), `Essa` (Essa zone), `Niagara` (Niagara zone), `Northeast` (Northeast zone), `Northwest` (Northwest zone), `Ottawa` (Ottawa zone), `Southwest` (Southwest zone), `Toronto` (Toronto zone), `West` (West zone)

### `bafu`

Hourly mean discharge in cubic metres per second at gauging stations of the Swiss hydrological monitoring network. Unit: m³/s. One value is an hour. Time stamps are in universal time, local time zone Europe/Zurich.

Series: `2034` (Broye – Payerne, Caserne d'aviation), `2070` (Emme – Emmenmatt, nur Hauptstation), `2110` (Reuss – Mühlau, Hünenberg), `2132` (Töss – Neftenbach), `2156` (Werkkanal – Gerlafingen), `2181` (Thur – Halden), `2262` (Berninabach – Pontresina), `2290` (Areuse – St-Sulpice), `2321` (Cassarate – Pregassona), `2355` (Landwasser – Davos, Frauenkirch), `2416` (Aabach – Hitzkirch, Richensee), `2437` (Parimbot – Ecublens, Eschiens), `2471` (Murg – Murgenthal, Walliswil), `2487` (Kleine Emme – Werthenstein, Chappelboden), `2500` (Worble – Ittigen), `2613` (Rhein – Weil, Palmrainbrücke), `2632` (Obertorer Mühlbach – Chur, Aquädukt), `2650` (Untertorer Mühlbach – Chur, Kantonsschule)

### `opw`

Water levels in metres at Irish hydrometric stations, with finer observations averaged within each quarter hour. Unit: m. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Dublin.

Series: `01041` (Sandy Mills), `07006` (Fyanstown), `09369` (Anglesea Road), `13072` (Sigginstown), `14125` (Prusselstown), `16005` (Aughnagross), `16156` (Templemore), `18106` (Fermoy Br U/S), `19057` (Glen Park), `19114` (Carrigrohane Bridge), `20020` (Skibbereen), `23044` (Lisloose), `24011` (Deel Br), `25014` (Millbrook), `25308` (Waterpark Br), `26022` (Kilmore), `26351` (Derryholmes u/s), `27003` (Corrofin (Fergus)), `29009` (Russaun), `30061` (Wolfe Tone Br), `34005` (Scarrownageeragh), `34121` (Crossmolina Weir D/S), `36018` (Ashfield), `40060` (Malin Head)

### `norway`

Hourly counts of motor vehicles passing traffic registration points on public roads in Norway. Unit: vehicles. One value is an hour. Time stamps are in universal time, local time zone Europe/Oslo.

Series: `00000V1702725` (Skibåsen), `02152V319799` (Dirdal), `05332V2822707` (Økelsrudkrysset), `09194V804833` (Nygårdstunnelen - Bergen sentrum), `12644V1060112` (Venabygd (Fv. 27)), `16849V805748` (Natland bomstasjon), `20697V805009` (Nøstet - Puddefjordbroen), `24919V1060630` (Hjerkinn sør), `29329V971502` (Berger nord), `34134V121790` (Sletebakken), `39282V444350` (Bråteveien), `44161V2411262` (Hundtorptunnelen), `49611V249530` (Silset), `54588V625325` (Filipstad østgående rampe), `59306V121493` (Odderheia), `63940V1201937` (Volla nord), `68392V2574613` (Åsamyrene sør), `73168V705238` (Elvål sør), `77722V249572` (Soggemoen), `83138V2179870` (Digernes arm Sjøholt-Digernes), `88184V2303031` (Solasplitten SV rampe), `92375V704717` (Kvisler nord), `96409V1175856` (Gravningen), `99999V444329` (Strandveien)

### `brussels`

Counts of cyclists at automatic counters in the Brussels-Capital Region for each quarter hour. Unit: cyclists. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Brussels.

Series: `CAT17` (Quai de Veeweyde 11 - 1070 Anderlecht), `CB02411` (Chaussée de Vilvorde - 1020 Bruxelles), `CB1101` (Avenue des Arts 26 - 1000 Bruxelles), `CB1142` (Rue de la Loi 130 - 1000 Bruxelles), `CB1599` (Avenue Franklin Rooseveltlaan 48 - 1000 Bruxelles), `CB1699` (Avenue Franklin Roosevelt 19 - 1000 Bruxelles), `CB2105` (Boulevard Poincaré 75 - 1070 Anderlecht), `CEE016` (Avenue Général Jacques 210 - 1050 Ixelles), `CEK049` (Boulevard Général Jacques (VUB) - 1050 Ixelles), `CEK18` (Avenue de Tervueren 28 - 1040 Etterbeek), `CEK31` (Avenue des Nerviens 135 - 1040 Etterbeek), `CEV011` (Avenue Léopold III / Avenue des Loisirs - 1140 Evere), `CJE181` (Avenue de l'Exposition - 1090 Jette), `CJM90` (Quai des Charbonnages 8 - 1080 Molenbeek-Saint-Jean), `CLW239` (Boulevard de la Woluwe 34 - 1200 Woluwe-Saint-Lambert), `COM205` (Boulevard du Souverain 213 - 1160 Auderghem), `CVT387` (rue de Hal 164 - 1190 Forest)

### `seattle`

Daily counts of Seattle Fire Department emergency dispatches by ZIP code area, based on call time. Unit: dispatches. One value is a day. Days follow the local calendar, local time zone America/Los_Angeles.

Series: `17916` (Seattle ZIP code area (region ID 17916)), `18081` (Seattle ZIP code area (region ID 18081)), `18376` (Seattle ZIP code area (region ID 18376)), `18377` (Seattle ZIP code area (region ID 18377)), `18379` (Seattle ZIP code area (region ID 18379)), `18385` (Seattle ZIP code area (region ID 18385)), `18386` (Seattle ZIP code area (region ID 18386)), `18388` (Seattle ZIP code area (region ID 18388)), `18789` (Seattle ZIP code area (region ID 18789)), `18792` (Seattle ZIP code area (region ID 18792)), `18798` (Seattle ZIP code area (region ID 18798)), `18800` (Seattle ZIP code area (region ID 18800)), `19575` (Seattle ZIP code area (region ID 19575)), `19578` (Seattle ZIP code area (region ID 19578)), `19579` (Seattle ZIP code area (region ID 19579)), `19582` (Seattle ZIP code area (region ID 19582)), `19584` (Seattle ZIP code area (region ID 19584))

### `sf`

Daily counts of municipal service requests in San Francisco by supervisor district and request date. Unit: cases. One value is a day. Days follow the local calendar, local time zone America/Los_Angeles.

Series: `1` (Supervisor District 1), `2` (Supervisor District 2), `3` (Supervisor District 3), `4` (Supervisor District 4), `5` (Supervisor District 5), `6` (Supervisor District 6), `7` (Supervisor District 7), `8` (Supervisor District 8), `9` (Supervisor District 9), `10` (Supervisor District 10), `11` (Supervisor District 11)

### `zurich`

Hourly counts of pedestrians recorded by laser scanners along Bahnhofstrasse in Zurich, by measurement area and zone. Unit: pedestrians. One value is an hour. Time stamps are in universal time, local time zone Europe/Zurich.

Series: `329_1` (Bahnhofstrasse (Central), zone 1), `329_2` (Bahnhofstrasse (Central), zone 2), `329_3` (Bahnhofstrasse (Central), zone 3), `330_1` (Bahnhofstrasse (South), zone 1), `330_2` (Bahnhofstrasse (South), zone 2), `330_3` (Bahnhofstrasse (South), zone 3), `331_1` (Bahnhofstrasse (North), zone 1), `331_2` (Bahnhofstrasse (North), zone 2), `331_3` (Bahnhofstrasse (North), zone 3)

### `montreal`

Bicycle passages recorded at Eco-Counter sites in Montréal, aggregated by quarter hour. Unit: bicycle passages. One value is a quarter of an hour. Time stamps are in universal time, local time zone America/Toronto.

Series: `100001753` (Notre-Dame), `100003042` (Parc / Duluth), `100011747` (St-Antoine), `100012217` (Rachel / HôteldeVille), `100047030` (Viger / St-Urbain), `100052602` (Pt Le Gardeur), `100052606` (Bennett / Ontario), `100060992` (Av Lansdowne), `300014996` (REV St-Denis/Rachel southbound), `300020816` (REV St Denis/Castelnau SB), `300028650` (Villeray), `300041457` (de la Commune/King), `300061935` (Henri-Bourassa / Tanguay)

### `calgary`

Daily counts of public service requests submitted in Calgary, grouped by the ward containing the request location. Unit: service requests. One value is a day. Days follow the local calendar, local time zone America/Edmonton.

Series: `1` (Calgary ward (region ID 1)), `10` (Calgary ward (region ID 10)), `11` (Calgary ward (region ID 11)), `12` (Calgary ward (region ID 12)), `13` (Calgary ward (region ID 13)), `14` (Calgary ward (region ID 14)), `2` (Calgary ward (region ID 2)), `3` (Calgary ward (region ID 3)), `4` (Calgary ward (region ID 4)), `5` (Calgary ward (region ID 5)), `6` (Calgary ward (region ID 6)), `7` (Calgary ward (region ID 7)), `8` (Calgary ward (region ID 8)), `9` (Calgary ward (region ID 9))

### `vancouver`

Daily counts of customer service requests received by the City of Vancouver contact centre, grouped by local area and opening date. Unit: service requests. One value is a day. Days follow the local calendar, local time zone America/Vancouver.

Series: `Arbutus Ridge`, `Downtown`, `Dunbar-Southlands`, `Fairview`, `Grandview-Woodland`, `Hastings-Sunrise`, `Kensington-Cedar Cottage`, `Kerrisdale`, `Killarney`, `Kitsilano`, `Marpole`, `Mount Pleasant`, `Oakridge`, `Renfrew-Collingwood`, `Riley Park`, `Shaughnessy`, `South Cambie`, `Strathcona`, `Sunset`, `Victoria-Fraserview`, `West End`, `West Point Grey`

### `edmonton`

Daily counts of service request tickets created in Edmonton, grouped by electoral ward. Unit: service requests. One value is a day. Days follow the local calendar, local time zone America/Edmonton.

Series: `Anirniq` (Anirniq ward), `Dene` (Dene ward), `Ipiihkoohkanipiaohtsi` (Ipiihkoohkanipiaohtsi ward), `Karhiio` (Karhiio ward), `Métis` (Métis ward), `Nakota Isga` (Nakota Isga ward), `O-day'min` (O-day'min ward), `Sspomitapi` (Sspomitapi ward), `papastew` (papastew ward), `pihêsiwin` (pihêsiwin ward), `sipiwiyiniwak` (sipiwiyiniwak ward), `tastawiyiniwak` (tastawiyiniwak ward)

### `npm`

Daily download counts for individual packages in the public npm registry, grouped by UTC date. Unit: downloads. One value is a day. Days follow the local calendar, local time zone Etc/UTC.

Series: `axios`, `chalk`, `commander`, `debug`, `dotenv`, `eslint`, `express`, `glob`, `jest`, `lodash`, `moment`, `next`, `prettier`, `react`, `react-dom`, `rollup`, `semver`, `tslib`, `typescript`, `uuid`, `vite`, `vue`, `webpack`, `yargs`

### `geonet`

Earthquakes in the GeoNet catalogue for the New Zealand region, counted by latitude band and local date of origin. Unit: earthquakes. One value is a day. Days follow the local calendar, local time zone Pacific/Auckland.

Series: `S30_37` (New Zealand region, 30 to 37 degrees south), `S37_38` (New Zealand region, 37 to 38 degrees south), `S38_39` (New Zealand region, 38 to 39 degrees south), `S39_40` (New Zealand region, 39 to 40 degrees south), `S40_41` (New Zealand region, 40 to 41 degrees south), `S41_42` (New Zealand region, 41 to 42 degrees south), `S43_49` (New Zealand region, 43 to 49 degrees south)

### `bfs`

Daily mean ambient gamma dose rates at monitoring stations in Germany, in microsieverts per hour. Unit: µSv/h. One value is a day. Days follow the local calendar, local time zone Europe/Berlin.

Series: `010010001` (Flensburg), `031520122` (Göttingen DWD), `032550232` (Neuhaus - Holzminden), `033580231` (Wietzendorf), `034580141` (Wildeshausen), `053660281` (Mechernich), `057660200` (Detmold), `064390082` (Idstein OT Kröftel), `071372091` (Kaltenengers), `082151060` (Waghäusel OT Wiesental), `083171510` (Neuried OT Altenheim), `084360051` (Altshausen), `091871742` (Söchtenau), `092791371` (Wallersdorf), `095721191` (Bubenreuth), `097711301` (Ottmaring), `120600081` (Altenhof), `120702361` (Lanz OT Ferbitz), `130570961` (Zingst), `142803101` (Radebeul), `153550331` (Klein Wanzleben), `160770361` (Nobitz)

### `gfz`

Planetary geomagnetic activity indices from GFZ. Daily indices are used as published and subdaily indices are averaged over each UTC day. Unit: index units. One value is a day. Days follow the local calendar, local time zone Etc/UTC.

Series: `Ap` (Daily Ap geomagnetic index), `Cp` (Daily Cp geomagnetic index), `C9` (Daily C9 geomagnetic index), `Kp` (Daily mean of Kp geomagnetic index), `Hp30` (Daily mean of Hp30 geomagnetic index), `Hp60` (Daily mean of Hp60 geomagnetic index), `ap30` (Daily mean of ap30 geomagnetic index), `ap60` (Daily mean of ap60 geomagnetic index)

### `mta`

Daily estimates of ridership and vehicle traffic by mode and entry area in the New York metropolitan region. Unit: riders or vehicles. One value is a day. Days follow the local calendar, local time zone America/New_York.

Series: `AAR` (Access-A-Ride), `BT` (Bridges and Tunnels), `Bus` (Buses), `CBD Entries` (Central Business District entries), `CRZ Entries` (Congestion Relief Zone entries), `LIRR` (Long Island Rail Road), `MNR` (Metro-North Railroad), `SIR` (Staten Island Railway), `Subway`

### `swiss_temperature`

Air temperature in degrees Celsius at automatic SwissMetNet weather stations in Switzerland. Each reading is the current value at the observation time. Unit: °C. One value is ten minutes. Time stamps are in universal time, local time zone Europe/Zurich.

Series: `ABO` (Adelboden), `ARO` (Arosa), `BIA` (Biasca), `BOL` (Boltigen), `CDM` (Col des Mosses), `CHU` (Chur), `CRM` (Cressier), `EGH` (Eggishorn), `FAH` (Fahy), `GIH` (Giswil), `GRE` (Grenchen), `HAI` (Salen-Reutenen), `KOP` (Koppigen), `LUZ` (Luzern), `MOA` (Mosen), `MVE` (Montana), `PAY` (Payerne), `PSI` (Würenlingen / PSI), `RUE` (Rünenberg), `SCU` (Scuol), `SPF` (Schüpfheim), `THU` (Thun), `VIO` (Vicosoprano), `ZER` (Zermatt)

### `nyc`

New York City service requests directed to agencies, counted by community board and local creation date. Unit: service requests. One value is a day. Days follow the local calendar, local time zone America/New_York.

Series: `101` (Manhattan Community District 1), `104` (Manhattan Community District 4), `106` (Manhattan Community District 6), `109` (Manhattan Community District 9), `111` (Manhattan Community District 11), `202` (Bronx Community District 2), `204` (Bronx Community District 4), `207` (Bronx Community District 7), `209` (Bronx Community District 9), `212` (Bronx Community District 12), `302` (Brooklyn Community District 2), `305` (Brooklyn Community District 5), `307` (Brooklyn Community District 7), `310` (Brooklyn Community District 10), `312` (Brooklyn Community District 12), `315` (Brooklyn Community District 15), `317` (Brooklyn Community District 17), `402` (Queens Community District 2), `404` (Queens Community District 4), `407` (Queens Community District 7), `409` (Queens Community District 9), `412` (Queens Community District 12), `414` (Queens Community District 14), `503` (Staten Island Community District 3)

### `elia`

Measured and upscaled photovoltaic generation on the Belgian grid by province and in Brussels. Power is reported in megawatts. Unit: MW. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Brussels.

Series: `Antwerpen` (Antwerp), `Brussel` (Brussels), `OostVlaanderen` (East Flanders), `VlaamsBrabant` (Flemish Brabant), `Hainaut`, `Liege`, `Limburg`, `Luxembourg`, `Namur`, `BrabantWallon` (Walloon Brabant), `WestVlaanderen` (West Flanders)

### `smhi_flow`

Water discharge in cubic metres per second at Swedish hydrological monitoring stations. Timestamps mark the start of each interval. Unit: m³/s. One value is a quarter of an hour. Time stamps are in universal time, local time zone Europe/Stockholm.

Series: `4` (Junosuando), `1236` (Sundstorp), `2128` (Heåkra), `2218` (Berg), `2358` (Tärendö 2), `2399` (Oppli), `2598` (Skangselforsen), `2767` (Storvågen)

