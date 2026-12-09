# Data sources and attribution

Licences checked on 2026-12-08 (sources at the end). Any map, figure, report or web page made from this project must
carry the credit lines below. Licences of this repository: code MIT (see LICENSE); maps, polygons and other outputs
made by this project CC BY 4.0, with the credit lines below.

| Data | Used for | Licence | Credit line |
|---|---|---|---|
| Copernicus Sentinel-2 L2A (via AWS Earth Search STAC, collection `sentinel-2-c1-l2a`) | composites, model input, labelling chips | Copernicus Sentinel data licence (free, attribution required) | "Contains modified Copernicus Sentinel data 2022-2025" |
| Dynamic World V1 (Google Earth Engine `GOOGLE/DYNAMICWORLD/V1`) | training labels (tree probability) | CC BY 4.0 | "This dataset is produced for the Dynamic World Project by Google in partnership with National Geographic Society and the World Resources Institute." and "Contains modified Copernicus Sentinel data [2015-present]."; cite Brown et al. 2022, Sci Data 9, 251, doi:10.1038/s41597-022-01307-4 |
| ESA WorldCover 10 m 2021 v200 | label rule, context | CC BY 4.0 | "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium"; cite Zanaga et al. 2022, ESA WorldCover 10 m 2021 v200, doi:10.5281/zenodo.7254221 |
| Hansen / UMD Global Forest Change, GFC-2025-v1.13 | comparison layer (loss year, tree cover 2000) | CC BY 4.0 | "Source: Hansen/UMD/Google/USGS/NASA"; cite Hansen et al. 2013, "High-Resolution Global Maps of 21st-Century Forest Cover Change", Science 342: 850-53, data at https://glad.earthengine.app/view/global-forest-change |
| Global Energy Monitor, Global Coal Mine Tracker | mine coordinates used as place markers in `configs/aois.yaml` | CC BY 4.0 (the tracker data; the GEM wiki has a different, non-commercial licence) | "Global Energy Monitor, Global Coal Mine Tracker" + release used |

Not redistributed:
- Esri World Imagery tiles were only viewed during labelling (live in the labelling page; a few local review sheets
  made during development, never committed or shared). They must not appear in the report, the public site or this
  repo.
- Google Earth Pro was not used.

Credit lines above are copied from the source pages (checked 2026-12-09).

Sources checked:
- [Dynamic World V1, Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1)
- [ESA WorldCover data access](https://esa-worldcover.org/en/data-access), [Zenodo v200 record](https://zenodo.org/records/7254221)
- [Hansen GFC 2025 v1.13, Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/UMD_hansen_global_forest_change_2025_v1_13), [GFC-2025-v1.13 download page](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/download.html)
- [GEM coal mines data catalog](https://api.globalenergymonitor.org/catalog/metadata/coal-mines), [Global Coal Mine Tracker](https://globalenergymonitor.org/projects/global-coal-mine-tracker/)
- [Copernicus Sentinel data licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel)
