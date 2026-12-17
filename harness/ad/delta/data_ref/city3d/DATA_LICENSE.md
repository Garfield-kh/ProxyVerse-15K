# data_ref/city3d: reference-city data of the template builders

Read by `code/blockout_gold/gold_v2_bld/v3/fp1/fp2_build_r10.py` (`features_all.csv` = building-depth KNN prior,
`stats.json` = city-type depth priors) and `fp1/nusc_xf.py` (`nusc_osm/<map>/*_mapframe.geojson`, nuScenes maps). The
scene-building template tool (`tmpl cand fp2 / fp3 / fp4`) needs them; without them those candidates fail.

## Maps and derived tables

© OpenStreetMap contributors, Overture Maps Foundation. These extracts and the modified map database are distributed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). This includes the Buildings, Transportation and Base data used here. The database may be used commercially under the license. Keep attribution and comply with the share-alike obligations for publicly used derivative databases.

See [Overture attributions by theme](https://docs.overturemaps.org/attribution/) and [OpenStreetMap copyright](https://www.openstreetmap.org/copyright). Building sources include [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints) under ODbL, [Google Open Buildings](https://sites.research.google/open-buildings/) and [Esri Community Maps contributors](https://communitymaps.arcgis.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The release and bounds are in each map's meta.json. Changes include clipping, coordinate conversion, joining heights and deriving features and statistical summaries.

## Singapore building heights

Records marked `OpenStreetMap+hdb3d_height` incorporate height information from [HDB3D](https://github.com/ualsg/hdb3d-data). Credit to NUS Urban Analytics Lab, HDB Singapore, OpenStreetMap contributors and OneMap. See the [original MIT notice](LICENSE-HDB3D.txt) and upstream source terms.

## Dataset use

Map-frame coordinates use origins and sizes from the nuScenes devkit. When using these maps with [nuScenes](https://www.nuscenes.org/), follow the applicable dataset terms. Dataset restrictions are separate from the licenses on the maps and code.
