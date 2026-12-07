# Air Quality based on nearby Fire's
This is the repo for the research work I (Noah Wanless) conducted during the 2026 spring - 2026 Fall semesters at University of Montana in collaboration with Jacob Downs. The primary goal of this research was to understand how near by fires affect air quality via smoke pollution and whether it is possible to use a simplistic model to predict air quality impact based on weather and near by fires.

I was unsuccessful in finding a simplistic model which could accurately predict air quality impact based on weather and nearby fires. However I was able to create a smoke travel system based on ODE back tracking methods to understand how smoke moves and travels. This system does not make predictions, but acts as a visualization aid, and potential investigative tool to help understand how smoke in the past may have affected air quality in the present.

# DATA

### PM2.5

The PM2.5 recording station data was collected from the following website:

https://aqs.epa.gov/aqsweb/airdata/download_files.html

More specifically the PM2.5 FRM/FEM Mass (88101) hourly particle matter datasets. Many years are available. I used the 2025 dataset. The units its in is ug/m^3 under the 'Sample Measurement' variable. This provided hourly PM2.5 measurements for each station throughout a calendar year for the entire US.

### Weather and FRP

The 'fire' information I used is based on a metric called FRP, or Fire Radiative Power. This is a measure of the energy output of a fire. Hourly FRP data for a specific grid, each containing a FRP value for that geographic cell and hour along with weather information was take using code from the following repo:

https://github.com/Chigiriq/labfetch

It provides a data pipeline for downloading and regridding HRRR weather data with RAVE FRP data together.
One simply provides the bounding box and the time frame which you wish to use.
The bounding box I used (but you are not limited to using) is for California: 
`--bbox "32.5,42.0,-124.4,-114.1"` 
following Chigiriq's format for the bounding box.

### Topological data

While not used save for visualizations, topological data for California was found using the package `py3dep` and is regridded to match the grid size of our other data.

# ODE 

# Collective FRP prediction

This portion of the project was the initial vision. Can we easily encode nearby fire information into a single metric to allow for easy prediction of air quality. This metric, which I have called the Collective FRP of a fire is taken and adapted from the following paper:

https://www.cambridge.org/core/journals/environmental-data-science/article/simulating-the-air-quality-impact-of-prescribed-fires-using-graph-neural-networkbased-pm25-forecasts/A93DD21899CA00208E0DE3F3B0C4DC3C

In it they discribe a similar metric which i have taken and adapted slightly for my purposes. Below is the formula for it.
This sentence uses `$` delimiters to show math inline: $\sqrt{3x-1}+(1+x)^2$


