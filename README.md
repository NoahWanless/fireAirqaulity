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

### Set up and goal

The goal with the ODE backtracker is to understand how the wind flow field may affect, move smoke particles, and can we determine where a locations low air quality originated from. To achieve this I create a module called `OdePathTracer.py` which contains all the functionality for it. The package I used was scipy's `solve_ivp` package which allows for ODE backintegration. This process involes taking a flow field, which changes through time, and tracing the path a particle may have taken through it. Usually this requires a flow field function, which we do not have, but we do have explict flow fields for each time step at regular intervals which we can interpolate to gain all the nessaray flow information.

Below is the function we used, it takes the current particle point, along with the time, and uses the interpolated flow fields to get our 'moved particle'. This serves as our flow function which we are back integrating.

```
def _f(self, t, point):
    u = self.u10inter([t,point[0],point[1]])[0]
    v = self.v10inter([t,point[0],point[1]])[0]
    return [u,v]
```

This allows us to trace out paths which a smoke particle may have taken. Using these paths as the base, I did various forms of analysis and investagation outlined below.

### Analysis

For a more indepth understanding I suggest looking through the various demo notebooks as these will provide more information as to the inner workings of my processes. However, here is a high level overview of the highlights of what I did. There is of course more, but this is the most prominent. 

<div align="center">

| Analysis | Image |
| :--- | :---: | 
| Particle Path tracing | <img src="./exampleimages/output2.png" alt="Image not loading" width="400" /> |
| Point cloud clustering of particle location after set travel time. | <img src="./exampleimages/output.png" alt="Image not loading" width="400" />  |
| Plot of amount of theoretical particulate matter reaching a station over time| <img src="./exampleimages/output3.png" alt="Image not loading" width="400" /> |
| Particle accumalation over travel time | <img src="./exampleimages/output4.png" alt="Image not loading" width="400" /> |

</div>

Again, go explore the demo notebooks for more!

The primary findings from this analysis was it seems air quality, at the least when considering recording stations, is primarily influanced by extremely local fires. As can be seen throught my analysis, a recording station reporting a spikage in PM2.5 very rarely is assoicated with a tracable fire in the larger vicinity or some sort of large, traceable smoke plumage that theoretically should be moving with the wind. This conclusion however may just as much be a product of inadequate methods then anything. For example limiting ourselves to using only recording stations means that smoke plumage needs to pass over a very precise space for it to register. This I believe is the main limitation. Using PM2.5 information across our entire region would potentially lead to more clear results and conculsions.



# Collective FRP prediction

### Set up and goal

This portion of the project was the initial vision. Can we easily encode nearby fire information into a single metric to allow for easy prediction of air quality. This metric, which I have called the Collective FRP of a fire is taken and adapted from the following paper:

https://www.cambridge.org/core/journals/environmental-data-science/article/simulating-the-air-quality-impact-of-prescribed-fires-using-graph-neural-networkbased-pm25-forecasts/A93DD21899CA00208E0DE3F3B0C4DC3C

In it they discribe a similar metric which I have taken and used. Below is the formula for it. 
$$
\sum_{i=1}^{n} \frac{F_{i}|V_{i}|cos(|\alpha_{i}|)}{4\pi R_{i}^2}
$$

$n$ Is the number of fires within some radius of the recording station. \
$F_{i}$ Is the FRP of fire $i$. \
$R_{i}$ Is the distance of fire $i$ to the station in quetion. \
$V_{i}$ Is the magnitude of the wind speed at the location of the fire $i$. \
$\alpha_{i}$ Is the relative angle between the wind vector and the vector between the fire to recording station defined with the following formula.

$$
\alpha_{i} = \cos^{-1}(\frac{w * d}{\lVert w \rVert \lVert d \rVert})
$$

$w$ Is the wind vector, and $d$ is the vector between the recording station and the fire, rooted at the fire.

The relative angle then gives a measure by how much the wind at the fire is blowing in the direction of the recording station. The smaller the angle, the more likely the smoke from that fire is to move towards the recording station.


This value is calcuated for all stations for all timesteps in a effort to give a notion of how much particle matter might be heading towards that station. A fundamental problem with this method is it fails to take into account travel time. A station may report a high collective FRP, only for that theoretical smoke plume to arrive hours or days later causing a inherit offset. The other fundamental flaw with this method is it fails to take into account the inherit complexities of wind flow. However this was the intial hope. To see if using a simple method we could capture the required information

### Implementation




