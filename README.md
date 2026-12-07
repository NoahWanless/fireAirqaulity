# Air Quality based on near by Fire Research work


This is all of my work on this research




Files within this project:


/archive:
A backup of old code and programs that i am keeping for storage and backup purposes

collect_frp.py
A script that goes through all stages and timesteps and acumulates the nearby fires fire radiative power to gain a metric of how they may be affecting the air quality of a particalur location



https://aqs.epa.gov/aqsweb/airdata/download_files.html
pm2.5 dataset gotten from here ^
more specfically the PM2.5 FRM/FEM Mass (88101) hourly partuclar matter datasets
the units its in is ug/m^3 so we can use 35 as the threshold for a 'smoky day'

conda install -c conda-forge mkl=2024.0.0
had to run the above command to get pytorch to work because of where symbol things being removed in latet mkl versions that pytorch needs

make the data difference between the current and last timestep, mabye, but currently its difference between the yearly avg and other thing






--bbox "32.5,42.0,-124.4,-114.1"
above is the bounding box that was used by alex's code to get it working

(-124.4,32.5,-114.1,42.0)

California bounding box:
Minimum Longitude (xmin)	-124.409591°
Minimum Latitude (ymin)	32.534156°	
Maximum Longitude (xmax)	-114.131211°
Maximum Latitude (ymax)	42.009518°



(minx, miny, maxx, maxy)
(-124.4,32.5,-114.1,42.0)


35 ug/m^3 is the metric we will use for 'unhealthy'