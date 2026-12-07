import xarray as xr
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import zarr
import xesmf as xe
import py3dep
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import KDTree
import time

#! NOTE:
# Because this class centers around ODE back integration I have implament a 'boundary system'
# If points returned by the ODE solver lie outside the boundary box defined by the values self.x and self.y
# Then they are removed from the function return (see the function _removeOutofBounds())
# The exception is when a the final point in the ODE back integraion is returned, this function does not have it removed.
# This is simply to make sure the outputs of these functions make sense.

class OdePathTracer:
    # The default bounding box used of the topographical data is of California below:
    # bbox = (-124.4,32.5,-114.1,42.0)
    def __init__(self,weather_path,station_path,bbox = (-124.4,32.5,-114.1,42.0)):
        # Get weather and rave data.
        store = zarr.open_group(weather_path, mode='r')
        available_fires = list(store.group_keys())
        if not available_fires:
            print("No fires found in the Zarr store!")
            exit
        else:
            print(f"Fires available on disk: {available_fires}")
            # MUST use consolidated=False to read the appended stream correctly!
            ds = xr.open_zarr(weather_path, group=available_fires[0], consolidated=False)
            ds.load() 
        self.weaDs = ds

        # Get station PM2.5 data
        station_ds = pd.read_csv(station_path) 
        station_ds['Longitude'] = station_ds['Longitude'] % 360 #converts long from -180-180, to 0-360, which is what everything else is

        aqis_id = station_ds['State Code'].astype('str') + ' ' + station_ds['County Code'].astype('str') + ' ' + station_ds['Site Num'].astype('str') + ' ' + station_ds['POC'].astype('str')
        station_ds['aqis_id'] = aqis_id
        station_ds = station_ds[station_ds["Latitude"] > ds.lat.values.min()][ds.lat.values.max() > station_ds["Latitude"]]
        station_ds = station_ds[station_ds["Longitude"] < ds.lon.values.max()][ds.lon.values.min() < station_ds["Longitude"]]
        station_ds["Date Local"] = pd.to_datetime(station_ds["Date Local"])
        weater_start_date = np.datetime_as_string(self.weaDs.time.values[0])[0:10]
        weater_end_date = np.datetime_as_string(self.weaDs.time.values[-1])[0:10]
        station_ds = station_ds[station_ds["Date Local"] >= weater_start_date] # '2025-08-01'
        station_ds = station_ds[station_ds["Date Local"] <= weater_end_date] # '2025-08-31'
        self.staDf = station_ds.reset_index(drop=True) # Stations within the bounding box
        

        unique_stations_locations = station_ds[['Latitude','Longitude','aqis_id']].drop_duplicates(subset=['Latitude', 'Longitude'])
        unique_stations_locations.reset_index(drop=True, inplace=True)
        self.uniqueStaDf = unique_stations_locations # Unique stations within the bounding box
        x = ds.lon.values.flatten()
        y = ds.lat.values.flatten()
        self.tree = KDTree(np.column_stack((x, y))) # Query tree
        query_points = np.column_stack([
            unique_stations_locations['Longitude'].values,
            unique_stations_locations['Latitude'].values
        ])
        dist, indices = self.tree.query(query_points)
        self.y_idx, self.x_idx = np.unravel_index(indices, ds.lat.shape) # Indices for the stations on the grid for display
        # The above lists in parllel with the list of aqis_id's, if so we can use that fact to work backwards
        self.aqis_id = unique_stations_locations['aqis_id'].values
        # TODO, make these values variable and not fragiliy hard coded
        self.t = np.linspace(0,742,743)
        self.y = np.linspace(0,455*3,456) 
        self.x = np.linspace(0,414*3,415)
        # The u10 and v10 values being multipled by 3.6 is to convert to kilometers be hour.
        # Originally the data is in meters per second, but we want kilometers per hour. Hence the conversion.
        self.u10inter = RegularGridInterpolator((self.t, self.y, self.x), ds.u10.values*3.6,bounds_error=False,fill_value=None)
        self.v10inter = RegularGridInterpolator((self.t, self.y, self.x), ds.v10.values*3.6,bounds_error=False,fill_value=None)
        self.frpinter = RegularGridInterpolator((self.t, self.y, self.x), ds.rave_frp.values,bounds_error=False,fill_value=None)
        self.frpNet = [] # The list of FRP values caught in the 'net' of a particle, is reset after everytime particlePathNet is run
        self.netSize = 3 # In km, the size of the net of a particle as it goes around catching FRP values
        self.maxStep=200
        self.randomMin=-.01
        self.randomMax=.01
        
        # Get topgraphical data
        dem = py3dep.get_dem(bbox, resolution=3000, crs=4326)
        grid_in = { "lon": np.linspace(0, 514, 515),"lat": np.linspace(0, 494, 495)}
        grid_out = {"lon": np.linspace(0, 414, 415),"lat": np.linspace(0, 455, 456)}
        regridder = xe.Regridder(
            grid_in,
            grid_out,
            "bilinear"                       
        )
        self.dem_regridded = regridder(dem.values) # For most plots, dem_regridded[::-1,:] is required to make it display right
        


    # Function used for back integraion.
    # Takes the time stamp of the wind field, and returns the wind information at that time for the given point.
    def _f(self, t, point):
        u = self.u10inter([t,point[0],point[1]])[0]
        v = self.v10inter([t,point[0],point[1]])[0]
        return [u,v]
    
    # Motified version of the above function. Now trys to keep track of FRP found near by as integration goes.
    def _fNet(self, t, point):
        u = self.u10inter([t,point[0],point[1]])[0]
        v = self.v10inter([t,point[0],point[1]])[0]
        print(point)
        Y, X = np.meshgrid(self.y, self.x, indexing="ij")
        distance = np.sqrt((X - point[0])**2 + (Y - point[1])**2)

        y_idx, x_idx = np.where(distance <= self.netSize)
        points = np.column_stack([
            np.full(len(x_idx), t),
            self.x[x_idx],
            self.y[y_idx]
        ])
        nearby_data = self.frpinter(points)

        self.frpNet.append(nearby_data)
        return [u,v]

    # Takes in a list of times assumed to be in the format from the Station data
    # and converts it to the time format used in the weaDS xarray
    def _convertToDSTime(self, times):
        finalTimes = []
        for time in times:
            t = time.replace(" 00:00:00","T")
            finalTimes.append(t + ":00.000000000")
        return finalTimes
    
    # Takes in a station index and a PM2.5 threshold and times all times in which the PM2.5 was above that level
    def detectUnhealthyTimes(self, stationIndex,threshold=55):
        # Threshold is in micrograms per meter cubed, ug/m^3
        # 35 is the normal index for moving into a 'Unhealthy' level of smoke in a region
        # 55 is Unhealthy for everyone, not just sensitive groups
        aqis_id = self.aqis_id[stationIndex]
        station_info = self.staDf[self.staDf["aqis_id"] == aqis_id]
        pmValues = station_info["Sample Measurement"].values
        times = []
        for time, pm in enumerate(pmValues):
            if pm >= threshold:
                times.append(str(station_info.reset_index()["Date Local"][time]) + station_info.reset_index()["Time Local"][time])
        # Here 'times' is the list of time index's for which the smoke levels were 'unhealthy' for this station
        return times

    # Takes in a station index and a PM2.5 threshold and indices of all times in which the PM2.5 was above that level
    # The indices are used in the weaDs xarray
    def getUnhealthyIndices(self, index, threshold=55):
        times = self.detectUnhealthyTimes(index,threshold)
        times = self._convertToDSTime(times)
        indices = []
        for time in times:
            indices.append(np.where(self.weaDs.time.astype(str) == time)[0][0])
        return indices
    
    # Returns the full path a particle ended up traveling
    def fullParticlePath(self, startingPoint=[600,600],hoursBack=100,endingPoint=-1):
        t0 = self.t[endingPoint]
        t_start = t0 - hoursBack
        sol = solve_ivp(
            self._f, 
            t_span=(t0, t_start),
            y0=startingPoint,
            #max_step=self.maxStep,
            )
        points, sizeChange = self._removeOutofBounds(sol.y)
        return points

    # Returns the final point where the particle ended up
    def finalParticlePoint(self, startingPoint=[600,600],hoursBack=100,endingPoint=-1):
        t0 = self.t[endingPoint]
        t_start = t0 - hoursBack
        sol = solve_ivp(
            self._f, 
            t_span=(t0, t_start),
            y0=startingPoint,
            #max_step=self.maxStep,
            )
        return sol.y[:,-1]

    # Returns the cloud of final points were a small preturbed cloud of points originating from one point ended up
    def preturbedCloud(self, numPoints=100,startingPoint=[600,600],hoursBack=100,endingPoint=-1):
        rng = np.random.default_rng(seed=int(time.time()))
        points = []
        for _ in range(numPoints):
            point = startingPoint + rng.uniform(self.randomMin, self.randomMax, size=[2])
            y_final = self.finalParticlePoint(point,hoursBack=hoursBack,endingPoint=endingPoint)
            points.append(y_final)
        return self._removeOutofBounds(points)[0]

    # Returns the group of particle paths taken by a cloud of slighly preturbed points originating from one point
    def preturbedCloudPaths(self, numPoints=100,startingPoint=[600,600],hoursBack=100,endingPoint=-1):
        rng = np.random.default_rng(seed=int(time.time()))
        paths = []
        for _ in range(numPoints):
            point = startingPoint + rng.uniform(self.randomMin, self.randomMax, size=[2])
            y_final = self.fullParticlePath(point,hoursBack=hoursBack,endingPoint=endingPoint)
            paths.append(y_final)
        return paths
    
    # Returns the particle path along with the frp 'caught in the net' of the particle as it moves along
    def particlePathNet(self, netSize, startingPoint=[600,600],hoursBack=100,endingPoint=-1):
        self.netSize = netSize # Set global net size
        t0 = self.t[endingPoint]
        t_start = t0 - hoursBack        
        sol = solve_ivp(
            self._fNet, 
            t_span=(t0, t_start),
            y0=startingPoint,
            #max_step=self.maxStep,
            )

        self.netSize = 3 # Reset global net size
        return sol.y, self.frpNet
    
    # Returns the four bounding bbox points, and the xmax/ymin etc info for the region of influance
    def regionInfluance(self, mode, startingPoint=[600,600],hoursBack=100,endingPoint=-1,numPoints=100):
        points = self.preturbedCloud(numPoints=numPoints,startingPoint=startingPoint,hoursBack=hoursBack,endingPoint=endingPoint)
        points = np.array(points)
        if mode == "std":
            mean = np.mean(points,axis=0)
            std = np.std(points,axis=0)
            return np.array([[mean[0]+std[0],mean[1]+std[1]],[mean[0]-std[0],mean[1]+std[1]],[mean[0]-std[0],mean[1]-std[1]],[mean[0]+std[0],mean[1]-std[1]]]), [mean[0]+std[0],mean[0]-std[0],mean[1]+std[1],mean[1]-std[1]]
        elif mode == "max":
            xmax = points[0].max()
            ymax = points[1].max()
            xmin = points[0].min()
            ymin = points[1].min()
            return np.array([[xmax,ymax],[xmin,ymax],[xmin,ymin],[xmax,ymin]]), [xmax,xmin,ymax,ymin]
        else:
            return "You didnt select a mode"
        
    # You give it the station lat longs, working under the assumtion that you have the station pm2.5 info
    # Gets the frp from the region of influance of a recoridng station.
    def frpInfluanceOnPoint(self,point,regionMode,frpMode,hoursBack=50,numPoints=100,endingPoint=-1):
        bbox,ranges = self.regionInfluance(regionMode,startingPoint=point,hoursBack=hoursBack,numPoints=numPoints,endingPoint=endingPoint)
        X, Y = np.meshgrid(self.x,self.y)
        mask_X = (ranges[1] < X) & (X < ranges[0])
        mask_Y = (ranges[3] < Y) & (Y < ranges[2])
        mask = mask_X & mask_Y
        masked_frp = self.weaDs.where(mask).rave_frp.values
        masked_frp[np.isnan(masked_frp)] = 0
        if frpMode == "sum":
            frp = np.sum(masked_frp,axis=(1,2))
            return frp
        elif frpMode == "mean":
            frp = np.mean(masked_frp,axis=(1,2))
            return frp
        
    # This removes from a array of shape (N x 2), so mainly a list of points
    # It then removes points that lie outside of the boundries of our data box
    def _removeOutofBounds(self, arr):
        arr = np.array(arr)
        beforeSize = arr.shape[0]
        arr = arr[:,arr[0] <= self.x.max()]
        arr = arr[:,arr[1] <= self.y.max()]
        arr = arr[:,arr[0] >= 0]
        arr = arr[:,arr[1] >= 0]
        
        return arr, beforeSize - arr.shape[0]
    
    # This is a internal function used to restruct a array to be more usable.
    def _restructurePaths(self, paths, evalTime):
        allPairs = []
        for points in paths:
            xArray = points[0]
            x = np.linspace(xArray.min(),xArray.max(),len(xArray))
            evalPoints = np.linspace(xArray.min(),xArray.max(),evalTime)
            xnew = np.interp(evalPoints,x,xArray)
            # We interpolate the paths so we have a consistant number of points in each path across all runs.
            yArray = points[1]
            y = np.linspace(yArray.min(),yArray.max(),len(yArray))
            evalPoints = np.linspace(yArray.min(),yArray.max(),evalTime)
            ynew = np.interp(evalPoints,y,yArray)

            pairs = np.column_stack([xnew,ynew])
            allPairs.append(pairs)
            
        combined = np.stack(allPairs, axis=1)
        return combined


    # Starting from a particular starting point we go back 50 hours. For each point in time in our 50 hour range we calcuate
    # cloud paths going back 50 hours as well. We then calcuate a cumlative sum of those paths. Along the paths we 'capture' any FRP fires
    # that come along and add them to the cumlative sum. we then record the final sum. do this for all 50 times.
    # This allows us to see, as we go along, for each timestep, how much pm2.5 might theoretically be arriving at any given time
    def jakeSum(self,t=-1,startingPoint=[600,600],hoursBack=50,numPoints=100):
        finalFRPcumsum = []
        t_range = np.arange(t,-51,-1) 
        counter = 0
        for T in t_range:
            paths = self.preturbedCloudPaths(numPoints=numPoints,startingPoint=startingPoint,hoursBack=hoursBack,endingPoint=T-1)
            # The T-1 is because we want the second to last timestep, because late on we use the T value, and because of array indexing excludes the end value
            # we need to shift this usage of T up one.
            paths = self._restructurePaths(paths,evalTime=hoursBack)
            
            mean = np.mean(paths,axis=1)
            std = np.std(paths,axis=1)
            ranges = np.array([mean[:,0]+std[:,0],mean[:,0]-std[:,0],mean[:,1]+std[:,1],mean[:,1]-std[:,1]]) # bbox ranges from each of the 50 hours we go back
            X, Y = np.meshgrid(self.x,self.y)
            X = np.stack([X] * 50, axis=0)
            Y = np.stack([Y] * 50, axis=0)
            for index, rs in enumerate(ranges.T):
                X[index] = (rs[1] < X[index]) & (X[index] < rs[0])
                Y[index] = (rs[3] < Y[index]) & (Y[index] < rs[2])
            
            X = X.astype(int)
            Y = Y.astype(int)
            mask = X & Y
            frp = self.weaDs.rave_frp.values[T-50:T,:,:]
            frp = np.flip(frp,axis=0) # This flips the axis along the time dim. Before, index 0 in frp was at T_-50, while in the mask, index 0 along dim 0 was T_-1
            results = np.where(mask.astype(bool), frp, 0)
            frpSums = np.sum(results,axis=(1,2))
            cumlativeFrp = np.cumsum(frpSums)
            finalFRPcumsum.append(cumlativeFrp[-1])
            print(f"Times calcuated for: {counter}")
            counter += 1
        print("Done!")
        return finalFRPcumsum

    # Takes in a set of paths, and the time they were released to be back integrated, and how far back the intengration went.
    # Then goes along creates a mask of the area the paths 'intersected' using the mean point and std in the x and y direction
    # for each time step. This info is then cumulatively sumed up and returned
    def pathsFRPCumSum(self, paths,timeBack,t=-1):
        paths = self._restructurePaths(paths,evalTime=timeBack)
        mean = np.mean(paths,axis=1)
        std = np.std(paths,axis=1)
        # These ranges are in the 3* coords
        ranges = np.array([mean[:,0]+std[:,0],mean[:,0]-std[:,0],mean[:,1]+std[:,1],mean[:,1]-std[:,1]])
        X, Y = np.meshgrid(self.x,self.y) # Remember that the x,y are in the 3* range already
        X = np.stack([X] * timeBack, axis=0)
        Y = np.stack([Y] * timeBack, axis=0)
        for index, rs in enumerate(ranges.T):
            X[index] = (rs[1] < X[index]) & (X[index] < rs[0])
            Y[index] = (rs[3] < Y[index]) & (Y[index] < rs[2])
        
        X = X.astype(int)
        Y = Y.astype(int)
        mask = X & Y
        frp = self.weaDs.rave_frp.values[t-timeBack:t,:,:]
        frp = np.flip(frp,axis=0) # This flips the axis along the time dim. Before, index 0 in frp was at T_-50, while in the mask, index 0 along dim 0 was T_-1
        results = np.where(mask.astype(bool), frp, 0)
        frpSums = np.sum(results,axis=(1,2))
        cumlativeFrp = np.cumsum(frpSums)
        return cumlativeFrp

    # Takes in a set of paths, and the time they were released to be back integrated, and how far back the intengration went.
    # Then goes along creates a mask of the area the paths 'intersected' using the mean point and std in the x and y direction
    # for each time step. This info is then cumulatively sumed up and returned
    # Additionally instead of just getting the frp, it records stations that were intersected by these moving bboxs, and returns the boxes themselves.
    def pathsFRPCumSumWithStations(self, paths,timeBack,t=-1):
        paths = self._restructurePaths(paths,evalTime=timeBack)
        allStationsPassed = [] # Index 0 of this list is at T_-1
        mean = np.mean(paths,axis=1)
        std = np.std(paths,axis=1)
        # These ranges are in the 3* coords
        ranges = np.array([mean[:,0]+std[:,0],mean[:,0]-std[:,0],mean[:,1]+std[:,1],mean[:,1]-std[:,1]]) # Index 0 of these is at T_-1
        bboxs = np.array([[mean[:,0]+std[:,0],mean[:,1]+std[:,1]],[mean[:,0]-std[:,0],mean[:,1]+std[:,1]],[mean[:,0]-std[:,0],mean[:,1]-std[:,1]],[mean[:,0]+std[:,0],mean[:,1]-std[:,1]]])
        bboxs = bboxs.transpose(2, 0, 1) 
        
        for box in ranges.T:
            sta_many = []
            for index, sta in enumerate(zip(self.x_idx,self.y_idx)):
                if (box[1] < 3*sta[0]) & (3*sta[0] < box[0]) & (box[3] < 3*sta[1]) & (3*sta[1] < box[2]): #then station in the box
                    sta_many.append(index)
            allStationsPassed.append(sta_many)
        
        X, Y = np.meshgrid(self.x,self.y)
        X = np.stack([X] * timeBack, axis=0)
        Y = np.stack([Y] * timeBack, axis=0)
        for index, rs in enumerate(ranges.T):
            X[index] = (rs[1] < X[index]) & (X[index] < rs[0])
            Y[index] = (rs[3] < Y[index]) & (Y[index] < rs[2])
        
        X = X.astype(int)
        Y = Y.astype(int)
        mask = X & Y
        
        frp = self.weaDs.rave_frp.values[t-timeBack:t,:,:]
        
        frp = np.flip(frp,axis=0) # This flips the axis along the time dim. Before, index 0 in frp was at T_-50, while in the mask, index 0 along dim 0 was T_-1
        results = np.where(mask.astype(bool), frp, 0)
        
        frpSums = np.sum(results,axis=(1,2))
        cumlativeFrp = np.cumsum(frpSums)
        return cumlativeFrp, allStationsPassed, bboxs
            
            
            
            