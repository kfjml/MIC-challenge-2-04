import numpy as np

def _clip(poly,axis,bound,keep_less):
    out=[]
    if len(poly)==0:return np.empty((0,2))
    previous=poly[-1];previous_inside=(previous[axis]<=bound) if keep_less else (previous[axis]>=bound)
    for current in poly:
        inside=(current[axis]<=bound) if keep_less else (current[axis]>=bound)
        if inside!=previous_inside:
            fraction=(bound-previous[axis])/(current[axis]-previous[axis])
            out.append(previous+fraction*(current-previous))
        if inside:out.append(current)
        previous=current;previous_inside=inside
    return np.asarray(out).reshape(-1,2)

def _area(poly):
    if len(poly)<3:return 0.
    p=poly-poly[0];q=np.roll(p,-1,axis=0)
    return .5*abs(float(np.sum(p[:,0]*q[:,1]-p[:,1]*q[:,0])))

def polygon_pixel_centroid(vertices):
    poly=np.asarray(vertices,float)
    if poly.ndim!=2 or poly.shape[1]!=2 or len(poly)<3 or not np.all(np.isfinite(poly)):
        raise ValueError('finite ordered convex polygon required')
    edges=np.roll(poly,-1,axis=0)-poly;turns=edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
    if np.any(turns>1e-12) and np.any(turns< -1e-12):raise ValueError('polygon must be convex and ordered')
    area=_area(poly)
    if area<=0:raise ValueError('positive polygon area required')
    result=[]
    for axis in range(2):
        low=int(np.floor(poly[:,axis].min()));high=int(np.floor(poly[:,axis].max()))
        if high-low>100000:raise ValueError('polygon span too large')
        total=0.;mass=0.
        for k in range(low,high+1):
            part=_clip(_clip(poly,axis,k,False),axis,k+1,True);a=_area(part)
            total+=a*(k+.5);mass+=a
        if not np.isclose(mass,area,rtol=1e-10,atol=1e-12):raise ValueError('polygon mass conservation failed')
        result.append(total/area)
    return np.asarray(result)

def affine_cell_pixel_shift(center,jacobian,half_width):
    center=np.asarray(center,float);A=np.asarray(jacobian,float)
    if center.shape!=(2,) or A.shape!=(2,2) or not np.isfinite(half_width) or half_width<=0:
        raise ValueError('valid affine square required')
    vertices=center+half_width*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])@A.T
    return polygon_pixel_centroid(vertices)-center
