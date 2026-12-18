"""Simple RGB green blob detector. No world-state/target-location access."""
import json
from pathlib import Path
import numpy as np


class GreenLightDetector:
    def __init__(self, path=Path(__file__).with_suffix('.json')):
        self.config=json.loads(Path(path).read_text(encoding='utf-8'))
        c=self.config
        if type(c['enabled']) is not bool:raise ValueError('enabled must be boolean')
        for key in ('green_min','green_excess_min','green_ratio_min','area_min_px','area_max_fraction','aspect_max','fill_min'):
            if not np.isfinite(c[key]) or c[key]<0:raise ValueError(f'invalid {key}')
        if not 0<c['area_max_fraction']<=1 or not 0<c['fill_min']<=1 or c['aspect_max']<1 or c['area_min_px']<1:
            raise ValueError('invalid blob shape thresholds')

    def detect(self,rgb):
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError('expected HxWx3 uint8 RGB')
        c=self.config
        missing={'detected':False,'center_px':None,'bbox_xyxy':None,'area_px':0,'radius_px':None}
        if not c['enabled']:return missing
        f=rgb.astype(np.int16);r,g,b=f[:,:,0],f[:,:,1],f[:,:,2]
        other=np.maximum(r,b)
        mask=(g>=c['green_min']) & (g-other>=c['green_excess_min']) & (g>=c['green_ratio_min']*other)
        # Flood-fill only green pixels; 8-connectivity retains tiny distant lights.
        h,w=mask.shape;seen=np.zeros_like(mask);candidates=[]
        for y,x in zip(*np.nonzero(mask)):
            if seen[y,x]:continue
            seen[y,x]=True;stack=[(int(y),int(x))];points=[]
            while stack:
                yy,xx=stack.pop();points.append((yy,xx))
                for ny in range(max(0,yy-1),min(h,yy+2)):
                    for nx in range(max(0,xx-1),min(w,xx+2)):
                        if mask[ny,nx] and not seen[ny,nx]:
                            seen[ny,nx]=True;stack.append((ny,nx))
            if not c['area_min_px']<=len(points)<=h*w*c['area_max_fraction']:continue
            p=np.asarray(points);lo=p.min(axis=0);hi=p.max(axis=0);bh,bw=hi-lo+1
            if max(bh,bw)/min(bh,bw)>c['aspect_max'] or len(p)/(bh*bw)<c['fill_min']:continue
            candidates.append((len(p),p,lo,hi))
        if not candidates:return missing
        area,p,lo,hi=max(candidates,key=lambda item:item[0])
        return dict(detected=True,center_px=p.mean(axis=0)[::-1].tolist(),
                    bbox_xyxy=[int(lo[1]),int(lo[0]),int(hi[1]),int(hi[0])],
                    area_px=area,radius_px=float(np.sqrt(area/np.pi)),
                    shape_reliable=bool(area>=9))


def annotate(rgb,result):
    image=rgb.copy()
    if not result['detected']:return image
    h,w=image.shape[:2];x0,y0,x1,y1=result['bbox_xyxy']
    x0,x1=max(0,x0-4),min(w-1,x1+4);y0,y1=max(0,y0-4),min(h-1,y1+4)
    image[y0:y0+2,x0:x1+1]=[255,220,0];image[max(y0,y1-1):y1+1,x0:x1+1]=[255,220,0]
    image[y0:y1+1,x0:x0+2]=[255,220,0];image[y0:y1+1,max(x0,x1-1):x1+1]=[255,220,0]
    x,y=np.rint(result['center_px']).astype(int)
    image[max(0,y-5):min(h,y+6),x]=[255,0,0]
    image[y,max(0,x-5):min(w,x+6)]=[255,0,0]
    return image
