"""Verbatim thesis COCO and VisDrone ignore-region functions."""
import copy, contextlib, io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
METRICS=["AP","AP50","AP75","APs","APm","APl","ARs"]

# Source: earlier evaluation code of this project (unchanged logic).
# SHA-256 (complete source file): f99776e2d1f28b690598e85db684bbf3146dc45cabbefe51facac4e7817e0580
def round_matlab(a):return np.sign(a)*np.floor(np.abs(a)+.5)

def ignore_map(rows,h,w):
    reg=[v[:4] for v in rows if int(v[5])==0]
    if not reg:return None,None
    mask=np.zeros((h,w),dtype=np.int32)
    for bb in reg:
        assert all(float(v).is_integer() for v in bb)
        x,y,bw,bh=np.maximum(1,np.asarray(bb,dtype=np.int64))
        # MATLAB 1-based inclusive x:x+w and y:y+h, exactly as pinned source.
        mask[y-1:min(h,y+bh),x-1:min(w,x+bw)]=1
    integral=mask.cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32)
    return mask,integral

def ignored(boxes,integral):
    if not boxes:return np.zeros(0,dtype=bool),np.zeros(0)
    if integral is None:return np.zeros(len(boxes),dtype=bool),np.zeros(len(boxes))
    h,w=integral.shape
    p=np.maximum(1,round_matlab(np.asarray(boxes,dtype=float))).astype(np.int64)
    x=np.clip(p[:,0],1,w);y=np.clip(p[:,1],1,h)
    xx=np.minimum(w,x+p[:,2]);yy=np.minimum(h,y+p[:,3])
    area=integral[y-1,x-1].astype(float)+integral[yy-1,xx-1]-integral[y-1,xx-1]-integral[yy-1,x-1]
    ratio=area/(p[:,2]*p[:,3])
    return ratio>=.5,ratio

# Source: earlier evaluation code of this project (unchanged logic).
# SHA-256 (complete source file): 2acb06bd8c1ad4d1dbe5d8cecccd24e6801c8dfbe21e03ed3212447a2dba4654
def evaluate(gt,pred):
 with contextlib.redirect_stdout(io.StringIO()):
  g=COCO();g.dataset=copy.deepcopy(gt);g.createIndex()
  if pred:d=g.loadRes(copy.deepcopy(pred))
  else:
   d=COCO();d.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[]);d.createIndex()
  ev=COCOeval(g,d,'bbox');ev.params.maxDets=[1,10,100];ev.evaluate();ev.accumulate();ev.summarize()
 out={k:float(ev.stats[i])*100 for k,i in zip(METRICS,[0,1,2,3,4,5,9])}
 z=ev.eval['precision']
 out['per_class_AP']={str(c):float(z[:,:,j,0,2][z[:,:,j,0,2]>=0].mean()*100) for j,c in enumerate(ev.params.catIds) if np.any(z[:,:,j,0,2]>=0)}
 return out,ev

def cached_ap(cc,weights):
 result=[]
 for cats in cc:
  values=[]
  for c in cats:
   npig=int(c['ng']@weights)
   if not npig:continue
   if not len(c['scores']):values.append(0.);continue
   counts=weights[c['images']];idx=np.repeat(np.arange(len(counts)),counts)
   if not len(idx):values.append(0.);continue
   copies=np.arange(len(idx))-np.repeat(np.cumsum(counts)-counts,counts)
   order=np.lexsort((c['pos'][idx],copies,c['images'][idx],-c['scores'][idx]));idx=idx[order]
   match=c['tp'][:,idx];ign=c['ignore'][:,idx]
   tp=np.cumsum(match&~ign,axis=1,dtype=float);fp=np.cumsum(~match&~ign,axis=1,dtype=float)
   recall=tp/npig;prec=tp/(tp+fp+np.spacing(1));prec=np.maximum.accumulate(prec[:,::-1],axis=1)[:,::-1]
   # Exact101-point COCO interpolation, including valid classes with no recall.
   v=[]
   for t in range(10):
    j=np.searchsorted(recall[t],np.linspace(0,1,101),side='left');valid=j<len(idx);q=np.zeros(101);q[valid]=prec[t,j[valid]];v.append(q.mean())
   values.append(float(np.mean(v)))
  result.append(float(np.mean(values)*100) if values else np.nan)
 return np.array(result)

# Adaptation: remove the historical fixed 71-image cache allocation ONLY.
# Source: earlier evaluation code of this project (unchanged logic).
# SHA-256 (complete source file): 2acb06bd8c1ad4d1dbe5d8cecccd24e6801c8dfbe21e03ed3212447a2dba4654
def cache(ev):
 # Original image_id ranges1..71; copy order in bootstrap is image_id then replica.
 out=[]
 for area in [0,1]:
  cats=[]
  for cat in ev.params.catIds:
   entries=[x for x in ev.evalImgs if x is not None and x['category_id']==cat and x['aRng']==ev.params.areaRng[area]]
   entries.sort(key=lambda x:x['image_id']);scores=[];images=[];pos=[];matches=[];ignores=[];ng=np.zeros(max(ev.params.imgIds),np.int64)
   for x in entries:
    n=len(x['dtScores']);scores.extend(x['dtScores']);images.extend([x['image_id']-1]*n);pos.extend(range(n));matches.append(x['dtMatches']>0);ignores.append(x['dtIgnore']);ng[x['image_id']-1]=np.count_nonzero(x['gtIgnore']==0)
   catcache=dict(scores=np.asarray(scores),images=np.asarray(images,np.int64),pos=np.asarray(pos,np.int64),ng=ng,
      tp=np.concatenate(matches,axis=1) if matches else np.zeros((10,0),bool),ignore=np.concatenate(ignores,axis=1) if ignores else np.zeros((10,0),bool))
   catcache['order']=np.argsort(-catcache['scores'],kind='mergesort');cats.append(catcache)
  out.append(cats)
 return out
