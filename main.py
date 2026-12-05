"""Reconstructed SR/FT poster experiment; run from any working directory."""
from pathlib import Path
import json, csv, argparse, hashlib
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
W, H = 682, 1024
IDS = ['P01','P02','P03','P04','P05','P05-modified']
REGIONS = ['R1','R2','R3']
LABELS = ['Title','Aircraft','Data graphics']
COLORS = ['#007C91','#B65D42']

def read_image(path):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError(f'Cannot read {path}')
    return cv2.resize(bgr, (W,H), interpolation=cv2.INTER_AREA)

def spectral_residual(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)/255.0
    small = cv2.resize(gray,(64,64),interpolation=cv2.INTER_AREA)
    F = np.fft.fft2(small)
    L = np.log(np.maximum(np.abs(F),1e-12))
    residual = L - cv2.blur(L,(3,3),borderType=cv2.BORDER_REFLECT_101)
    response = np.abs(np.fft.ifft2(np.exp(residual+1j*np.angle(F))))**2
    response = cv2.GaussianBlur(response,(9,9),2.5,borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(response,(W,H),interpolation=cv2.INTER_LINEAR)

def frequency_tuned(bgr):
    rgb = bgr.astype(np.float32)/255.0
    lab = cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB).astype(np.float64)
    mu = lab.mean(axis=(0,1))
    smooth = cv2.GaussianBlur(lab,(5,5),0,borderType=cv2.BORDER_REFLECT_101)
    return np.linalg.norm(smooth-mu,axis=2)

def make_masks(spec):
    masks = {}
    for region in REGIONS:
        m = np.zeros((H,W),np.uint8)
        for poly in spec[region]:
            xy = np.rint(np.asarray(poly)*[W-1,H-1]).astype(np.int32)
            cv2.fillPoly(m,[xy],1)
        masks[region] = m.astype(bool)
    # Title and aircraft have priority; exclude their pixels from data graphics.
    masks['R2'] &= ~masks['R1']
    masks['R3'] &= ~(masks['R1']|masks['R2'])
    return masks

def enrichment(s,m):
    if not m.any() or not np.isfinite(s).all() or s.min()<0 or s.mean()<=0:
        raise ValueError('Invalid ROI or response')
    return float(s[m].mean()/s.mean())

def title_margin(v): return v[0]-max(v[1:])

def overlay(bgr,masks):
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).copy()
    for k,col in zip(REGIONS,[(0,220,220),(235,55,225),(255,225,0)]):
        mask=masks[k]; rgb[mask]=(0.88*rgb[mask]+0.12*np.array(col)).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb,contours,-1,col,3)
        for c in contours:
            if cv2.contourArea(c)<500: continue
            component=np.zeros((H,W),np.uint8); cv2.drawContours(component,[c],-1,1,-1); component &= mask.astype(np.uint8)
            _,_,_,(cx,cy)=cv2.minMaxLoc(cv2.distanceTransform(component,cv2.DIST_L2,5))
            x=max(0,min(W-49,cx-24)); y=max(0,min(H-25,cy-12))
            cv2.rectangle(rgb,(x,y),(x+48,y+25),col,-1); cv2.putText(rgb,k,(x+4,y+19),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,0),2)
    return rgb

def savefig(fig,path):
    fig.savefig(path,dpi=240,bbox_inches='tight',pad_inches=.05,facecolor='white');plt.close(fig)

def run(inputs,output):
    output.mkdir(parents=True,exist_ok=True); (output/'masks').mkdir(exist_ok=True)
    specs=json.loads((ROOT/'roi_coordinates.json').read_text()); vals={}; imgs={}; maps={}; outlines={}; rows=[]; hashes=[]
    for pid in IDS:
        path=inputs/specs[pid]['file']; hashes.append([pid,hashlib.sha256(path.read_bytes()).hexdigest()]); bgr=read_image(path); imgs[pid]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        masks=make_masks(specs[pid]); outlines[pid]=overlay(bgr,masks)
        for k,m in masks.items():cv2.imwrite(str(output/'masks'/f'{pid}_{k}.png'),m.astype(np.uint8)*255)
        for name,fn in [('FT',frequency_tuned),('SR',spectral_residual)]:
            s=fn(bgr); maps[pid,name]=s; v=[enrichment(s,masks[k]) for k in REGIONS]; vals[pid,name]=v
            for k,e in zip(REGIONS,v):
                mask=masks[k];rows.append([pid,name,k,int(mask.sum()),mask.mean(),float(s[mask].sum()/s.sum()),e,title_margin(v),title_margin(v)>0])
    with (output/'computed_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['poster','algorithm','roi','area_pixels','area_fraction','saliency_fraction','enrichment','title_margin','title_priority']);writer.writerows(rows)
    with (output/'input_sha256.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['poster','sha256']);writer.writerows(hashes)
    fig,ax=plt.subplots(1,6,figsize=(13,3.2));
    for a,p in zip(ax,IDS):a.imshow(outlines[p]);a.set_title(p,fontsize=10);a.axis('off')
    savefig(fig,output/'figure5_roi.png')
    fig,ax=plt.subplots(1,4,figsize=(9,3.4));p='P01'
    for a,img,t in zip(ax,[imgs[p],outlines[p],maps[p,'FT'],maps[p,'SR']],['Original','ROI masks','FT response','SR response']):a.imshow(img,cmap='viridis');a.set_title(t,fontsize=10);a.axis('off')
    savefig(fig,output/'figure6_maps.png')
    fig,ax=plt.subplots(figsize=(6.6,3));x=np.arange(3)
    for i,name in enumerate(['FT','SR']):
        arr=np.array([vals[p,name] for p in IDS[:5]]);ax.bar(x+(i-.5)*.34,arr.mean(0),.34,yerr=arr.std(0,ddof=1),capsize=3,label=name,color=COLORS[i]);print(name,'mean',arr.mean(0),'SD',arr.std(0,ddof=1),'pass',sum(title_margin(v)>0 for v in arr))
    ax.axhline(1,color='gray',linestyle='--',lw=.8);ax.set_xticks(x,LABELS);ax.set_ylabel('ROI enrichment ratio');ax.legend(frameon=False);fig.tight_layout();savefig(fig,output/'figure7_summary.png')
    arr=np.array([vals[p,'FT']+vals[p,'SR'] for p in IDS[:5]])
    fig,ax=plt.subplots(figsize=(7,2.6));im=ax.imshow(arr,aspect='auto',cmap='YlOrRd',vmin=0,vmax=max(2,arr.max()));
    for i in range(5):
        for j in range(6):ax.text(j,i,f'{arr[i,j]:.3f}',ha='center',va='center',fontsize=9,color='white' if arr[i,j]>1.6 else '#222')
    ax.set_xticks(range(6),['FT R1','FT R2','FT R3','SR R1','SR R2','SR R3']);ax.set_yticks(range(5),IDS[:5]);fig.colorbar(im,ax=ax,label='Enrichment');savefig(fig,output/'figure8_matrix.png')
    fig,axs=plt.subplots(1,6,figsize=(12,3.3));fig.subplots_adjust(left=.01,right=.99,top=.82,bottom=.24,wspace=.07)
    for j,p in enumerate(IDS[-2:]):
        for a,img,t in zip(axs[3*j:3*j+3],[imgs[p],maps[p,'FT'],maps[p,'SR']],['Original' if j==0 else 'Modified','FT response','SR response']):
            a.imshow(img,cmap='viridis');a.set_title(t,fontsize=10);a.axis('off')
        x=.26+.49*j
        fig.text(x,.94,'A  Original P05' if j==0 else 'B  Modified P05',ha='center',fontsize=13,weight='bold')
        for i,name in enumerate(['FT','SR']):
            v=vals[p,name];fig.text(x,.145-i*.055,f'{name} R1/R2/R3: '+ ' / '.join(f'{e:.3f}' for e in v)+f' | Priority: {"YES" if title_margin(v)>0 else "NO"}',ha='center',fontsize=9)
    savefig(fig,output/'figure9_optimization.png')
    for p in IDS: print(p,[(n, [round(v,3) for v in vals[p,n]],title_margin(vals[p,n])>0) for n in ['FT','SR']])
    return vals

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',type=Path,default=ROOT/'inputs');parser.add_argument('--output',type=Path,default=ROOT/'results');args=parser.parse_args();run(args.inputs,args.output)
