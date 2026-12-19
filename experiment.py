"""Synthetic multi-sensor fault benchmark; no physical measurements are claimed."""
from pathlib import Path
import argparse, json
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["normal", "sensor_bias", "oscillation", "signal_dropout"]
N = 256
FS = 128

def simulate(group, n_per_class=16, noise_scale=1.0):
    """Each device has independently drawn gain, bias, and nominal frequency."""
    rng = np.random.default_rng(group + 1000)
    t = np.arange(N) / FS
    gain = rng.uniform(.6, 1.4, 2)
    bias = rng.normal(0,.3,2)
    nominal = rng.uniform(3,9)
    out, labels = [], []
    for label in range(4):
        for _ in range(n_per_class):
            f = nominal + rng.normal(0,.4)
            phase = rng.uniform(0, 2*np.pi)
            s = np.stack([gain[0]*np.sin(2*np.pi*f*t+phase), 
                          gain[1]*np.sin(2*np.pi*f*t+phase+.7)],axis=1)
            s += bias + rng.normal(0,.16*noise_scale,s.shape)
            start = rng.integers(60,130)
            if label == 1:
                s[start:,0] += rng.choice([-1,1])*rng.uniform(.7,1.5)
            elif label == 2:
                s[start:,0] += rng.uniform(.4,.9)*np.sin(2*np.pi*rng.uniform(17,28)*t[start:])
            elif label == 3:
                length = int(rng.integers(14,50))
                s[start:start+length,0] = rng.normal(0,.025*noise_scale,length)
            out.append(s)
            labels.append(label)
    return np.array(out), np.array(labels)

def features(x, spectral=True):
    vals=[]
    for c in range(x.shape[1]):
        z=x[:,c]
        d=np.diff(z)
        vals.extend([z.mean(),z.std(),np.sqrt(np.mean(z*z)),np.mean(np.abs(d)),
                     np.max(np.abs(d)),np.percentile(z,95)-np.percentile(z,5),
                     z[-64:].mean()-z[:64].mean(),
                     np.min([np.std(a) for a in np.array_split(z,8)])])
        if spectral:
            p=np.abs(np.fft.rfft(z-z.mean()))**2
            f=np.fft.rfftfreq(len(z),1/FS)
            total=p.sum()+1e-12
            vals.extend([f[np.argmax(p)],p[(f>=15)&(f<35)].sum()/total,
                          p[(f>=35)].sum()/total])
    vals.append(np.corrcoef(x.T)[0,1])
    return np.array(vals)

def dataset(groups, noise=1.0):
    data=[]; labels=[]; ids=[]
    for group in groups:
        x,y=simulate(int(group),noise_scale=noise)
        data.extend(x); labels.extend(y); ids.extend([group]*len(y))
    return np.asarray(data),np.asarray(labels),np.asarray(ids)

def model_features(x, spectral=True):
    return np.stack([features(a,spectral) for a in x])

def run(outdir):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    x,y,groups=dataset(range(48))
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(x,y,groups))
    assert not set(groups[train]) & set(groups[test])
    models={
        "logistic_time": (make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)),False),
        "logistic_time_fft": (make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)),True),
        "random_forest_time_fft": (RandomForestClassifier(n_estimators=180,min_samples_leaf=3,random_state=42,n_jobs=-1),True),
    }
    metrics={}
    stress_x,stress_y,_=dataset(range(100,112),noise=2.5)
    for name,(model,spectral) in models.items():
        model.fit(model_features(x[train],spectral),y[train])
        pred=model.predict(model_features(x[test],spectral))
        stressed=model.predict(model_features(stress_x,spectral))
        metrics[name]={"accuracy":float(accuracy_score(y[test],pred)),
                       "macro_f1":float(f1_score(y[test],pred,average="macro")),
                       "stress_macro_f1":float(f1_score(stress_y,stressed,average="macro")),
                       "confusion_matrix":confusion_matrix(y[test],pred,labels=range(4)).tolist()}
    # Training-only augmentation: use the same training devices at different noise levels.
    augmented_x=[x[train]]; augmented_y=[y[train]]
    for noise in (1.5,2.0,3.0):
        aug,lab,_=dataset(sorted(set(groups[train])),noise=noise)
        augmented_x.append(aug); augmented_y.append(lab)
    augmented_model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
    augmented_model.fit(model_features(np.concatenate(augmented_x)),np.concatenate(augmented_y))
    pred=augmented_model.predict(model_features(x[test]))
    stressed=augmented_model.predict(model_features(stress_x))
    metrics["logistic_fft_noise_augmented"]={"accuracy":float(accuracy_score(y[test],pred)),
         "macro_f1":float(f1_score(y[test],pred,average="macro")),
         "stress_macro_f1":float(f1_score(stress_y,stressed,average="macro")),
         "confusion_matrix":confusion_matrix(y[test],pred,labels=range(4)).tolist()}
    result={"dataset":"synthetic; not experimental sensor recordings",
            "classes":CLASSES,"train_devices":len(set(groups[train])),"test_devices":len(set(groups[test])),
            "train_windows":len(train),"test_windows":len(test),"stress_devices":12,
            "stress_noise_multiplier":2.5,"models":metrics}
    (out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    names=list(metrics); a=np.arange(len(names))
    ax[0].bar(a-.17,[metrics[m]["macro_f1"] for m in names],.34,label="Held-out devices")
    ax[0].bar(a+.17,[metrics[m]["stress_macro_f1"] for m in names],.34,label="New devices / 2.5× noise")
    ax[0].set_xticks(a,["LR: time","LR: time + FFT","RF: time + FFT","LR: noise aug."],rotation=12)
    ax[0].set_ylim(0,1.03); ax[0].set_ylabel("Macro F1"); ax[0].legend(fontsize=8)
    ax[0].set_title("Generalization and noise stress")
    cm=np.array(metrics["random_forest_time_fft"]["confusion_matrix"])
    ax[1].imshow(cm,cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax[1].text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax[1].set_xticks(range(4),CLASSES,rotation=35,ha="right"); ax[1].set_yticks(range(4),CLASSES)
    ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True"); ax[1].set_title("Random forest: held-out devices")
    fig.savefig(out/"benchmark.png",dpi=160); plt.close(fig)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results")
    run(p.parse_args().output)
