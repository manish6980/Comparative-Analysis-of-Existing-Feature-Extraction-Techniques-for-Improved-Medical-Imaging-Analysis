# ──────────────────────────────────────────────────────────────────────────────
#  Image-classification playground
#  – single read / single feature extraction
#  – progress bars
#  – persistent results + PDF download
# ──────────────────────────────────────────────────────────────────────────────
import os, time, gc, io
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, pywt, streamlit as st
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, confusion_matrix)
from xgboost import XGBClassifier
from matplotlib.backends.backend_pdf import PdfPages   # ← NEW

# ──────────────────────────── House-keeping ────────────────────────────
def clear_memory():  gc.collect()

# ──────────────────────────── Pre-processing ───────────────────────────
def apply_preprocessing(img, methods):
    if img is None: return None
    if "Resize" in methods: img = cv2.resize(img, (128, 128))
    if "Grayscale" in methods and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if "Contrast Enhancement" in methods or "Normalization" in methods:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    if "Gaussian Blur" in methods:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    if "Histogram Equalization" in methods:
        if len(img.shape) == 2:
            img = cv2.equalizeHist(img)
        else:
            ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
            img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return img

# ─────────────────────────── Feature extractors ────────────────────────
def extract_hog_features(img):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat, _ = hog(img, orientations=9, pixels_per_cell=(16,16),
                  cells_per_block=(2,2), visualize=True)
    return feat.astype(np.float32)

def extract_glcm_features(img):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    glcm = graycomatrix(img, [1], [0,np.pi/4,np.pi/2,3*np.pi/4],
                        levels=256, symmetric=True, normed=True)
    props=['contrast','dissimilarity','homogeneity','energy','correlation']
    return np.hstack([graycoprops(glcm, p).ravel() for p in props]).astype(np.float32)

def extract_sift_features(img):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift=cv2.SIFT_create(); _,desc=sift.detectAndCompute(img,None)
    return (np.mean(desc,axis=0) if desc is not None else np.zeros(128)).astype(np.float32)

def extract_wavelet_features(img):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cA,(cH,cV,cD)=pywt.dwt2(img,'haar')
    return np.concatenate([cA.ravel()[:100],cH.ravel()[:20],cV.ravel()[:20],cD.ravel()[:20]]).astype(np.float32)

def extract_lbp_features(img):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(img, 16, 2, method='uniform')
    hist,_ = np.histogram(lbp.ravel(), bins=np.arange(0,19), range=(0,18))
    hist = hist.astype("float32"); hist /= (hist.sum()+1e-7)
    return hist

FEATURE_EXTRACTORS = {
    "HOG": extract_hog_features, "GLCM": extract_glcm_features,
    "SIFT": extract_sift_features, "Wavelet": extract_wavelet_features,
    "LBP": extract_lbp_features
}

# ─────────── ONE-TIME loading + pre-processing (with progress) ─────────
def load_and_preprocess(folder_path, preprocessing_methods, batch_size):
    key=('preproc',folder_path,tuple(preprocessing_methods))
    if key in st.session_state: return st.session_state[key]

    # collect paths
    def gather(split):
        paths=[]
        split_dir=os.path.join(folder_path,split)
        for lbl in sorted(os.listdir(split_dir)):
            cdir=os.path.join(split_dir,lbl)
            if os.path.isdir(cdir):
                for f in os.listdir(cdir):
                    paths.append((os.path.join(cdir,f),lbl,split))
        return paths
    all_items=gather('train')+gather('test'); total=len(all_items)

    bar,txt=st.progress(0.0),st.empty()
    images,labels={'train':[],'test':[]},{'train':[],'test':[]}
    processed=0

    def work(it):
        p,lbl,split=it
        img=cv2.imread(p); img=apply_preprocessing(img,preprocessing_methods)
        return split,img,lbl

    with ThreadPoolExecutor(max_workers=min(batch_size,8)) as ex:
        for fut in as_completed([ex.submit(work,it) for it in all_items]):
            split,img,lbl=fut.result()
            if img is not None:
                images[split].append(img); labels[split].append(lbl)
            processed+=1
            bar.progress(processed/total)
            txt.text(f"Pre-processing … {processed}/{total}")

    txt.text("✅ Pre-processing finished"); bar.progress(1.0)
    st.session_state[key]=(images,labels)
    return images,labels

# ─────────────────────────── Feature-vector cache ──────────────────────
def get_feature_matrices(images_dict, method):
    if 'feat_cache' not in st.session_state: st.session_state.feat_cache={}
    cache=st.session_state.feat_cache; ext=FEATURE_EXTRACTORS[method]
    Xtr,Xte=[],[]
    for i,img in enumerate(images_dict['train']):
        k=('tr',i,method)
        if k not in cache: cache[k]=ext(img)
        Xtr.append(cache[k])
    for i,img in enumerate(images_dict['test']):
        k=('te',i,method)
        if k not in cache: cache[k]=ext(img)
        Xte.append(cache[k])
    return np.vstack(Xtr),np.vstack(Xte)

# ───────────────────────────── Metrics helper ──────────────────────────
def calculate_metrics(y_true,y_pred):
    acc=accuracy_score(y_true,y_pred)*100
    prec=precision_score(y_true,y_pred,average='weighted')*100
    rec=recall_score(y_true,y_pred,average='weighted')*100
    cm=confusion_matrix(y_true,y_pred)
    sens,spec=[],[]
    for i in range(len(cm)):
        tp,fn=cm[i][i],cm[i].sum()-cm[i][i]
        fp=cm[:,i].sum()-tp
        tn=cm.sum()-tp-fp-fn
        sens.append(tp/(tp+fn) if tp+fn else 0)
        spec.append(tn/(tn+fp) if tn+fp else 0)
    return {'Accuracy (%)':f"{acc:.2f}",'Precision (%)':f"{prec:.2f}",
            'Recall (%)':f"{rec:.2f}",'Sensitivity (%)':f"{np.mean(sens)*100:.2f}",
            'Specificity (%)':f"{np.mean(spec)*100:.2f}"}

# ─────────────────────── PDF builder (uses stored figs) ─────────────────
def build_pdf(buf, metrics_df, fig_met, fig_cm, fig_cmp, cmp_df):
    with PdfPages(buf) as pdf:
        # page 1: metrics table
        f,ax=plt.subplots(figsize=(8.27,11.69)); ax.axis('off')
        tbl=ax.table(cellText=metrics_df.values,
                     colLabels=metrics_df.columns, loc='center')
        tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1,1.5)
        ax.set_title("Classification metrics",pad=20,fontsize=14)
        pdf.savefig(f,bbox_inches='tight'); plt.close(f)
        # page 2 / 3 / 4 / 5
        pdf.savefig(fig_met,bbox_inches='tight')
        pdf.savefig(fig_cm ,bbox_inches='tight')
        f2,ax2=plt.subplots(figsize=(8.27,11.69)); ax2.axis('off')
        tbl2=ax2.table(cellText=cmp_df.values,
                       colLabels=cmp_df.columns,loc='center')
        tbl2.auto_set_font_size(False); tbl2.set_fontsize(10); tbl2.scale(1,1.5)
        ax2.set_title("Feature-extractor comparison",pad=20,fontsize=14)
        pdf.savefig(f2,bbox_inches='tight'); plt.close(f2)
        pdf.savefig(fig_cmp,bbox_inches='tight')
    buf.seek(0)

# ─────────────────────── Render stored results ─────────────────────────
def render_report(rep):
    # Tabs ---------------------------------------------------------------
    tab1,tab2,tab3=st.tabs(["Metrics","Confusion Matrices","Feature Extraction Comparison"])

    # ----- Tab 1
    with tab1:
        st.success(rep['runtime_msg'])
        st.write("Preprocessing:", rep['prep'])
        st.write("Feature extractor:", rep['feat'], " | Classifier:", rep['clf'])
        st.write(f"Train samples: {rep['n_tr']},  Test samples: {rep['n_te']}")
        st.dataframe(rep['metrics_df'])
        st.pyplot(rep['fig_metrics'])

    # ----- Tab 2
    with tab2:
        st.pyplot(rep['fig_cm'])
        st.write("Labels:", rep['label_dict'])

    # ----- Tab 3
    with tab3:
        st.dataframe(rep['comp_df'].style.format({'Train Acc (%)':'{:.2f}',
                                                  'Test Acc (%)':'{:.2f}'}))
        st.pyplot(rep['fig_comp'])
        st.write("🏆 **Best this run:**", rep['best_run'])
        st.write("📈 **Best overall:**",  rep['best_overall'])

    # PDF section --------------------------------------------------------
    st.write("---"); st.header("Generate & download PDF report")
    pdf_buf=io.BytesIO()
    build_pdf(pdf_buf,
              rep['metrics_df'],
              rep['fig_metrics'],
              rep['fig_cm'],
              rep['fig_comp'],
              rep['comp_df'])
    st.download_button("📄 Download report",
                       data=pdf_buf,
                       file_name="classification_report.pdf",
                       mime="application/pdf")

# ───────────────────────────────── MAIN APP ────────────────────────────
def main():
    st.title("Image Classification Suite: Preprocessing, Feature Extraction, and Model Comparison")

    dataset = st.text_input("Dataset folder (needs train/ & test/):")
    if not dataset: return
    if not os.path.exists(dataset): st.error("Path doesn't exist"); return

    batch = st.slider("Batch size",8,64,16)
    prep  = st.multiselect("Preprocessing",
                           ["Resize","Grayscale","Gaussian Blur",
                            "Histogram Equalization","Contrast Enhancement","Normalization"],
                           default=["Resize","Grayscale"])
    feat  = st.selectbox("Feature extraction",["HOG","GLCM","SIFT","Wavelet","LBP"])
    clf_name = st.selectbox("Classifier",["KNN","SVM","Random Forest","ID3","XGBoost"])

    params={}
    if clf_name=="KNN": params['n_neighbors']=st.slider("k",1,20,5)
    elif clf_name=="XGBoost":
        params['n_estimators']=st.slider("Estimators",50,500,100)
        params['learning_rate']=st.slider("Learning rate",0.01,0.3,0.1)
        params['max_depth']=st.slider("Max depth",3,10,6)
    elif clf_name=="ID3":
        params['max_depth']=st.slider("Max depth",3,20,10)
        params['min_samples_split']=st.slider("Min samples split",2,20,2)

    # -------------------------------------------------------------------
    if st.button("Process and Classify"):
        try:
            t0=time.time(); clear_memory()

            with st.spinner("Loading & preprocessing images …"):
                imgs, lbls = load_and_preprocess(dataset, prep, batch)

            with st.spinner(f"Extracting {feat} features …"):
                Xtr,Xte = get_feature_matrices(imgs, feat)

            le=LabelEncoder()
            ytr_txt=np.array(lbls['train']); yte_txt=np.array(lbls['test'])
            le.fit(np.concatenate([ytr_txt,yte_txt]))
            ytr,yte=le.transform(ytr_txt),le.transform(yte_txt)

            if clf_name=="KNN":
                clf=KNeighborsClassifier(**params)
            elif clf_name=="SVM":
                clf=SVC(kernel='rbf')
            elif clf_name=="Random Forest":
                clf=RandomForestClassifier(n_estimators=100,random_state=42)
            elif clf_name=="ID3":
                clf=DecisionTreeClassifier(**params,random_state=42)
            else:
                clf=XGBClassifier(**params,random_state=42)

            clf.fit(Xtr,ytr)
            tr_pred,te_pred=clf.predict(Xtr),clf.predict(Xte)

            tr_met=calculate_metrics(ytr,tr_pred); te_met=calculate_metrics(yte,te_pred)
            metrics_df=pd.DataFrame({'Metric':tr_met.keys(),
                                     'Train':tr_met.values(),
                                     'Test': te_met.values()})

            # metrics bar figure
            fig_met,ax = plt.subplots(figsize=(8,4))
            names=['Accuracy','Precision','Recall','Sensitivity','Specificity']
            tr_vals=[float(tr_met[n+' (%)']) for n in names]
            te_vals=[float(te_met[n+' (%)']) for n in names]
            x=np.arange(len(names)); w=.35
            ax.bar(x-w/2,tr_vals,w,label='Train'); ax.bar(x+w/2,te_vals,w,label='Test')
            ax.set_xticks(x); ax.set_xticklabels(names,rotation=45); ax.set_ylabel('%'); ax.legend()
            fig_met.tight_layout()

            # confusion matrix figure
            fig_cm,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4))
            sns.heatmap(confusion_matrix(ytr,tr_pred),annot=True,fmt='d',cmap='Blues',ax=ax1)
            sns.heatmap(confusion_matrix(yte,te_pred),annot=True,fmt='d',cmap='Blues',ax=ax2)
            ax1.set_title('Train'); ax2.set_title('Test')

            # feature extractor comparison
            comp={'Feature Method':[],'Train Acc (%)':[],'Test Acc (%)':[]}
            bar=st.progress(0.0)
            for i,m in enumerate(["HOG","GLCM","SIFT","Wavelet","LBP"],1):
                Xtr_m,Xte_m=get_feature_matrices(imgs,m)
                clf.fit(Xtr_m,ytr)
                comp['Feature Method'].append(m)
                comp['Train Acc (%)'].append(accuracy_score(ytr,clf.predict(Xtr_m))*100)
                comp['Test Acc (%)'].append(accuracy_score(yte,clf.predict(Xte_m))*100)
                bar.progress(i/5)
            bar.progress(1.0)
            comp_df=pd.DataFrame(comp)

            fig_cmp,axc=plt.subplots(figsize=(8,4))
            x=np.arange(len(comp_df))
            axc.bar(x-0.2,comp_df['Train Acc (%)'],0.4,label='Train')
            axc.bar(x+0.2,comp_df['Test Acc (%)'],0.4,label='Test')
            axc.set_xticks(x); axc.set_xticklabels(comp_df['Feature Method'],rotation=45)
            axc.set_ylabel('Accuracy (%)'); axc.legend(); fig_cmp.tight_layout()

            # best trackers
            run_best_idx=comp_df['Test Acc (%)'].idxmax()
            run_best=f"{comp_df.loc[run_best_idx,'Test Acc (%)']:.2f}%  ( {comp_df.loc[run_best_idx,'Feature Method']} + {clf_name} )"
            if 'overall_best' not in st.session_state or \
               comp_df.loc[run_best_idx,'Test Acc (%)']>st.session_state.overall_best['acc']:
                st.session_state.overall_best={'acc':comp_df.loc[run_best_idx,'Test Acc (%)'],
                                               'feat':comp_df.loc[run_best_idx,'Feature Method'],
                                               'clf':clf_name}
            overall_best=f"{st.session_state.overall_best['acc']:.2f}%  ( {st.session_state.overall_best['feat']} + {st.session_state.overall_best['clf']} )"

            # store EVERYTHING for persistence --------------------------------
            st.session_state.report={
                'prep':prep,'feat':feat,'clf':clf_name,
                'n_tr':len(Xtr),'n_te':len(Xte),
                'metrics_df':metrics_df,'fig_metrics':fig_met,'fig_cm':fig_cm,
                'comp_df':comp_df,'fig_comp':fig_cmp,
                'label_dict':dict(enumerate(le.classes_)),
                'best_run':run_best,'best_overall':overall_best,
                'runtime_msg':f"Finished in {time.time()-t0:.2f} s"
            }

        except Exception as e:
            st.error(f"Error: {e}")

    # ------------------- render results if present ----------------------
    if 'report' in st.session_state:
        render_report(st.session_state.report)

# ────────────────────────────────────────────────────────────────────────
if __name__=="__main__":
    main()