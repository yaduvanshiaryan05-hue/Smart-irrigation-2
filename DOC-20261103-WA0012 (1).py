import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Smart Irrigation 2.0", page_icon="💧", layout="wide")
st.title("💧 Smart Irrigation 2.0")
st.subheader("Reliability-Aware, Weather-Informed Irrigation Decision Support")
st.caption("Software prototype with synthetic/manual inputs. No physical ESP32, sensor, pump or live forecast is connected.")

# Reproducible synthetic training set for demonstrating the ML pipeline.
@st.cache_resource
def train_demo_model():
    rng=np.random.default_rng(42)
    n=1600
    moisture=rng.uniform(5,75,n)
    temp=rng.uniform(12,43,n)
    humidity=rng.uniform(20,95,n)
    rain=rng.uniform(0,25,n)
    rain_conf=rng.uniform(40,100,n)
    effective_rain=rain*rain_conf/100
    # Synthetic teaching label, not agronomic ground truth.
    demand=(moisture < (27 + 0.22*(temp-25) - 0.05*(humidity-55))) & (effective_rain < 7.5)
    X=pd.DataFrame({"moisture":moisture,"temperature":temp,"humidity":humidity,
                    "effective_rain":effective_rain,"rain_confidence":rain_conf})
    y=demand.astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
    model=DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,random_state=7)
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    return model, accuracy_score(yte,pred), confusion_matrix(yte,pred), X.columns.tolist()

model, demo_accuracy, cm, feature_names=train_demo_model()

with st.sidebar:
    st.header("Scenario controls")
    scenario=st.selectbox("Choose test case",["Normal dry soil","Rain expected","Sensor anomaly","Adequate moisture","Offline operation"])
    moisture=st.slider("Soil moisture (%)",0,100,24)
    temperature=st.slider("Temperature (°C)",0,50,31)
    humidity=st.slider("Relative humidity (%)",0,100,45)
    rain=st.slider("Forecast rainfall (mm)",0.0,40.0,2.0,.5)
    confidence=st.slider("Forecast confidence (%)",0,100,80)
    measured=st.slider("Reported sensor moisture (%)",0,100,24)
    internet=st.toggle("Internet available",value=True)

if scenario=="Normal dry soil":
    moisture,measured,temperature,humidity,rain,confidence,internet=20,20,32,40,0,90,True
elif scenario=="Rain expected":
    moisture,measured,temperature,humidity,rain,confidence,internet=23,23,29,55,16,90,True
elif scenario=="Sensor anomaly":
    moisture,measured,temperature,humidity,rain,confidence,internet=42,2,30,50,0,90,True
elif scenario=="Adequate moisture":
    moisture,measured,temperature,humidity,rain,confidence,internet=55,55,28,60,0,90,True
elif scenario=="Offline operation":
    moisture,measured,temperature,humidity,rain,confidence,internet=19,19,33,35,0,90,False

# Fault screening: intentionally simple and explainable; not a trained fault model.
sensor_fault=(measured<=1 or measured>=99 or abs(measured-moisture)>18)
effective_moisture=moisture if sensor_fault else measured
effective_rain=rain*(confidence/100)
features=pd.DataFrame([{"moisture":effective_moisture,"temperature":temperature,
    "humidity":humidity,"effective_rain":effective_rain,"rain_confidence":confidence}])
ml_prediction=int(model.predict(features)[0])
ml_prob=float(model.predict_proba(features)[0][1])
# Safety supervisor overrides model output when sensor data is unreliable.
if sensor_fault:
    decision="HOLD — inspect sensor"
    explanation="The reported moisture value failed the prototype plausibility/consistency check. Automatic irrigation is inhibited until the sensor is verified."
elif ml_prediction==1:
    decision="IRRIGATE"
    explanation="The demonstration Decision Tree predicts irrigation demand and the sensor checks passed. Confirm crop/soil calibration before real actuation."
elif effective_rain>=7.5:
    decision="DELAY — reassess after rainfall"
    explanation="The model does not recommend immediate irrigation; the forecast-adjusted rainfall estimate is material. Recheck measured moisture after the forecast window."
else:
    decision="NO IRRIGATION"
    explanation="The demonstration model does not identify immediate irrigation demand."

baseline="PUMP ON" if measured<30 else "PUMP OFF"
c1,c2,c3,c4=st.columns(4)
c1.metric("Validated soil moisture",f"{effective_moisture:.1f}%")
c2.metric("Effective forecast rain",f"{effective_rain:.1f} mm")
c3.metric("Sensor status","FAULT" if sensor_fault else "NORMAL")
c4.metric("Connectivity","ONLINE" if internet else "OFFLINE")

left,right=st.columns([1.15,1])
with left:
    st.subheader("Decision output")
    if sensor_fault: st.error(decision)
    elif decision=="IRRIGATE": st.success(decision)
    elif decision.startswith("DELAY"): st.warning(decision)
    else: st.info(decision)
    st.write(explanation)
    st.write(f"**Decision-tree class:** {'Irrigation demand' if ml_prediction else 'No immediate demand'}")
    st.write(f"**Model class score:** {ml_prob:.2f} (synthetic demonstration model; not calibrated probability)")
    if not internet:
        st.info("Offline mode: the local decision engine still runs in this software simulation. Cloud synchronisation is not implemented.")
with right:
    st.subheader("Decision pipeline")
    st.markdown("1. Read sensor/weather inputs  \n2. Screen sensor plausibility  \n3. Calculate effective rainfall = forecast × confidence  \n4. Run Decision Tree inference  \n5. Apply safety override  \n6. Explain action")

st.divider()
st.subheader("Baseline comparison")
st.dataframe(pd.DataFrame([
 {"Strategy":"Fixed moisture threshold","Decision":baseline,"Rain-aware":"No","Fault-aware":"No"},
 {"Strategy":"Proposed ML + safety supervisor","Decision":decision,"Rain-aware":"Yes","Fault-aware":"Yes"}
]),use_container_width=True,hide_index=True)

st.subheader("Synthetic model validation")
m1,m2=st.columns(2)
m1.metric("Held-out accuracy",f"{demo_accuracy*100:.1f}%")
m2.metric("Training samples","1,200")
st.caption("This score measures agreement with labels generated by the same illustrative synthetic rule. It is not real-world irrigation accuracy and must not be reported as field performance.")
cm_df=pd.DataFrame(cm,index=["Actual no-demand","Actual demand"],columns=["Predicted no-demand","Predicted demand"])
st.dataframe(cm_df,use_container_width=True)

st.subheader("Illustrative seven-day simulation")
days=[f"Day {i}" for i in range(1,8)]
soil=np.array([48,42,35,26,22,38,31],dtype=float)
rainfall=np.array([0,0,2,0,14,0,1],dtype=float)
base=(soil<30)
proposed=(soil<30)&(rainfall*0.85<7.5)
sim=pd.DataFrame({"Day":days,"Synthetic soil moisture (%)":soil,"Synthetic rainfall (mm)":rainfall,
                  "Threshold events":base.astype(int),"Proposed events":proposed.astype(int)})
fig=px.line(sim,x="Day",y="Synthetic soil moisture (%)",markers=True,title="Synthetic soil-moisture trend")
fig.add_hline(y=30,line_dash="dash",annotation_text="Illustrative 30% threshold")
st.plotly_chart(fig,use_container_width=True)
st.dataframe(sim,use_container_width=True,hide_index=True)
st.write(f"**Synthetic event count:** threshold baseline {int(base.sum())}; proposed rule {int(proposed.sum())}.")
st.caption("Event counts are scenario outputs, not measured water savings. Water volume and crop stress must be measured in field trials.")

with st.expander("Model details"):
    st.code(export_text(model,feature_names=feature_names),language="text")
    st.write("The model is a shallow Decision Tree trained at runtime on a reproducible synthetic dataset. It demonstrates a complete ML workflow but does not replace agronomic calibration.")

st.divider()
st.subheader("Limitations and next validation steps")
st.markdown("""
- No physical ESP32, soil probe, DHT11, water-level sensor, flow meter, relay or pump is connected.
- Inputs and the seven-day sequence are synthetic/manual; no live weather API or Firebase service is connected.
- Sensor anomaly detection is a simple rule-based plausibility check, not a trained fault classifier.
- The synthetic ML labels are generated from an illustrative rule; the displayed validation score is not evidence of real-world accuracy.
- Moisture thresholds and rainfall rules must be calibrated for crop, soil texture, root depth and local climate.
- Future work: acquire field data, validate forecast errors, measure delivered water with a flow sensor, and compare water use while controlling for soil-moisture stress.
""")
st.caption("Smart Irrigation 2.0 • Research prototype • For academic demonstration")
