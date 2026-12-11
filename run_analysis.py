"""Reproducible synthetic-data exercise. No real patients or intervention estimates."""
from pathlib import Path
import json, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score,brier_score_loss
O=Path(__file__).resolve().parent
rng=np.random.default_rng(20261123);n=12000
x=pd.DataFrame({'age':rng.integers(18,86,n),'lead_days':np.clip(rng.gamma(1.7,10,n).round(),0,90),'prior_missed':np.minimum(rng.poisson(.55,n),5),'travel_minutes':rng.integers(5,121,n),'low_income':rng.binomial(1,.32,n),'chronic_condition':rng.binomial(1,.45,n),'afternoon':rng.binomial(1,.5,n),'insured':rng.binomial(1,.83,n)})
# Associations below are imposed assumptions, not empirical discoveries.
z=(-2.3+.025*x.lead_days+.70*x.prior_missed+.007*x.travel_minutes+.40*x.low_income-.20*x.chronic_condition-.012*(x.age-45)+.15*x.afternoon-.30*x.insured)
p=1/(1+np.exp(-z));y=pd.Series(rng.binomial(1,p),name='no_show')
d=x.copy();d['no_show']=y;d.insert(0,'synthetic_appointment_id',np.arange(1,n+1))
train,hold=train_test_split(np.arange(n),test_size=.4,stratify=y,random_state=42)
val,test=train_test_split(hold,test_size=.5,stratify=y.iloc[hold],random_state=42)
d['split']='train';d.loc[val,'split']='validation';d.loc[test,'split']='test';d.to_csv(O/'synthetic_appointments.csv',index=False)
models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))}
# Select tree complexity only on validation set.
choices=[]
for depth in [3,5,7,10]:
 m=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=60,random_state=42).fit(x.iloc[train],y.iloc[train])
 choices.append((roc_auc_score(y.iloc[val],m.predict_proba(x.iloc[val])[:,1]),depth))
best_depth=max(choices)[1];models['Decision tree']=DecisionTreeClassifier(max_depth=best_depth,min_samples_leaf=60,random_state=42)
rows=[];pred={}
for name,m in models.items():
 m.fit(x.iloc[train],y.iloc[train]);vp=m.predict_proba(x.iloc[val])[:,1]
 # Refit after selecting parameters, keeping test observations untouched.
 m.fit(x.iloc[np.r_[train,val]],y.iloc[np.r_[train,val]])
 tp=m.predict_proba(x.iloc[test])[:,1];pred[name]=tp;label=tp>=.5
 top=np.argsort(-tp,kind='stable')[:int(.3*len(test))];hits=int(y.iloc[test].iloc[top].sum())
 rows.append({'model':name,'validation_auc_before_refit':float(roc_auc_score(y.iloc[val],vp)),'test_auc':float(roc_auc_score(y.iloc[test],tp)),'test_average_precision':float(average_precision_score(y.iloc[test],tp)),'test_accuracy_at_0.5':float(accuracy_score(y.iloc[test],label)),'test_precision_at_0.5':float(precision_score(y.iloc[test],label,zero_division=0)),'test_recall_at_0.5':float(recall_score(y.iloc[test],label)),'test_brier':float(brier_score_loss(y.iloc[test],tp)),'targeted_count':len(top),'top30_precision':hits/len(top),'top30_recall':hits/int(y.iloc[test].sum()),'top30_observed_no_shows':hits})
r=pd.DataFrame(rows);r.to_csv(O/'model_metrics.csv',index=False)
# Deployment strategy selected on validation AUC, not test AUC.
best=max(rows,key=lambda a:a['validation_auc_before_refit'])['model'];scores=pred[best];yt=y.iloc[test].to_numpy();top=np.argsort(-scores,kind='stable')[:720]
scenario=[]
for effect in [.1,.2,.3]:
 for name,idx in [('Universal reminders',np.arange(len(test))),('Targeted top 30 percent',top)]:
  cost=len(idx)*.20;averted=float(yt[idx].sum())*effect;value=averted*80
  scenario.append({'strategy':name,'assumed_relative_reduction':effect,'reminders':len(idx),'baseline_observed_no_shows_in_target':int(yt[idx].sum()),'expected_averted_no_shows':averted,'reminder_cost_USD':cost,'cost_per_expected_averted_no_show_USD':cost/averted,'assumed_recovered_capacity_value_USD':value,'net_capacity_value_less_reminder_cost_USD':value-cost})
pd.DataFrame(scenario).to_csv(O/'assumption_based_scenarios.csv',index=False)
summary={'synthetic':True,'seed':20261123,'n':n,'split_counts':d.split.value_counts().to_dict(),'overall_no_show_count':int(y.sum()),'overall_no_show_rate':float(y.mean()),'test_no_show_count':int(yt.sum()),'test_no_show_rate':float(yt.mean()),'majority_class_test_accuracy':float(1-yt.mean()),'selected_tree_depth':best_depth,'deployment_model_selected_by_validation_auc':best,'metrics':rows,'scenario_assumptions':{'currency':'USD','cost_per_reminder':.2,'value_per_recovered_slot':80,'relative_reductions':[.1,.2,.3],'all_contacts_reachable':True,'homogeneous_effect':True},'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}}
(O/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2));print(pd.DataFrame(scenario).to_string(index=False))
