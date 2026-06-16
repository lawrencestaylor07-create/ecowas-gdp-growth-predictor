import joblib, json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
df = pd.read_csv('models/ecowas_panel_modeling.csv')
feat = json.load(open('models/feature_names.json'))
X = df[feat].values
y = df['GDP_Growth_pct'].values
sc = StandardScaler()
Xs = sc.fit_transform(X)
le = LabelEncoder()
yc = le.fit_transform(df['Growth_Class'])
ridge = Ridge(alpha=200)
ridge.fit(Xs, y)
rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X, y)
gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=42)
gb.fit(X, y)
lr = LogisticRegression(C=10, class_weight='balanced', max_iter=1000, random_state=42)
lr.fit(Xs, yc)
joblib.dump(ridge, 'models/ridge_model.pkl', compress=3)
joblib.dump(rf, 'models/rf_model.pkl', compress=3)
joblib.dump(gb, 'models/gb_model.pkl', compress=3)
joblib.dump(lr, 'models/lr_classifier.pkl', compress=3)
joblib.dump(sc, 'models/scaler.pkl', compress=3)
joblib.dump(le, 'models/label_encoder.pkl', compress=3)
print('Done')