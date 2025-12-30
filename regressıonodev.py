import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix

# 1. Veri Hazırlığı
try:
    df = pd.read_csv('insurance.csv')
    print("Veri Seti Bilgisi")
    print()
    df.info()
    print("\n Veri Seti İlk 5 Satır")
    df.head()
except FileNotFoundError:
    print("Hata:'insurance.csv' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    exit()


df['sex_encoded'] = df['sex'].map({'female': 0, 'male': 1})
df['smoker_encoded'] = df['smoker'].map({'no': 0, 'yes': 1})
print()
print(df.head())

# Risk Grubu (Sınıflandırma)
df['risk_class'] = (df['charges'] > df['charges'].median()).astype(int)
df['risk_label'] = df['risk_class'].map({0: 'Düşük Risk', 1: 'Yüksek Risk'})
print()
print("Risk Grubu Eklendikten Sonraki İlk 5 Satır")
print(df[['charges', 'risk_class', 'risk_label']].head())

X = df[['age', 'sex_encoded', 'bmi', 'children', 'smoker_encoded']]
y_reg = df['charges']       # Regresyon amacı
y_clf = df['risk_class']    # Sınıflandırma amacı


# Veri Setini Bölme
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

# 2. Modeller
# A) Lineer Regresyon
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_reg_train)
y_reg_pred = lin_reg.predict(X_test)

print()
print("Regresyon Modeli ilk 5 Tahmin Örneği")
sonuc_df = pd.DataFrame({
    'Gerçek Fiyat': y_reg_test.values,
    'Tahmin Edilen': y_reg_pred,
    'Fark': np.abs(y_reg_test.values - y_reg_pred)
})

print(sonuc_df.head())

# B) KNN Sınıflandırma
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train_scaled, y_clf_train)
y_clf_pred = knn.predict(X_test_scaled)

# 3. Görselleştirme
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Grafik 1: Regresyon 
sns.scatterplot(x=y_reg_test, y=y_reg_pred, alpha=0.6, ax=axes[0], color='blue')
max_limit = max(y_reg_test.max(), y_reg_pred.max())
axes[0].plot([0, max_limit], [0, max_limit], 'r--', lw=2, label='Mükemmel Tahmin Çizgisi')
axes[0].set_title(f'Maliyet Tahmini Başarısı (R² = {r2_score(y_reg_test, y_reg_pred):.2f})')
axes[0].set_xlabel('Gerçek Maliyet')
axes[0].set_ylabel('Tahmin Edilen Maliyet')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Grafik 2: Sınıflandırma
cm = confusion_matrix(y_clf_test, y_clf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False,
            xticklabels=['Düşük Risk', 'Yüksek Risk'],
            yticklabels=['Düşük Risk', 'Yüksek Risk'])
axes[1].set_title(f'Risk Grubu Sınıflandırma (Doğruluk = %{accuracy_score(y_clf_test, y_clf_pred)*100:.1f})')
axes[1].set_xlabel('Modelin Tahmini')
axes[1].set_ylabel('Gerçek Durum')

mae = mean_absolute_error(y_reg_test, y_reg_pred)
print()
print(f"Regresyon Ortalama Mutlak Hata (MAE): {mae:.2f}")

acc = accuracy_score(y_clf_test, y_clf_pred)
print(f"Knn Doğruluk Oranı (Accuracy): %{acc*100:.2f}")

plt.tight_layout()
plt.savefig('odev_grafigi.png') 
plt.show()

print("Grafikler oluşturuldu ve 'odev_grafigi.png' olarak kaydedildi.")