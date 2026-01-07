import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv("harga rumah.csv")
df = pd.DataFrame(data)
X = df[['kasur' , 'luas']]
y = df['harga']

model = LinearRegression()
model.fit(X, y)

plt.scatter(df['kasur'] , y, color='blue')
plt.title('Harga vs jumlah_kasur,luas_rumah')
plt.xlabel('kasur / luas')
plt.ylabel('harga')
plt.show()

jumlah_kasur = int(input("Masukkan jumlah_kasur: "))
luas_rumah = int(input("Masukkan luas_rumah: "))
prediksi_harga = model.predict([[jumlah_kasur, luas_rumah]])
print(f"Prediksi harga rumah untuk {jumlah_kasur} dan luas{luas_rumah} adalah: Rp {prediksi_harga[0]:,.2f}")