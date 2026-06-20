import pandas as pd
import matplotlib.pyplot as plt

# STEP 1 — Load
df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']
print("First 5 rows:")
print(df.head())

# STEP 2 — Check shape and balance
print("\nShape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nLabel distribution:")
print(df['label'].value_counts())

# STEP 3 — Text length
df['length'] = df['text'].apply(len)
print("\nAverage message length:")
print(df.groupby('label')['length'].mean().round(1))

# STEP 4 — Plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
df['label'].value_counts().plot(kind='bar', ax=axes[0],
    color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[0].set_title('Spam vs Ham Count')
axes[0].tick_params(rotation=0)

df[df['label']=='ham']['length'].plot(kind='hist',
    bins=30, alpha=0.6, label='Ham', color='#2ecc71', ax=axes[1])
df[df['label']=='spam']['length'].plot(kind='hist',
    bins=30, alpha=0.6, label='Spam', color='#e74c3c', ax=axes[1])
axes[1].set_title('Message Length Distribution')
axes[1].set_xlabel('Characters')
axes[1].legend()

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150)
plt.show()
print("\nDone! Plot saved as eda_plots.png")